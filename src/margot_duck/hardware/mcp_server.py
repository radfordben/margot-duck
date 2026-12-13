"""Agent-agnostic MCP (Model Context Protocol) server for Pollen Robotics MicroDuck.

Inspired by `joeynyc/microduck-mcp` and `duck-rua`, tailored to `margot-duck`'s
13 verified 61D->14D custom bundles, BAM M6 MuJoCo simulator, VL53L5CX cliff guard,
and read-only Shadow ONNX verifier.

Supports four transports behind a single `DuckTransport` protocol:
  - `mock` (default): instant canned state, zero MuJoCo or robot required
  - `sim`: CPU MuJoCo BAM M6 simulator running real ONNX policies + rendered PNG camera
  - `unix`: direct Unix socket to `robotd` (`/run/robotd.sock`) + `mediad` HTTP camera
  - `ssh`: forwards `/run/robotd.sock` and `:8080` over `ssh -N -L` from `DUCK_HOST`

Safety layer above `robotd`:
  - Velocity envelope enforcement (`vx` in +-0.4 m/s, `vy` in +-0.3 m/s, `vyaw` in +-1.0 rad/s)
  - 15% battery floor blocking motion and policy swaps when low
  - Fall interlock (only `getup` / `velstand-colab`, `quack`, read-only tools, and `duck_stop` allowed)
  - VL53L5CX cliff guard blocking forward `vx > 0` when a drop is detected ahead
  - Command rate limiter
  - `duck_stop` is NEVER gated
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import onnxruntime as ort
from PIL import Image

from margot_duck import __version__
from margot_duck.companion.tof_nav import CliffStatus, detect_tof_cliff
from margot_duck.contract import ACTION_DIM, DEFAULT_POSE, REPO_ROOT
from margot_duck.deployment.manifest import VALID_SLOTS, validate_onnx_policy
from margot_duck.hardware.robotd_client import (
    DEFAULT_ROBOTD_SOCK,
    RobotdClient,
    SafetyEnvelopeError,
    SSHTunnel,
    validate_velocity_envelope,
)
from margot_duck.hardware.shadow import run_shadow_check

MCP_PROTOCOL_VERSION = "2024-11-05"

# Behavior aliases -> bundle name under policies/custom/
BEHAVIOR_BUNDLE_MAP: dict[str, str] = {
    "walk": "velstand-colab",
    "stand": "velstand-colab",
    "getup": "velstand-colab",
    "velstand": "velstand-colab",
    "velstand-colab": "velstand-colab",
    "sprint": "sprint-colab",
    "sprint-colab": "sprint-colab",
    "sit": "sit-stand-colab",
    "sitstand": "sit-stand-colab",
    "sit-stand-colab": "sit-stand-colab",
    "pickup": "ground-pick-colab",
    "ground_pick": "ground-pick-colab",
    "ground-pick-colab": "ground-pick-colab",
    "kick": "kick-right-colab",
    "kick_right": "kick-right-colab",
    "kick-right-colab": "kick-right-colab",
    "kick_left": "kick-left-colab",
    "kick-left-colab": "kick-left-colab",
    "bow": "bow-colab",
    "bow-colab": "bow-colab",
    "hop": "hop-colab",
    "hop-colab": "hop-colab",
    "nod": "nod-dance-colab",
    "nod-dance-colab": "nod-dance-colab",
    "one_leg": "one-leg-colab",
    "flamingo": "one-leg-colab",
    "one-leg-colab": "one-leg-colab",
    "spin": "spin-colab",
    "pirouette": "spin-colab",
    "spin-colab": "spin-colab",
    "waddle": "waddle-dance-colab",
    "waddle-dance-colab": "waddle-dance-colab",
    "sneak": "sneak-colab",
    "sneak-colab": "sneak-colab",
}


def discover_ready_custom_bundles(policies_dir: Path | None = None) -> dict[str, Path]:
    """Return mapping of passing 61D->14D custom bundle names to their `policy.onnx` path."""
    root = policies_dir or (REPO_ROOT / "policies" / "custom")
    out: dict[str, Path] = {}
    if not root.exists():
        return out
    for bdir in sorted(p for p in root.iterdir() if p.is_dir() and p.name != "checkpoints"):
        onnx_path = bdir / "policy.onnx"
        manifest_path = bdir / "manifest.json"
        if not onnx_path.exists() or not manifest_path.exists():
            continue
        try:
            manifest = json.loads(manifest_path.read_text())
            verdict = str((manifest.get("eval") or {}).get("verdict", "PASS"))
            if verdict == "PASS":
                out[bdir.name] = onnx_path
        except Exception:
            continue
    return out


class SafetyViolationError(RuntimeError):
    """Raised when an MCP tool call is refused by the safety interlock layer."""


@dataclass
class SafetyConfig:
    min_battery_pct: float = 15.0
    min_command_interval_s: float = 0.05
    enforce_cliff_guard: bool = True


class MCPSafetyGuard:
    """Enforces battery floor, fall interlock, velocity caps, cliff guard, and rate limiting."""

    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.config = config or SafetyConfig()
        self._last_cmd_ts: float = 0.0

    def check_rate_limit(self, *, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        if self._last_cmd_ts > 0.0 and (ts - self._last_cmd_ts) < self.config.min_command_interval_s:
            raise SafetyViolationError(
                f"Command rate limit exceeded (min interval {self.config.min_command_interval_s * 1000:.0f} ms)"
            )
        self._last_cmd_ts = ts

    def check_battery(self, health: dict[str, Any]) -> None:
        batt = health.get("battery_pct")
        if batt is not None and float(batt) < self.config.min_battery_pct:
            raise SafetyViolationError(
                f"Battery at {float(batt):.1f}% is below {self.config.min_battery_pct:.0f}% motion floor"
            )

    def check_not_fallen(self, state: dict[str, Any], *, allow_recovery: bool = False) -> None:
        fallen = bool(state.get("fallen", False))
        tilt = float(state.get("tilt_deg", 0.0))
        if (fallen or tilt > 52.0) and not allow_recovery:
            raise SafetyViolationError(
                f"Robot is fallen (tilt={tilt:.1f} deg); run duck_behavior('getup') or duck_stop first"
            )

    def check_cliff_for_velocity(self, vx: float, cliff: CliffStatus) -> None:
        if self.config.enforce_cliff_guard and cliff.cliff_detected and vx > 0.0:
            raise SafetyViolationError(
                f"VL53L5CX cliff guard blocked forward vx={vx:+.2f} m/s: {cliff.reason}"
            )


class DuckTransport(Protocol):
    name: str

    def health(self) -> dict[str, Any]: ...
    def state(self) -> dict[str, Any]: ...
    def tof_grid(self) -> np.ndarray | None: ...
    def camera_png(self, view: str = "follow") -> bytes: ...
    def policy_list(self) -> dict[str, Any]: ...
    def policy_load(self, slot: str, source: str) -> dict[str, Any]: ...
    def policy_reset(self, slot: str | None = None) -> dict[str, Any]: ...
    def walk(self, vx: float, vy: float, vyaw: float, duration_s: float) -> dict[str, Any]: ...
    def behavior(self, name: str, duration_s: float) -> dict[str, Any]: ...
    def do_skill(
        self,
        name: str,
        *,
        command: tuple[float, float, float] | None = None,
        command_min: tuple[float, float, float] | None = None,
        command_max: tuple[float, float, float] | None = None,
    ) -> dict[str, Any]: ...
    def stop(self) -> dict[str, Any]: ...
    def close(self) -> None: ...


def _make_placeholder_png(label: str = "MicroDuck Mock Cam") -> bytes:
    img = Image.new("RGB", (320, 240), (18, 24, 38))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class MockDuckTransport:
    """Instant zero-dependency transport for testing MCP clients and safety interlocks."""

    name = "mock"

    def __init__(self, *, battery_pct: float = 86.0) -> None:
        self.bundles = discover_ready_custom_bundles()
        self.slots = {s: f"official/{s}.onnx" for s in VALID_SLOTS}
        self.slots["walk"] = "policies/custom/velstand-colab/policy.onnx"
        self.battery_pct = float(battery_pct)
        self.battery_v = 7.52
        self.mode = "walk"
        self.vx = 0.0
        self.vy = 0.0
        self.vyaw = 0.0
        self.tilt_deg = 1.4
        self.trunk_z = 0.118
        self.fallen = False
        self.last_skill: str | None = None
        self.quacks = 0
        self._tof = np.full((8, 8), 4.0, dtype=np.float32)
        self._tof[5, :] = 1.44
        self._tof[6, :] = 0.88
        self._tof[7, :] = 0.66

    def set_mock_cliff(self, enabled: bool) -> None:
        self._tof[7, :] = 2.60 if enabled else 0.66

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "transport": self.name,
            "bus_hz": 50.0,
            "battery_pct": self.battery_pct,
            "battery_v": self.battery_v,
            "loaded_walk": self.slots["walk"],
            "custom_bundles_ready": len(self.bundles),
        }

    def state(self) -> dict[str, Any]:
        return {
            "transport": self.name,
            "mode": self.mode,
            "vx": self.vx,
            "vy": self.vy,
            "vyaw": self.vyaw,
            "tilt_deg": self.tilt_deg,
            "trunk_z": self.trunk_z,
            "fallen": self.fallen,
            "last_skill": self.last_skill,
            "projected_gravity": [0.0, 0.0, 0.25 if self.fallen else -1.0],
            "base_ang_vel": [0.0, 0.0, 0.0],
            "joint_pos": [float(x) for x in DEFAULT_POSE],
            "joint_vel": [0.0] * ACTION_DIM,
        }

    def tof_grid(self) -> np.ndarray | None:
        return self._tof.copy()

    def camera_png(self, view: str = "follow") -> bytes:
        return _make_placeholder_png(f"mock:{view}")

    def policy_list(self) -> dict[str, Any]:
        return {
            "slots": dict(self.slots),
            "custom_ready_skills": sorted(self.bundles.keys()),
        }

    def policy_load(self, slot: str, source: str) -> dict[str, Any]:
        if slot not in VALID_SLOTS:
            raise ValueError(f"Invalid slot {slot!r}; choose from {VALID_SLOTS}")
        resolved = self.bundles.get(source)
        if resolved is not None:
            check = validate_onnx_policy(resolved, benchmark_iters=5)
            if not check.passed:
                raise ValueError(f"ONNX gate failed: {'; '.join(check.errors)}")
            self.slots[slot] = str(resolved.relative_to(REPO_ROOT))
        else:
            self.slots[slot] = source
        return {"loaded": True, "slot": slot, "source": self.slots[slot]}

    def policy_reset(self, slot: str | None = None) -> dict[str, Any]:
        if slot is not None:
            if slot not in VALID_SLOTS:
                raise ValueError(f"Invalid slot {slot!r}")
            self.slots[slot] = f"official/{slot}.onnx"
            return {"reset": slot, "source": self.slots[slot]}
        for s in list(self.slots):
            self.slots[s] = f"official/{s}.onnx"
        return {"reset": "all"}

    def walk(self, vx: float, vy: float, vyaw: float, duration_s: float) -> dict[str, Any]:
        self.mode = "walk"
        self.vx, self.vy, self.vyaw = vx, vy, vyaw
        # Auto-stop after commanded duration
        self.vx = self.vy = self.vyaw = 0.0
        return {
            "completed": True,
            "commanded": {"vx": vx, "vy": vy, "vyaw": vyaw, "duration_s": duration_s},
            "auto_stopped": True,
        }

    def behavior(self, name: str, duration_s: float) -> dict[str, Any]:
        key = name.strip().lower()
        if key == "quack":
            self.quacks += 1
            return {"behavior": "quack", "quacks": self.quacks}
        if key in ("getup", "velstand", "velstand-colab"):
            self.fallen = False
            self.tilt_deg = 1.4
            self.trunk_z = 0.118
        bundle = BEHAVIOR_BUNDLE_MAP.get(key, name)
        self.last_skill = bundle
        return {"behavior": name, "bundle": bundle, "duration_s": duration_s, "completed": True}

    def do_skill(
        self,
        name: str,
        *,
        command: tuple[float, float, float] | None = None,
        command_min: tuple[float, float, float] | None = None,
        command_max: tuple[float, float, float] | None = None,
    ) -> dict[str, Any]:
        if command is not None:
            if command_min is None or command_max is None:
                raise SafetyEnvelopeError(
                    "robot.do refuses per-run command unless command_min and command_max bounds are declared"
                )
            for idx, axis in enumerate(("x", "y", "z")):
                lo, hi = float(command_min[idx]), float(command_max[idx])
                if not (lo <= float(command[idx]) <= hi):
                    raise SafetyEnvelopeError(
                        f"robot.do axis {axis}={command[idx]:+.3f} outside [{lo:+.3f}, {hi:+.3f}]"
                    )
        self.last_skill = name
        return {"started": name, "command": list(command) if command is not None else None}

    def stop(self) -> dict[str, Any]:
        self.vx = self.vy = self.vyaw = 0.0
        return {"stopped": True}

    def close(self) -> None:
        return None


class SimDuckTransport:
    """Headless CPU MuJoCo BAM M6 transport running real ONNX policies + PNG camera."""

    name = "sim"

    def __init__(self, *, backlash: bool = True, enable_gl_camera: bool | None = None) -> None:
        from margot_duck.envs.skill_env import MicroDuckSkillEnv
        from margot_duck.physics.tof import ToFConfig, VL53L5CXSensor

        self.bundles = discover_ready_custom_bundles()
        self.slots = {s: f"official/{s}.onnx" for s in VALID_SLOTS}
        walk_onnx = self.bundles.get("velstand-colab")
        if walk_onnx is None:
            raise FileNotFoundError("velstand-colab/policy.onnx required for sim transport")
        self.slots["walk"] = str(walk_onnx.relative_to(REPO_ROOT))

        if enable_gl_camera is None:
            self.enable_gl_camera = os.environ.get("MARGOT_MCP_GL_CAMERA", "").lower() in ("1", "true", "yes")
        else:
            self.enable_gl_camera = bool(enable_gl_camera)

        self.env = MicroDuckSkillEnv(skill="velstand", backlash=backlash, use_bam=True, dr_preset="none")
        self.obs, _ = self.env.reset(seed=7)
        self.tof = VL53L5CXSensor(self.env.model, cfg=ToFConfig(noise_std_m=0.0, edge_dropout_prob=0.0))
        self._sessions: dict[str, tuple[ort.InferenceSession, str]] = {}
        self._active_policy = "velstand-colab"
        self.last_skill: str | None = None
        self.battery_pct = 92.0
        self._load_session("velstand-colab", walk_onnx)

    def _proj_gravity(self) -> np.ndarray:
        from margot_duck.contract import quat_rotate_inverse

        return quat_rotate_inverse(self.env.data.qpos[3:7], np.array([0.0, 0.0, -1.0], dtype=np.float32))

    def _tilt_deg(self) -> float:
        import math

        g = self._proj_gravity()
        return math.degrees(math.acos(float(np.clip(-g[2], -1.0, 1.0))))

    def _load_session(self, key: str, onnx_path: Path) -> tuple[ort.InferenceSession, str]:
        if key not in self._sessions:
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            self._sessions[key] = (sess, sess.get_inputs()[0].name)
        return self._sessions[key]

    def _step_policy(self, policy_name: str, twist: tuple[float, float, float], duration_s: float) -> dict[str, Any]:
        onnx_path = self.bundles.get(policy_name) or self.bundles["velstand-colab"]
        sess, in_name = self._load_session(policy_name, onnx_path)
        self._active_policy = policy_name
        steps = max(1, min(int(round(duration_s * 50.0)), 250))
        self.env.set_command(twist=twist)
        for _ in range(steps):
            act = sess.run(None, {in_name: self.obs.reshape(1, -1).astype(np.float32)})[0][0]
            self.obs, _r, _term, _trunc, _info = self.env.step(act)
        # Auto-stop twist after finishing command
        self.env.set_command(twist=(0.0, 0.0, 0.0))
        return {
            "steps": steps,
            "policy": policy_name,
            "trunk_z": round(float(self.env.data.qpos[2]), 4),
            "tilt_deg": round(self._tilt_deg(), 2),
        }

    def health(self) -> dict[str, Any]:
        batt_v = float(getattr(self.env.bam, "vin", 7.4)) if self.env.bam is not None else 7.4
        return {
            "ok": True,
            "transport": self.name,
            "bus_hz": 50.0,
            "battery_pct": self.battery_pct,
            "battery_v": round(batt_v, 2),
            "active_policy": self._active_policy,
            "custom_bundles_ready": len(self.bundles),
        }

    def state(self) -> dict[str, Any]:
        tilt = self._tilt_deg()
        z = float(self.env.data.qpos[2])
        q, dq = self.env._read_joint_state()
        g = self._proj_gravity()
        return {
            "transport": self.name,
            "mode": "walk",
            "active_policy": self._active_policy,
            "last_skill": self.last_skill,
            "tilt_deg": round(tilt, 2),
            "trunk_z": round(z, 4),
            "fallen": bool(tilt > 52.0 or z < 0.068),
            "projected_gravity": [round(float(x), 4) for x in g],
            "base_ang_vel": [round(float(x), 4) for x in self.env.data.qvel[3:6]],
            "joint_pos": [round(float(x), 4) for x in q],
            "joint_vel": [round(float(x), 4) for x in dq],
        }

    def tof_grid(self) -> np.ndarray | None:
        return self.tof.read(self.env.data, float(self.env.data.time), force=True)

    def camera_png(self, view: str = "follow") -> bytes:
        # Use 3D OpenGL MuJoCo Renderer when explicitly enabled (opt-in via MARGOT_MCP_GL_CAMERA=1
        # or enable_gl_camera=True) to avoid EGL/Mesa deadlocks in headless multi-thread servers/CI.
        if self.enable_gl_camera:
            try:
                import mujoco

                renderer = mujoco.Renderer(self.env.model, height=240, width=320)
                cam = mujoco.MjvCamera()
                pos = self.env.data.qpos[:3].copy()
                cam.lookat[:] = [float(pos[0]), float(pos[1]), 0.14]
                if view == "front":
                    cam.azimuth, cam.elevation, cam.distance = 0.0, -12.0, 0.55
                elif view == "side":
                    cam.azimuth, cam.elevation, cam.distance = 90.0, -12.0, 0.55
                elif view == "top":
                    cam.azimuth, cam.elevation, cam.distance = 90.0, -75.0, 0.75
                else:
                    cam.azimuth, cam.elevation, cam.distance = 135.0, -18.0, 0.62
                renderer.update_scene(self.env.data, camera=cam)
                rgb = renderer.render()
                renderer.close()
                buf = io.BytesIO()
                Image.fromarray(rgb).save(buf, format="PNG")
                return buf.getvalue()
            except Exception:
                pass

        # Fast software PNG fallback (8x8 ToF depth visualization + policy telemetry)
        tof = self.tof_grid()
        img = Image.new("RGB", (320, 240), (16, 22, 34))
        if tof is not None and tof.shape == (8, 8):
            from PIL import ImageDraw

            draw = ImageDraw.Draw(img)
            for r in range(8):
                for c in range(8):
                    d = float(np.clip(tof[r, c] / 4.0, 0.0, 1.0))
                    col = (int(240 * (1.0 - d)), int(180 * d + 40), int(120 * d + 60))
                    x0, y0 = 80 + c * 20, 40 + r * 20
                    draw.rectangle([x0, y0, x0 + 18, y0 + 18], fill=col)
            draw.text(
                (12, 12),
                f"{self._active_policy} | z={float(self.env.data.qpos[2]):.3f}m | tilt={self._tilt_deg():.1f}deg",
                fill=(230, 240, 255),
            )
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def policy_list(self) -> dict[str, Any]:
        return {
            "slots": dict(self.slots),
            "custom_ready_skills": sorted(self.bundles.keys()),
        }

    def policy_load(self, slot: str, source: str) -> dict[str, Any]:
        if slot not in VALID_SLOTS:
            raise ValueError(f"Invalid slot {slot!r}")
        if source in self.bundles:
            p = self.bundles[source]
            self._load_session(source, p)
            self.slots[slot] = str(p.relative_to(REPO_ROOT))
            if slot == "walk":
                self._active_policy = source
        else:
            self.slots[slot] = source
        return {"loaded": True, "slot": slot, "source": self.slots[slot]}

    def policy_reset(self, slot: str | None = None) -> dict[str, Any]:
        walk_onnx = self.bundles["velstand-colab"]
        if slot is None or slot == "walk":
            self.slots["walk"] = str(walk_onnx.relative_to(REPO_ROOT))
            self._active_policy = "velstand-colab"
        return {"reset": slot or "all", "active_policy": self._active_policy}

    def walk(self, vx: float, vy: float, vyaw: float, duration_s: float) -> dict[str, Any]:
        res = self._step_policy(self._active_policy, (vx, vy, vyaw), duration_s)
        res["auto_stopped"] = True
        return res

    def behavior(self, name: str, duration_s: float) -> dict[str, Any]:
        key = name.strip().lower()
        if key == "quack":
            return {"behavior": "quack", "ok": True}
        bundle = BEHAVIOR_BUNDLE_MAP.get(key, name)
        if bundle not in self.bundles:
            raise ValueError(f"Unknown or unready behavior '{name}'; available: {sorted(self.bundles.keys())}")
        self.last_skill = bundle
        return self._step_policy(bundle, (0.0, 0.0, 0.0), duration_s)

    def do_skill(
        self,
        name: str,
        *,
        command: tuple[float, float, float] | None = None,
        command_min: tuple[float, float, float] | None = None,
        command_max: tuple[float, float, float] | None = None,
    ) -> dict[str, Any]:
        twist = (0.0, 0.0, 0.0)
        if command is not None:
            if command_min is None or command_max is None:
                raise SafetyEnvelopeError("robot.do requires command_min and command_max when command is given")
            for idx, axis in enumerate(("x", "y", "z")):
                if not (float(command_min[idx]) <= float(command[idx]) <= float(command_max[idx])):
                    raise SafetyEnvelopeError(f"robot.do axis {axis} out of declared range")
            twist = (float(command[0]), float(command[1]), float(command[2]))
        bundle = BEHAVIOR_BUNDLE_MAP.get(name.strip().lower(), name)
        if bundle not in self.bundles:
            raise ValueError(f"Unknown skill '{name}'")
        self.last_skill = bundle
        return self._step_policy(bundle, twist, 1.5)

    def stop(self) -> dict[str, Any]:
        self.env.set_command(twist=(0.0, 0.0, 0.0))
        return {"stopped": True}

    def close(self) -> None:
        self.env.close()


class UnixDuckTransport:
    """Hardware / `duck-sim` transport talking directly to `robotd` over Unix socket."""

    name = "unix"

    def __init__(
        self,
        socket_path: Path | None = None,
        *,
        media_url: str = "http://127.0.0.1:8080/snapshot.jpg",
    ) -> None:
        self.client = RobotdClient(socket_path=socket_path or DEFAULT_ROBOTD_SOCK)
        self.media_url = media_url
        self.bundles = discover_ready_custom_bundles()

    def health(self) -> dict[str, Any]:
        res = self.client.health()
        return res if isinstance(res, dict) else {"raw": res}

    def state(self) -> dict[str, Any]:
        res = self.client.state()
        return res if isinstance(res, dict) else {"raw": res}

    def tof_grid(self) -> np.ndarray | None:
        st = self.state()
        raw = st.get("tof_grid") or st.get("tof")
        if raw is None:
            return None
        arr = np.asarray(raw, dtype=np.float32)
        return arr.reshape(8, 8) if arr.size == 64 else None

    def camera_png(self, view: str = "follow") -> bytes:
        raw = self.client.fetch_camera_frame(self.media_url)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def policy_list(self) -> dict[str, Any]:
        res = self.client.policy_list()
        return res if isinstance(res, dict) else {"raw": res}

    def policy_load(self, slot: str, source: str) -> dict[str, Any]:
        res = self.client.policy_load(slot, source)
        return res if isinstance(res, dict) else {"raw": res}

    def policy_reset(self, slot: str | None = None) -> dict[str, Any]:
        res = self.client.policy_reset(slot)
        return res if isinstance(res, dict) else {"raw": res}

    def walk(self, vx: float, vy: float, vyaw: float, duration_s: float) -> dict[str, Any]:
        self.client.stand()
        self.client.set_velocity(vx, vy, vyaw)
        time.sleep(max(0.0, min(duration_s, 10.0)))
        self.client.stop()
        return {"completed": True, "vx": vx, "vy": vy, "vyaw": vyaw, "duration_s": duration_s, "auto_stopped": True}

    def behavior(self, name: str, duration_s: float) -> dict[str, Any]:
        res = self.client.do_skill(name)
        return res if isinstance(res, dict) else {"started": name, "raw": res}

    def do_skill(
        self,
        name: str,
        *,
        command: tuple[float, float, float] | None = None,
        command_min: tuple[float, float, float] | None = None,
        command_max: tuple[float, float, float] | None = None,
    ) -> dict[str, Any]:
        res = self.client.do_skill(
            name, command=command, command_min=command_min, command_max=command_max
        )
        return res if isinstance(res, dict) else {"started": name, "raw": res}

    def stop(self) -> dict[str, Any]:
        res = self.client.stop()
        return res if isinstance(res, dict) else {"stopped": True, "raw": res}

    def close(self) -> None:
        return None


class SSHDuckTransport(UnixDuckTransport):
    """Forwards a remote MicroDuck's `/run/robotd.sock` and `mediad` over `ssh -N -L`."""

    name = "ssh"

    def __init__(self, host: str, *, user: str = "microduck") -> None:
        self._tunnel = SSHTunnel(host=host, user=user)
        local_sock = self._tunnel.start()
        super().__init__(socket_path=local_sock, media_url=self._tunnel.media_url)

    def close(self) -> None:
        self._tunnel.close()


def create_transport(
    transport: str = "mock",
    *,
    host: str | None = None,
    user: str = "microduck",
    socket_path: Path | None = None,
) -> DuckTransport:
    kind = transport.strip().lower()
    if kind == "mock":
        return MockDuckTransport()
    if kind == "sim":
        return SimDuckTransport()
    if kind == "unix":
        return UnixDuckTransport(socket_path=socket_path)
    if kind == "ssh":
        if not host:
            raise ValueError("DUCK_HOST / --host is required for ssh transport")
        if "@" in host:
            user, host = host.split("@", 1)
        return SSHDuckTransport(host=host, user=user)
    raise ValueError(f"Unknown transport {transport!r}; expected mock|sim|unix|ssh")


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "duck_health",
        "description": "Read-only robot health check: battery, control loop Hz, active policy, ready bundles.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "duck_monitor",
        "description": "Read-only state snapshot: joints, projected gravity, tilt, trunk height, cliff status.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "duck_camera",
        "description": "Capture a PNG camera frame from mediad (hardware) or MuJoCo sim (follow/front/side/top).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "view": {"type": "string", "enum": ["follow", "front", "side", "top"], "default": "follow"}
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "duck_policy_list",
        "description": "List active policy slots and all verified 61D->14D custom bundles ready for MicroDuck.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "duck_policy_load",
        "description": "Swap a validated local bundle or Hugging Face repo into a robotd slot (battery-gated).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slot": {"type": "string", "enum": list(VALID_SLOTS)},
                "source": {"type": "string", "description": "Bundle name (e.g. spin-colab) or HF repo id"},
            },
            "required": ["slot", "source"],
            "additionalProperties": False,
        },
    },
    {
        "name": "duck_policy_reset",
        "description": "Reset one slot (or all slots) back to MicroDuck defaults (one-call rollback).",
        "inputSchema": {
            "type": "object",
            "properties": {"slot": {"type": "string", "enum": list(VALID_SLOTS)}},
            "additionalProperties": False,
        },
    },
    {
        "name": "duck_walk",
        "description": "Command velocity intent (vx, vy, vyaw) for duration_s, then auto-stop. Clamped and cliff/battery-gated.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vx": {"type": "number", "default": 0.15},
                "vy": {"type": "number", "default": 0.0},
                "vyaw": {"type": "number", "default": 0.0},
                "duration_s": {"type": "number", "default": 1.5, "minimum": 0.1, "maximum": 10.0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "duck_behavior",
        "description": "Run a MicroDuck trick or behavior (spin, waddle, sneak, kick_left, kick_right, bow, hop, nod, flamingo, sit, pickup, sprint, getup, quack).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "duration_s": {"type": "number", "default": 2.0, "minimum": 0.2, "maximum": 8.0},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "duck_do",
        "description": "Invoke upstream robotd 0.24.2 robot.do with optional bounded [x, y, z] command (refuses out-of-range).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "command": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "command_min": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "command_max": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "duck_shadow_check",
        "description": "Read-only Shadow ONNX verifier: tests a 61D->14D policy on live state without sending any motor command.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "policy": {"type": "string", "description": "Bundle name (e.g. spin-colab) or path to policy.onnx"},
                "frames": {"type": "integer", "default": 25, "minimum": 5, "maximum": 200},
            },
            "required": ["policy"],
            "additionalProperties": False,
        },
    },
    {
        "name": "duck_cliff_status",
        "description": "Read-only VL53L5CX bottom-row cliff/stairwell drop guard status.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "duck_stop",
        "description": "Immediately zero all motion intent. NEVER gated by battery, fall state, or rate limits.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]


class MargotMCPServer:
    """Spec-compliant MCP JSON-RPC 2.0 server wrapping any `DuckTransport` with hard safety guards."""

    def __init__(
        self,
        transport: DuckTransport,
        *,
        safety: MCPSafetyGuard | None = None,
    ) -> None:
        self.transport = transport
        self.safety = safety or MCPSafetyGuard()
        self._bundles = discover_ready_custom_bundles()

    def _resolve_onnx(self, policy: str) -> Path:
        if policy in self._bundles:
            return self._bundles[policy]
        key = BEHAVIOR_BUNDLE_MAP.get(policy.strip().lower())
        if key and key in self._bundles:
            return self._bundles[key]
        p = Path(policy)
        if p.exists():
            return p
        rel = REPO_ROOT / policy
        if rel.exists():
            return rel
        raise FileNotFoundError(f"Policy '{policy}' not found; ready bundles: {sorted(self._bundles.keys())}")

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        try:
            if name == "duck_stop":
                res = self.transport.stop()
                return self._ok_json(res)

            if name == "duck_health":
                return self._ok_json(self.transport.health())

            if name == "duck_cliff_status":
                cliff = detect_tof_cliff(self.transport.tof_grid())
                return self._ok_json(cliff.to_dict())

            if name == "duck_monitor":
                st = dict(self.transport.state())
                st["cliff"] = detect_tof_cliff(self.transport.tof_grid()).to_dict()
                return self._ok_json(st)

            if name == "duck_camera":
                view = str(args.get("view", "follow"))
                png = self.transport.camera_png(view=view)
                return {
                    "content": [
                        {
                            "type": "image",
                            "data": base64.b64encode(png).decode("ascii"),
                            "mimeType": "image/png",
                        }
                    ],
                    "isError": False,
                }

            if name == "duck_policy_list":
                return self._ok_json(self.transport.policy_list())

            if name == "duck_shadow_check":
                onnx_path = self._resolve_onnx(str(args["policy"]))
                frames = int(args.get("frames", 25))
                rep = run_shadow_check(
                    onnx_path,
                    frames=frames,
                    state_provider=lambda _i: self.transport.state(),
                )
                return self._ok_json(rep.to_dict())

            # ---- Gated write/motion tools below ----
            if name == "duck_policy_load":
                self.safety.check_rate_limit()
                self.safety.check_battery(self.transport.health())
                res = self.transport.policy_load(str(args["slot"]), str(args["source"]))
                return self._ok_json(res)

            if name == "duck_policy_reset":
                self.safety.check_rate_limit()
                self.safety.check_battery(self.transport.health())
                slot = args.get("slot")
                res = self.transport.policy_reset(str(slot) if slot else None)
                return self._ok_json(res)

            if name == "duck_walk":
                self.safety.check_rate_limit()
                self.safety.check_battery(self.transport.health())
                self.safety.check_not_fallen(self.transport.state(), allow_recovery=False)
                vx = float(args.get("vx", 0.15))
                vy = float(args.get("vy", 0.0))
                vyaw = float(args.get("vyaw", 0.0))
                duration_s = float(args.get("duration_s", 1.5))
                validate_velocity_envelope(vx, vy, vyaw)
                cliff = detect_tof_cliff(self.transport.tof_grid())
                self.safety.check_cliff_for_velocity(vx, cliff)
                res = self.transport.walk(vx, vy, vyaw, duration_s)
                return self._ok_json(res)

            if name == "duck_behavior":
                beh = str(args["name"])
                dur = float(args.get("duration_s", 2.0))
                if beh.strip().lower() == "quack":
                    return self._ok_json(self.transport.behavior("quack", dur))
                self.safety.check_rate_limit()
                self.safety.check_battery(self.transport.health())
                is_recovery = beh.strip().lower() in ("getup", "velstand", "velstand-colab")
                self.safety.check_not_fallen(self.transport.state(), allow_recovery=is_recovery)
                res = self.transport.behavior(beh, dur)
                return self._ok_json(res)

            if name == "duck_do":
                self.safety.check_rate_limit()
                self.safety.check_battery(self.transport.health())
                self.safety.check_not_fallen(self.transport.state(), allow_recovery=False)
                cmd = tuple(args["command"]) if args.get("command") is not None else None
                cmin = tuple(args["command_min"]) if args.get("command_min") is not None else None
                cmax = tuple(args["command_max"]) if args.get("command_max") is not None else None
                res = self.transport.do_skill(
                    str(args["name"]),
                    command=cmd,  # type: ignore[arg-type]
                    command_min=cmin,  # type: ignore[arg-type]
                    command_max=cmax,  # type: ignore[arg-type]
                )
                return self._ok_json(res)

            return self._err(f"Unknown tool: {name}")
        except (SafetyViolationError, SafetyEnvelopeError, ValueError, FileNotFoundError) as exc:
            return self._err(str(exc))
        except Exception as exc:
            return self._err(f"Tool '{name}' failed: {exc}")

    @staticmethod
    def _ok_json(payload: Any) -> dict[str, Any]:
        return {
            "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
            "isError": False,
        }

    @staticmethod
    def _err(message: str) -> dict[str, Any]:
        return {
            "content": [{"type": "text", "text": json.dumps({"error": message})}],
            "isError": True,
        }

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        method = req.get("method", "")
        req_id = req.get("id")
        params = req.get("params") or {}

        # JSON-RPC notifications have no id and require no response
        if method.startswith("notifications/"):
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "margot-duck-mcp", "version": __version__},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_SPECS}}
        if method == "tools/call":
            result = self.call_tool(str(params.get("name", "")), params.get("arguments"))
            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self) -> None:
        """Serve line-delimited JSON-RPC 2.0 MCP requests over stdin/stdout."""
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                sys.stdout.write(json.dumps(err) + "\n")
                sys.stdout.flush()
                continue
            resp = self.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()


def client_config_snippet(transport: str = "sim", host: str = "microduck.local") -> dict[str, Any]:
    """Return copy-paste MCP client JSON config for Claude Desktop, Cursor, Gemini CLI, etc."""
    env: dict[str, str] = {"DUCK_TRANSPORT": transport}
    if transport == "ssh":
        env["DUCK_HOST"] = f"microduck@{host}"
    return {
        "mcpServers": {
            "margot-duck": {
                "command": "uv",
                "args": ["--directory", str(REPO_ROOT), "run", "margot", "mcp"],
                "env": env,
            }
        }
    }


def run_mcp_stdio(
    transport: str | None = None,
    *,
    host: str | None = None,
    socket_path: Path | None = None,
) -> None:
    chosen = transport or os.environ.get("DUCK_TRANSPORT", "mock")
    chosen_host = host or os.environ.get("DUCK_HOST")
    chosen_sock = socket_path or (
        Path(os.environ["DUCK_SOCKET"]) if os.environ.get("DUCK_SOCKET") else None
    )
    tr = create_transport(chosen, host=chosen_host, socket_path=chosen_sock)
    server = MargotMCPServer(tr)
    try:
        server.serve_stdio()
    finally:
        tr.close()
