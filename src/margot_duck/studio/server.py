"""FastAPI + WebSocket live 3D simulation studio & training dashboard for MicroDuck.

Zero Node/npm build required: run `uv run margot studio` and open the browser URL.
Features:
  - Streams 30 Hz live BAM M6 MuJoCo poses (with real MicroDuck STL meshes!)
  - Hot-swap ANY official or locally trained 61D->14D ONNX policy mid-stride
  - Interactive teleop (twist, head pose, body tilt), external shoves, forced spawns
  - Live VL53L5CX 8x8 ToF heatmap, 14-joint BAM torque/angle bars, voltage sag telemetry
  - Browse registered skills, reward terms, and training run learning curves
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from margot_duck.contract import (
    DEFAULT_POSE,
    JOINT_NAMES,
    OBS_DIM,
    OFFICIAL_POLICIES_DIR,
    REPO_ROOT,
    get_robot_assets_dir,
)
from margot_duck.envs.skill_env import MicroDuckSkillEnv
from margot_duck.physics.bam import XL330_MAX_TORQUE, BamActuatorConfig
from margot_duck.physics.domain_rand import DRConfig
from margot_duck.physics.tof import ToFConfig, VL53L5CXSensor
from margot_duck.rewards.registry import list_reward_terms
from margot_duck.skills.base import SpawnMode, list_skills

STATIC_DIR = Path(__file__).parent / "static"


class CommandPayload(BaseModel):
    vx: float = 0.0
    vy: float = 0.0
    vyaw: float = 0.0
    head: list[float] | None = None
    body: list[float] | None = None


class PolicyLoadPayload(BaseModel):
    path: str


class PushPayload(BaseModel):
    dvx: float = 0.20
    dvy: float = 0.15


class ResetPayload(BaseModel):
    spawn_mode: SpawnMode = "standing"
    backlash: bool | None = None
    vin: float | None = None


class _StudioSimEngine:
    """Thread-safe real-time 50 Hz BAM M6 MuJoCo simulator managed by FastAPI."""

    def __init__(self, initial_policy: Path | None = None, backlash: bool = False) -> None:
        self._lock = threading.Lock()
        self.backlash = backlash
        self.vin = 7.4
        self.paused = False
        self.policy_path: Path | None = None
        self._sess: ort.InferenceSession | None = None
        self._in0_name: str = "obs"
        self._extra_state: dict[str, np.ndarray] = {}

        self.env = self._build_env(backlash=backlash, vin=self.vin)
        self.tof = VL53L5CXSensor(self.env.model, cfg=ToFConfig(noise_std_m=0.0, edge_dropout_prob=0.0))
        self._obs, _ = self.env.reset(seed=42, options={"spawn_mode": "standing"})
        self._last_info: dict[str, Any] = {}
        self._last_tof = self.tof.read(self.env.data, sim_time=0.0, force=True)

        # Auto-load initial or default official policy if available
        candidate = initial_policy
        if candidate is None:
            for fname in ("velstand.onnx", "alpha_walking.onnx", "alpha_stand.onnx"):
                p = OFFICIAL_POLICIES_DIR / fname
                if p.exists():
                    candidate = p
                    break
        if candidate is not None and candidate.exists():
            self.load_policy(candidate)

    def _build_env(self, *, backlash: bool, vin: float) -> MicroDuckSkillEnv:
        env = MicroDuckSkillEnv(
            skill="velstand",
            model_variant="walk",
            backlash=backlash,
            use_bam=True,
            bam_cfg=BamActuatorConfig(vin=vin, delay_min_lag=4, delay_max_lag=4),
            dr_cfg=DRConfig.disabled(),
            forced_spawn="standing",
            fixed_twist=(0.0, 0.0, 0.0),
        )
        # Never terminate automatically in interactive studio so you can watch falls/recoveries
        env._max_steps = 10_000_000
        return env

    def load_policy(self, path: Path) -> str:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Policy not found: {path}")
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inputs = sess.get_inputs()
        extra_state: dict[str, np.ndarray] = {}
        for inp in inputs[1:]:
            shape = [1 if (not isinstance(d, int) or d <= 0) else d for d in inp.shape]
            extra_state[inp.name] = np.zeros(shape, dtype=np.float32)
        with self._lock:
            self._sess = sess
            self._in0_name = inputs[0].name
            self._extra_state = extra_state
            self.policy_path = path
        return str(path)

    def set_command(self, cmd: CommandPayload) -> None:
        with self._lock:
            self.env.set_command(
                twist=(
                    float(np.clip(cmd.vx, -0.45, 0.45)),
                    float(np.clip(cmd.vy, -0.35, 0.35)),
                    float(np.clip(cmd.vyaw, -1.2, 1.2)),
                ),
                head=cmd.head if cmd.head and len(cmd.head) == 4 else None,
                body=cmd.body if cmd.body and len(cmd.body) == 6 else None,
            )

    def push(self, dvx: float, dvy: float) -> None:
        with self._lock:
            self.env.apply_external_push(dvx, dvy)

    def reset(self, req: ResetPayload) -> None:
        with self._lock:
            rebuild = (req.backlash is not None and req.backlash != self.backlash) or (
                req.vin is not None and abs(req.vin - self.vin) > 1e-3
            )
            if req.backlash is not None:
                self.backlash = req.backlash
            if req.vin is not None:
                self.vin = req.vin
            if rebuild:
                self.env.close()
                self.env = self._build_env(backlash=self.backlash, vin=self.vin)
                self.tof = VL53L5CXSensor(
                    self.env.model, cfg=ToFConfig(noise_std_m=0.0, edge_dropout_prob=0.0)
                )
            self._obs, _ = self.env.reset(seed=42, options={"spawn_mode": req.spawn_mode})
            for _k, arr in self._extra_state.items():
                arr.fill(0.0)
            self.tof.reset()
            self._last_tof = self.tof.read(self.env.data, sim_time=0.0, force=True)

    def step_once(self) -> dict[str, Any]:
        with self._lock:
            if not self.paused:
                if self._sess is not None:
                    feed = {
                        self._in0_name: self._obs.astype(np.float32).reshape(1, OBS_DIM),
                        **self._extra_state,
                    }
                    outs = self._sess.run(None, feed)
                    act = np.asarray(outs[0][0], dtype=np.float32)
                    if len(outs) > 1 and len(self._extra_state) > 0:
                        for inp, out_val in zip(self._sess.get_inputs()[1:], outs[1:], strict=False):
                            self._extra_state[inp.name] = np.asarray(out_val, dtype=np.float32)
                else:
                    act = np.zeros(14, dtype=np.float32)

                self._obs, _r, _term, _trunc, info = self.env.step(act)
                self._last_info = info
                self._last_tof = self.tof.read(self.env.data, sim_time=float(info["sim_time"]))

            # Extract world transforms for all non-world bodies
            bodies = []
            for bid in range(1, self.env.model.nbody):
                name = mujoco.mj_id2name(self.env.model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
                bodies.append(
                    {
                        "name": name,
                        "pos": np.round(self.env.data.xpos[bid], 5).tolist(),
                        "quat": np.round(self.env.data.xquat[bid], 5).tolist(),  # wxyz
                    }
                )

            q, dq = self.env._read_joint_state()
            tau = (
                self.env.bam.applied_torque.tolist()
                if self.env.bam is not None
                else [0.0] * 14
            )
            return {
                "sim_time": round(float(self._last_info.get("sim_time", 0.0)), 3),
                "policy": self.policy_path.name if self.policy_path else "hold_stand2",
                "backlash": self.backlash,
                "vin_eff": round(float(self.env.bam.vin_eff if self.env.bam else self.vin), 2),
                "trunk_z": round(float(self._last_info.get("trunk_z", 0.145)), 4),
                "tilt_deg": round(float(self._last_info.get("tilt_deg", 0.0)), 1),
                "lin_vel_body": [round(x, 3) for x in self._last_info.get("lin_vel_body", [0, 0, 0])],
                "twist_cmd": [round(float(x), 3) for x in self.env._twist_cmd],
                "foot_contacts": self._last_info.get("foot_contacts", [True, True]),
                "peak_torque_nm": round(float(self._last_info.get("peak_torque_nm", 0.0)), 3),
                "max_torque_limit": round(XL330_MAX_TORQUE, 3),
                "joints": [
                    {
                        "name": JOINT_NAMES[i],
                        "pos": round(float(q[i]), 3),
                        "default": round(float(DEFAULT_POSE[i]), 3),
                        "torque": round(float(tau[i]), 3),
                    }
                    for i in range(14)
                ],
                "tof": np.round(self._last_tof, 2).tolist(),
                "bodies": bodies,
            }

    def describe_scene_meshes(self) -> list[dict[str, Any]]:
        """Return visual mesh metadata per body so Three.js can render the real MicroDuck STLs."""
        with self._lock:
            m = self.env.model
            entries: list[dict[str, Any]] = []
            for gid in range(m.ngeom):
                if m.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
                    continue
                # Visual meshes in MicroDuck MJCF live in group 2 or have contype == 0
                if m.geom_contype[gid] != 0 and m.geom_group[gid] == 3:
                    continue
                mesh_id = int(m.geom_dataid[gid])
                if mesh_id < 0:
                    continue
                mesh_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, mesh_id) or ""
                bid = int(m.geom_bodyid[gid])
                bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
                rgba = m.geom_rgba[gid].tolist()
                entries.append(
                    {
                        "body": bname,
                        "mesh": mesh_name,
                        "pos": np.round(m.geom_pos[gid], 5).tolist(),
                        "quat": np.round(m.geom_quat[gid], 5).tolist(),
                        "rgba": [round(float(c), 3) for c in rgba],
                    }
                )
            return entries


def _discover_policies() -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    if OFFICIAL_POLICIES_DIR.exists():
        for p in sorted(OFFICIAL_POLICIES_DIR.glob("*.onnx")):
            found.append({"label": f"[official] {p.name}", "path": str(p), "group": "official"})
    runs_dir = REPO_ROOT / "runs"
    if runs_dir.exists():
        for p in sorted(runs_dir.glob("*/policy.onnx")):
            found.append({"label": f"[run] {p.parent.name}", "path": str(p), "group": "local"})
    exports_dir = REPO_ROOT / "exports"
    if exports_dir.exists():
        for p in sorted(exports_dir.glob("**/*.onnx")):
            found.append({"label": f"[export] {p.parent.name}/{p.name}", "path": str(p), "group": "export"})
    return found


def create_app(initial_policy: Path | None = None, backlash: bool = False) -> FastAPI:
    """Build the FastAPI Studio application (also testable via httpx TestClient)."""
    app = FastAPI(title="Margot Duck Studio", version="2.0.0")
    engine_holder: dict[str, _StudioSimEngine | None] = {"engine": None}

    def get_engine() -> _StudioSimEngine:
        if engine_holder["engine"] is None:
            engine_holder["engine"] = _StudioSimEngine(
                initial_policy=initial_policy, backlash=backlash
            )
        return engine_holder["engine"]

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "policies_found": len(_discover_policies()),
            "skills_registered": len(list_skills()),
        }

    @app.get("/api/policies")
    def api_policies() -> list[dict[str, str]]:
        return _discover_policies()

    @app.post("/api/policy/load")
    def api_load_policy(req: PolicyLoadPayload) -> dict[str, str]:
        try:
            loaded = get_engine().load_policy(Path(req.path))
            return {"loaded": loaded}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/command")
    def api_command(req: CommandPayload) -> dict[str, str]:
        get_engine().set_command(req)
        return {"status": "ok"}

    @app.post("/api/push")
    def api_push(req: PushPayload) -> dict[str, str]:
        get_engine().push(req.dvx, req.dvy)
        return {"status": "pushed"}

    @app.post("/api/reset")
    def api_reset(req: ResetPayload) -> dict[str, str]:
        get_engine().reset(req)
        return {"status": "reset"}

    @app.get("/api/scene/meshes")
    def api_scene_meshes() -> list[dict[str, Any]]:
        return get_engine().describe_scene_meshes()

    @app.get("/api/assets/{mesh_name}")
    def api_asset(mesh_name: str) -> FileResponse:
        safe = Path(mesh_name).name
        assets_dir = get_robot_assets_dir() / "assets"
        for cand in (assets_dir / safe, assets_dir / f"{safe}.stl", assets_dir / f"{safe}.STL"):
            if cand.exists():
                return FileResponse(cand)
        raise HTTPException(status_code=404, detail=f"Mesh not found: {safe}")

    @app.get("/api/skills")
    def api_skills() -> list[dict[str, Any]]:
        return [
            {
                "name": s.name,
                "title": s.title,
                "description": s.description,
                "model_variant": s.model_variant,
                "manifest_kind": s.manifest_kind,
                "use_symmetry": s.use_symmetry,
                "episode_seconds": s.episode_seconds,
                "mjlab_task_id": s.mjlab_task_id,
                "reward_weights": s.reward_weights,
            }
            for s in list_skills()
        ]

    @app.get("/api/rewards")
    def api_rewards() -> list[dict[str, str]]:
        return [
            {"name": r.name, "kind": r.kind, "description": r.description}
            for r in list_reward_terms()
        ]

    @app.get("/api/runs")
    def api_runs() -> list[dict[str, Any]]:
        runs_dir = REPO_ROOT / "runs"
        if not runs_dir.exists():
            return []
        out = []
        for meta_file in sorted(runs_dir.glob("*/run_meta.json"), reverse=True):
            try:
                data = json.loads(meta_file.read_text())
                data["has_onnx"] = (meta_file.parent / "policy.onnx").exists()
                out.append(data)
            except Exception:
                continue
        return out

    @app.get("/api/runs/{run_name}/metrics")
    def api_run_metrics(run_name: str) -> list[dict[str, Any]]:
        safe = Path(run_name).name
        mfile = REPO_ROOT / "runs" / safe / "metrics.jsonl"
        if not mfile.exists():
            return []
        rows = []
        for line in mfile.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    @app.websocket("/ws/sim")
    async def ws_sim(ws: WebSocket) -> None:
        await ws.accept()
        eng = get_engine()
        try:
            while True:
                t0 = time.perf_counter()
                frame = eng.step_once()
                await ws.send_json(frame)
                dt = time.perf_counter() - t0
                await asyncio.sleep(max(0.005, 0.02 - dt))
        except WebSocketDisconnect:
            return

    return app


def run_studio(
    host: str = "127.0.0.1",
    port: int = 8765,
    initial_policy: Path | None = None,
    backlash: bool = False,
) -> None:
    import uvicorn

    app = create_app(initial_policy=initial_policy, backlash=backlash)
    uvicorn.run(app, host=host, port=port, log_level="info")
