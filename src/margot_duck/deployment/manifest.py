"""Official Schema-2 MicroDuck policy manifest builder & ONNX validation gate.

Matches `pollen-robotics/microduck/docs/policy-manifest.md` and
`pollen-robotics/microduck_rl/src/mjlab_microduck/publish/manifest.py` verbatim so
bundles produced here can be installed directly onto a real MicroDuck with:
  - `sudo robotctl policy load <slot> <hf-user>/microduck-<name>`
  - `sudo robotctl policy add <name> <hf-user>/microduck-<name>`
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from margot_duck.contract import (
    ACTION_DIM,
    CTRL_HZ,
    MAX_ONNX_SIZE_BYTES,
    OBS_DIM,
    ROBOT_HW_REV,
    ROBOT_MODEL,
    ROBOT_SERVOS,
)

SCHEMA_VERSION = 2
MODEL_API_FEEDFORWARD = 1
MODEL_API_LSTM = 2
MODEL_API_MOUTH = 3
MOUTH_OBS_DIM = 65
MOUTH_ACTION_DIM = 15
VALID_MODEL_APIS = (MODEL_API_FEEDFORWARD, MODEL_API_LSTM, MODEL_API_MOUTH)
VALID_KINDS = ("episodic", "perpetual", "scripted")
VALID_ENTRY_POSES = ("standing", "seated")
VALID_ENCODINGS = ("constant", "phase", "posture_flag")
VALID_MOUTH_MODES = ("robot", "policy")
VALID_SLOTS = ("walk", "stand", "sitstand", "ground_pick", "kick_left", "kick_right", "roulade")
POLICY_FILE = "policy.onnx"
PREVIEW_FILE = "media/preview.mp4"


class ManifestError(ValueError):
    """Raised when a manifest violates the MicroDuck daemon schema-2 contract."""


@dataclass(frozen=True)
class OnnxCheckResult:
    path: Path
    size_bytes: int
    input_name: str
    output_name: str
    input_shape: list[Any]
    output_shape: list[Any]
    model_api: int
    mean_latency_ms: float
    p95_latency_ms: float
    zero_obs_action_norm: float
    passed: bool
    errors: list[str]


def validate_onnx_policy(onnx_path: Path, benchmark_iters: int = 50) -> OnnxCheckResult:
    """Run the exact ONNX shape, size, finiteness, and 50 Hz latency gate."""
    path = Path(onnx_path)
    errors: list[str] = []
    if not path.exists():
        raise FileNotFoundError(f"ONNX policy not found: {path}")

    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        errors.append("ONNX file is empty")
    if size_bytes > MAX_ONNX_SIZE_BYTES:
        errors.append(
            f"ONNX size {size_bytes / (1024**2):.1f} MiB exceeds 64 MiB Microduck Arena/daemon limit"
        )

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    outputs = sess.get_outputs()
    if not inputs or not outputs:
        raise ManifestError("ONNX graph has no inputs or outputs")

    in0, out0 = inputs[0], outputs[0]
    in_shape = list(in0.shape)
    out_shape = list(out0.shape)
    model_api = MODEL_API_LSTM if len(inputs) >= 3 else MODEL_API_FEEDFORWARD

    if len(in_shape) != 2 or in_shape[1] != OBS_DIM:
        errors.append(f"Expected obs input shape [batch, {OBS_DIM}], got {in_shape}")
    if len(out_shape) != 2 or out_shape[1] != ACTION_DIM:
        errors.append(f"Expected action output shape [batch, {ACTION_DIM}], got {out_shape}")

    # Smoke-test inference on zero and random inputs + measure latency
    feed_zero: dict[str, np.ndarray] = {in0.name: np.zeros((1, OBS_DIM), dtype=np.float32)}
    for extra_in in inputs[1:]:
        shape = [1 if (not isinstance(d, int) or d <= 0) else d for d in extra_in.shape]
        feed_zero[extra_in.name] = np.zeros(shape, dtype=np.float32)

    zero_act = np.asarray(sess.run(None, feed_zero)[0], dtype=np.float32)
    if zero_act.shape != (1, ACTION_DIM):
        errors.append(f"Runtime output shape {zero_act.shape} != (1, {ACTION_DIM})")
    if not np.all(np.isfinite(zero_act)):
        errors.append("Non-finite output on zero observation")
    zero_norm = float(np.linalg.norm(zero_act))

    rng = np.random.default_rng(7)
    latencies_ms: list[float] = []
    for _ in range(max(5, benchmark_iters)):
        feed = dict(feed_zero)
        feed[in0.name] = rng.normal(0.0, 0.5, size=(1, OBS_DIM)).astype(np.float32)
        t0 = time.perf_counter()
        out = np.asarray(sess.run(None, feed)[0], dtype=np.float32)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if not np.all(np.isfinite(out)):
            errors.append("Non-finite output on random observation")
            break

    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    if p95_ms > 15.0:
        errors.append(
            f"p95 inference latency {p95_ms:.2f} ms risks missing 20 ms (50 Hz) real-time budget"
        )

    return OnnxCheckResult(
        path=path,
        size_bytes=size_bytes,
        input_name=in0.name,
        output_name=out0.name,
        input_shape=in_shape,
        output_shape=out_shape,
        model_api=model_api,
        mean_latency_ms=round(mean_ms, 3),
        p95_latency_ms=round(p95_ms, 3),
        zero_obs_action_norm=round(zero_norm, 4),
        passed=len(errors) == 0,
        errors=errors,
    )


def build_manifest(
    *,
    name: str,
    kind: str,
    description: str,
    duration_s: float | None = None,
    chain: bool = False,
    unwind_s: float | None = None,
    ramp_s: float | None = None,
    idle: tuple[float, float, float] = (0.0, 0.0, 0.0),
    action_scale: float | None = None,
    entry_pose: str = "standing",
    slot: str | None = None,
    encoding: str = "constant",
    period_s: float | None = None,
    end_phase: float | None = None,
    posture_slot: str = "twist.vx",
    sit_value: float = 1.0,
    stand_value: float = 0.0,
    obs_len: int = OBS_DIM,
    action_len: int = ACTION_DIM,
    mouth: str | None = None,
    model_api: int = MODEL_API_FEEDFORWARD,
    training: dict[str, Any] | None = None,
    eval_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a schema-2 single-policy `manifest.json` accepted by `robotd` 0.24+ / `robotctl`."""
    if not name or "/" in name or name != name.strip():
        raise ManifestError(f"name must be a bare word without slashes, got {name!r}")
    if kind not in VALID_KINDS:
        raise ManifestError(f"kind must be one of {VALID_KINDS}, got {kind!r}")
    if entry_pose not in VALID_ENTRY_POSES:
        raise ManifestError(f"entry_pose must be one of {VALID_ENTRY_POSES}, got {entry_pose!r}")
    if slot is not None and slot not in VALID_SLOTS:
        raise ManifestError(f"slot must be one of {VALID_SLOTS}, got {slot!r}")
    if encoding not in VALID_ENCODINGS:
        raise ManifestError(f"encoding must be one of {VALID_ENCODINGS}, got {encoding!r}")
    if mouth is not None and mouth not in VALID_MOUTH_MODES:
        raise ManifestError(f"mouth must be one of {VALID_MOUTH_MODES}, got {mouth!r}")

    if kind == "episodic":
        if duration_s is None or duration_s <= 0.0:
            raise ManifestError("episodic policy requires duration_s > 0")
        if unwind_s is not None:
            raise ManifestError("episodic policy must not set unwind_s (it finishes on its own)")
    elif kind == "perpetual":
        if duration_s is not None:
            raise ManifestError("perpetual policy must leave duration_s unset")
        if unwind_s is not None and unwind_s <= 0.0:
            raise ManifestError("unwind_s must be > 0 when provided")
        if chain:
            raise ManifestError("chain=True is only valid for episodic policies")
    else:  # scripted (interruptible episodic, e.g. sitstand)
        if chain:
            raise ManifestError("chain=True is only valid for episodic policies")
        if ramp_s is not None and ramp_s <= 0.0:
            raise ManifestError("ramp_s must be > 0 when provided")
        if unwind_s is not None and unwind_s <= 0.0:
            raise ManifestError("unwind_s must be > 0 when provided")

    cmd_block: dict[str, Any] = {
        "encoding": encoding,
        "idle": [float(idle[0]), float(idle[1]), float(idle[2])],
        "twist": "velocity [vx, vy, vyaw] (zeros if unused)",
        "head": "4D neck/head deltas in rad (zeros if unused)",
        "body": "6D body pose deltas (zeros if unused)",
    }
    if encoding == "phase":
        if period_s is None or period_s <= 0.0:
            raise ManifestError("phase encoding requires period_s > 0")
        if end_phase is None or not (0.0 < end_phase <= 1.0):
            raise ManifestError("phase encoding requires 0 < end_phase <= 1.0")
        cmd_block["slots"] = "twist.vx,twist.vy"
        cmd_block["period_s"] = round(float(period_s), 3)
        cmd_block["end_phase"] = round(float(end_phase), 3)
        cmd_block["twist"] = "phase clock [cos(2*pi*phi), sin(2*pi*phi), 0] driven by robotd"
    elif encoding == "posture_flag":
        cmd_block["slot"] = posture_slot
        cmd_block["sit"] = float(sit_value)
        cmd_block["stand"] = float(stand_value)
        cmd_block["twist"] = f"posture flag on {posture_slot} ({sit_value}=sit, {stand_value}=stand)"

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_api": int(model_api),
        "obs_len": int(obs_len),
        "action_len": int(action_len),
        "robot": {
            "model": ROBOT_MODEL,
            "hw_rev": ROBOT_HW_REV,
            "servos": ROBOT_SERVOS,
            "control_hz": CTRL_HZ,
        },
        "name": name,
        "kind": kind,
        "entry_pose": entry_pose,
        "description": description.strip(),
        "command": cmd_block,
    }

    if duration_s is not None:
        manifest["duration_s"] = round(float(duration_s), 3)
        manifest["chain"] = bool(chain)
    if ramp_s is not None:
        manifest["ramp_s"] = round(float(ramp_s), 3)
    if unwind_s is not None:
        manifest["unwind_s"] = round(float(unwind_s), 3)
    if action_scale is not None:
        manifest["action_scale"] = round(float(action_scale), 4)
    if mouth is not None:
        manifest["mouth"] = mouth
    if slot is not None:
        manifest["slot"] = slot
    if training is not None:
        manifest["training"] = {
            "exported": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            **training,
        }
    if eval_summary is not None:
        manifest["eval"] = eval_summary

    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest: dict[str, Any]) -> None:
    """Validate an existing schema-2 manifest dict against upstream robotd 0.24+ refusal rules."""
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ManifestError(f"Expected schema_version={SCHEMA_VERSION}")

    obs_len = manifest.get("obs_len")
    action_len = manifest.get("action_len")
    valid_pair = (obs_len, action_len) in ((OBS_DIM, ACTION_DIM), (MOUTH_OBS_DIM, MOUTH_ACTION_DIM))
    if not valid_pair:
        raise ManifestError(
            f"Daemon refuses (obs_len, action_len)=({obs_len}, {action_len}); "
            f"must be ({OBS_DIM}, {ACTION_DIM}) or ({MOUTH_OBS_DIM}, {MOUTH_ACTION_DIM})"
        )

    robot = manifest.get("robot", {})
    if robot.get("model") != ROBOT_MODEL:
        raise ManifestError(f"Daemon refuses robot.model != {ROBOT_MODEL!r}")

    model_api = manifest.get("model_api")
    if model_api not in VALID_MODEL_APIS:
        raise ManifestError(f"Unsupported model_api: {model_api}")
    if (obs_len, action_len) == (MOUTH_OBS_DIM, MOUTH_ACTION_DIM) and model_api != MODEL_API_MOUTH:
        raise ManifestError("65/15 mouth-family policies must declare model_api=3")

    mouth = manifest.get("mouth")
    if mouth is not None:
        if mouth not in VALID_MOUTH_MODES:
            raise ManifestError(f"Invalid mouth mode: {mouth!r}")
        if mouth == "policy" and action_len != MOUTH_ACTION_DIM:
            raise ManifestError("mouth='policy' is refused on 14-action networks")

    if manifest.get("kind") not in VALID_KINDS:
        raise ManifestError(f"Invalid kind: {manifest.get('kind')}")
    if manifest.get("entry_pose", "standing") not in VALID_ENTRY_POSES:
        raise ManifestError(f"Invalid entry_pose: {manifest.get('entry_pose')}")

    cmd = manifest.get("command", {})
    enc = cmd.get("encoding", "constant")
    if enc not in VALID_ENCODINGS:
        raise ManifestError(f"Invalid command.encoding: {enc!r}; expected one of {VALID_ENCODINGS}")
    if enc == "phase":
        if float(cmd.get("period_s", 0.0)) <= 0.0:
            raise ManifestError("phase encoding requires command.period_s > 0")
        end_phase = float(cmd.get("end_phase", 0.0))
        if not (0.0 < end_phase <= 1.0):
            raise ManifestError("phase encoding requires 0 < command.end_phase <= 1.0")
    elif enc == "posture_flag":
        if "sit" not in cmd or "stand" not in cmd:
            raise ManifestError("posture_flag encoding requires command.sit and command.stand")

    for timing_key in ("duration_s", "ramp_s", "unwind_s"):
        if timing_key in manifest and float(manifest[timing_key]) <= 0.0:
            raise ManifestError(f"{timing_key} must be > 0, got {manifest[timing_key]}")
