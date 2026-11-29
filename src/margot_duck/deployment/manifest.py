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
VALID_KINDS = ("episodic", "perpetual")
VALID_ENTRY_POSES = ("standing", "seated")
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
    idle: tuple[float, float, float] = (0.0, 0.0, 0.0),
    action_scale: float | None = None,
    entry_pose: str = "standing",
    slot: str | None = None,
    model_api: int = MODEL_API_FEEDFORWARD,
    training: dict[str, Any] | None = None,
    eval_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a schema-2 single-policy `manifest.json` accepted by `robotd` / `robotctl`."""
    if not name or "/" in name or name != name.strip():
        raise ManifestError(f"name must be a bare word without slashes, got {name!r}")
    if kind not in VALID_KINDS:
        raise ManifestError(f"kind must be one of {VALID_KINDS}, got {kind!r}")
    if entry_pose not in VALID_ENTRY_POSES:
        raise ManifestError(f"entry_pose must be one of {VALID_ENTRY_POSES}, got {entry_pose!r}")
    if slot is not None and slot not in VALID_SLOTS:
        raise ManifestError(f"slot must be one of {VALID_SLOTS}, got {slot!r}")

    if kind == "episodic":
        if duration_s is None or duration_s <= 0.0:
            raise ManifestError("episodic policy requires duration_s > 0")
        if unwind_s is not None:
            raise ManifestError("episodic policy must not set unwind_s (it finishes on its own)")
    else:
        if duration_s is not None:
            raise ManifestError("perpetual policy must leave duration_s unset")
        if unwind_s is not None and unwind_s <= 0.0:
            raise ManifestError("unwind_s must be > 0 when provided")
        if chain:
            raise ManifestError("chain=True is only valid for episodic policies")

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_api": int(model_api),
        "obs_len": OBS_DIM,
        "action_len": ACTION_DIM,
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
        "command": {
            "encoding": "constant",
            "idle": [float(idle[0]), float(idle[1]), float(idle[2])],
            "twist": "velocity [vx, vy, vyaw] (zeros if unused)",
            "head": "4D neck/head deltas in rad (zeros if unused)",
            "body": "6D body pose deltas (zeros if unused)",
        },
    }

    if duration_s is not None:
        manifest["duration_s"] = round(float(duration_s), 3)
        manifest["chain"] = bool(chain)
    if unwind_s is not None:
        manifest["unwind_s"] = round(float(unwind_s), 3)
    if action_scale is not None:
        manifest["action_scale"] = round(float(action_scale), 4)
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
    """Validate an existing schema-2 manifest dict against daemon refusal rules."""
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ManifestError(f"Expected schema_version={SCHEMA_VERSION}")
    if manifest.get("obs_len") != OBS_DIM:
        raise ManifestError(f"Daemon refuses obs_len != {OBS_DIM}, got {manifest.get('obs_len')}")
    if manifest.get("action_len") != ACTION_DIM:
        raise ManifestError(
            f"Daemon refuses action_len != {ACTION_DIM}, got {manifest.get('action_len')}"
        )
    robot = manifest.get("robot", {})
    if robot.get("model") != ROBOT_MODEL:
        raise ManifestError(f"Daemon refuses robot.model != {ROBOT_MODEL!r}")
    if manifest.get("model_api") not in (MODEL_API_FEEDFORWARD, MODEL_API_LSTM):
        raise ManifestError(f"Unsupported model_api: {manifest.get('model_api')}")
    if manifest.get("kind") not in VALID_KINDS:
        raise ManifestError(f"Invalid kind: {manifest.get('kind')}")
    if manifest.get("entry_pose", "standing") not in VALID_ENTRY_POSES:
        raise ManifestError(f"Invalid entry_pose: {manifest.get('entry_pose')}")
    enc = manifest.get("command", {}).get("encoding", "constant")
    if enc != "constant":
        raise ManifestError(
            f"Community single-policy repos must use command.encoding='constant', got {enc!r}"
        )
