"""Baked-normalizer ONNX exporter matching the Pollen Robotics MicroDuck contract.

CRITICAL INVARIANT (from pollen-robotics/microduck_rl):
  Always bake the observation normalizer INSIDE the ONNX graph (`actor(normalizer(obs))`).
  Never deploy a raw checkpoint without its normalizer, or `robotd` will feed raw
  unnormalized observations into a network trained on zero-mean unit-variance inputs.

After export, this module immediately verifies numerical parity between PyTorch and
`onnxruntime` across random 61D observation batches and asserts `max_abs_diff < 1e-4`.
"""

from __future__ import annotations

import copy
import pickle
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from stable_baselines3 import PPO

from margot_duck.contract import ACTION_DIM, OBS_DIM, REPO_ROOT


@dataclass(frozen=True)
class ExportReport:
    onnx_path: Path
    size_bytes: int
    max_abs_parity_err: float
    normalizer_baked: bool
    metadata: dict[str, str]


class ExportableMicroDuckActor(nn.Module):
    """Wraps SB3 PPO actor + optional VecNormalize obs statistics into one pure graph."""

    def __init__(
        self,
        mlp_extractor_policy: nn.Module,
        action_net: nn.Module,
        obs_mean: np.ndarray | None = None,
        obs_var: np.ndarray | None = None,
        eps: float = 1e-8,
        clip_obs: float = 10.0,
    ) -> None:
        super().__init__()
        self.policy_net = copy.deepcopy(mlp_extractor_policy).cpu().eval()
        self.action_net = copy.deepcopy(action_net).cpu().eval()
        self.has_norm = obs_mean is not None and obs_var is not None
        self.clip_obs = float(clip_obs)

        if self.has_norm:
            mean_t = torch.tensor(obs_mean, dtype=torch.float32)
            inv_std_t = torch.tensor(1.0 / np.sqrt(obs_var + eps), dtype=torch.float32)
        else:
            mean_t = torch.zeros(OBS_DIM, dtype=torch.float32)
            inv_std_t = torch.ones(OBS_DIM, dtype=torch.float32)

        self.register_buffer("obs_mean", mean_t)
        self.register_buffer("obs_inv_std", inv_std_t)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if self.has_norm:
            x = torch.clamp((obs - self.obs_mean) * self.obs_inv_std, -self.clip_obs, self.clip_obs)
        else:
            x = obs
        latent = self.policy_net(x)
        return self.action_net(latent)


def _git_short_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short=9", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _load_vecnorm_stats(vecnorm_path: Path) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    if not vecnorm_path.exists():
        return None
    with vecnorm_path.open("rb") as fh:
        vn = pickle.load(fh)
    if not getattr(vn, "norm_obs", False) or getattr(vn, "obs_rms", None) is None:
        return None
    return (
        np.asarray(vn.obs_rms.mean, dtype=np.float32),
        np.asarray(vn.obs_rms.var, dtype=np.float32),
        float(getattr(vn, "epsilon", 1e-8)),
        float(getattr(vn, "clip_obs", 10.0)),
    )


def export_sb3_to_onnx(
    run_dir: Path,
    output_path: Path | None = None,
    *,
    model_file: str = "model.zip",
    vecnorm_file: str = "vecnormalize.pkl",
    task_id: str = "MargotDuck-Custom",
    opset_version: int = 17,
) -> ExportReport:
    """Export an SB3 PPO run directory to a deployable `policy.onnx` with normalizer baked in."""
    run_dir = Path(run_dir)
    model_path = run_dir / model_file
    if not model_path.exists():
        raise FileNotFoundError(f"SB3 model checkpoint not found: {model_path}")

    out_path = Path(output_path) if output_path is not None else run_dir / "policy.onnx"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ppo = PPO.load(str(model_path), device="cpu")
    stats = _load_vecnorm_stats(run_dir / vecnorm_file)
    if stats is not None:
        obs_mean, obs_var, eps, clip_obs = stats
        actor = ExportableMicroDuckActor(
            ppo.policy.mlp_extractor.policy_net,
            ppo.policy.action_net,
            obs_mean=obs_mean,
            obs_var=obs_var,
            eps=eps,
            clip_obs=clip_obs,
        )
        norm_baked = True
    else:
        actor = ExportableMicroDuckActor(
            ppo.policy.mlp_extractor.policy_net,
            ppo.policy.action_net,
        )
        norm_baked = False

    actor.eval()
    dummy = torch.zeros(1, OBS_DIM, dtype=torch.float32)

    # Export with standard dynamo=False legacy exporter for universal onnxruntime & robotd compat
    torch.onnx.export(
        actor,
        (dummy,),
        str(out_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
        dynamo=False,
    )

    # Embed provenance metadata in the ONNX graph
    metadata = {
        "task_id": task_id,
        "obs_len": str(OBS_DIM),
        "action_len": str(ACTION_DIM),
        "model_api": "1",
        "normalizer_baked": str(norm_baked).lower(),
        "export_commit": _git_short_commit(),
        "exported_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)
    for k, v in metadata.items():
        prop = onnx_model.metadata_props.add()
        prop.key = k
        prop.value = v
    onnx.save(onnx_model, str(out_path))

    # Strict PyTorch vs ONNXRuntime numerical parity check
    rng = np.random.default_rng(12345)
    test_obs = rng.normal(0.0, 1.5, size=(16, OBS_DIM)).astype(np.float32)
    with torch.no_grad():
        torch_out = actor(torch.from_numpy(test_obs)).numpy()

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = np.asarray(sess.run(None, {"obs": test_obs})[0], dtype=np.float32)

    if ort_out.shape != (16, ACTION_DIM):
        raise RuntimeError(f"Exported ONNX output shape {ort_out.shape} != (16, {ACTION_DIM})")
    if not np.all(np.isfinite(ort_out)):
        raise RuntimeError("Exported ONNX produced non-finite actions on test batch")

    max_err = float(np.max(np.abs(torch_out - ort_out)))
    if max_err > 1e-4:
        raise RuntimeError(
            f"ONNX export parity check failed: max_abs_diff={max_err:.2e} > 1e-4"
        )

    return ExportReport(
        onnx_path=out_path,
        size_bytes=out_path.stat().st_size,
        max_abs_parity_err=max_err,
        normalizer_baked=norm_baked,
        metadata=metadata,
    )
