"""Local CPU/Mac/Linux PPO training runner with live telemetry and ONNX auto-export."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from margot_duck.contract import REPO_ROOT
from margot_duck.deployment.export_onnx import export_sb3_to_onnx
from margot_duck.envs.vec_env import make_skill_vec_env
from margot_duck.machine import configure_torch_threads, detect_machine
from margot_duck.skills.base import get_skill
from margot_duck.training.symmetry import SymmetricPPO


@dataclass
class TrainConfig:
    skill: str = "stand"
    run_name: str = ""
    total_steps: int = 200_000
    num_envs: int | None = None
    seed: int = 42
    backlash: bool = False
    use_bam: bool = True
    dr_preset: str | None = None
    device: str = "auto"
    use_symmetry: bool | None = None
    mirror_loss_coeff: float = 0.25
    learning_rate: float = 3e-4
    n_steps: int = 512
    batch_size: int = 256
    n_epochs: int = 5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.001
    log_std_init: float = -1.6  # exp(-1.6) ~ 0.20 rad (~11.5 deg); SB3 default 0.0 (57 deg) causes suicide under action_rate penalty
    net_arch: tuple[int, ...] = (256, 256, 128)
    checkpoint_every_steps: int = 100_000
    resume_from: Path | None = None
    runs_dir: Path = field(default_factory=lambda: REPO_ROOT / "runs")
    reward_weight_overrides: dict[str, float] = field(default_factory=dict)
    description: str = ""


@dataclass
class TrainResult:
    run_dir: Path
    skill: str
    total_steps: int
    wall_seconds: float
    steps_per_sec: float
    final_model_path: Path
    vecnorm_path: Path
    onnx_path: Path
    mean_ep_reward: float | None
    mean_ep_length: float | None


class _TelemetryCallback(BaseCallback):
    """Records per-term reward diagnostics, physics telemetry, and periodic checkpoints."""

    def __init__(
        self,
        run_dir: Path,
        skill_name: str,
        checkpoint_every: int,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.run_dir = run_dir
        self.skill_name = skill_name
        self.checkpoint_every = max(0, checkpoint_every)
        self.metrics_path = run_dir / "metrics.jsonl"
        self._last_ckpt = 0
        self._t0 = time.perf_counter()
        self._term_acc: dict[str, list[float]] = defaultdict(list)
        self._trunk_z: list[float] = []
        self._tilt_deg: list[float] = []
        self._peak_tau: list[float] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "trunk_z" in info:
                self._trunk_z.append(float(info["trunk_z"]))
                self._tilt_deg.append(float(info["tilt_deg"]))
                self._peak_tau.append(float(info["peak_torque_nm"]))
            for k, v in info.get("reward_terms", {}).items():
                self._term_acc[k].append(float(v))

        if (
            self.checkpoint_every > 0
            and (self.num_timesteps - self._last_ckpt) >= self.checkpoint_every
        ):
            self._last_ckpt = self.num_timesteps
            ckpt_dir = self.run_dir / "checkpoints"
            ckpt_dir.mkdir(exist_ok=True)
            tag = f"step_{self.num_timesteps}"
            self.model.save(str(ckpt_dir / f"{tag}.zip"))
            if isinstance(self.training_env, VecNormalize):
                self.training_env.save(str(ckpt_dir / f"{tag}_vecnorm.pkl"))
        return True

    def _on_rollout_end(self) -> None:
        elapsed = max(1e-6, time.perf_counter() - self._t0)
        sps = self.num_timesteps / elapsed
        ep_buf = list(self.model.ep_info_buffer) if self.model.ep_info_buffer else []
        mean_rew = float(np.mean([e["r"] for e in ep_buf])) if ep_buf else None
        mean_len = float(np.mean([e["l"] for e in ep_buf])) if ep_buf else None

        diag_terms = {k: round(float(np.mean(v)), 5) for k, v in self._term_acc.items() if v}
        for k, v in diag_terms.items():
            self.logger.record(f"diag/{k}", v)

        policy_std_deg = None
        if hasattr(self.model.policy, "log_std"):
            std_rad = float(torch.exp(self.model.policy.log_std).detach().mean().item())
            policy_std_deg = round(std_rad * (180.0 / np.pi), 2)
            self.logger.record("diag/policy_std_deg", policy_std_deg)

        row: dict[str, Any] = {
            "step": int(self.num_timesteps),
            "wall_s": round(elapsed, 2),
            "sps": round(sps, 1),
            "ep_rew_mean": round(mean_rew, 4) if mean_rew is not None else None,
            "ep_len_mean": round(mean_len, 2) if mean_len is not None else None,
            "policy_std_deg": policy_std_deg,
            "trunk_z_mean": round(float(np.mean(self._trunk_z)), 4) if self._trunk_z else None,
            "tilt_deg_mean": round(float(np.mean(self._tilt_deg)), 2) if self._tilt_deg else None,
            "peak_torque_nm": round(float(np.max(self._peak_tau)), 4) if self._peak_tau else None,
            "terms": diag_terms,
        }
        with self.metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

        self._term_acc.clear()
        self._trunk_z.clear()
        self._tilt_deg.clear()
        self._peak_tau.clear()


def train_skill(cfg: TrainConfig) -> TrainResult:
    """Train a registered MicroDuck skill locally and export baked-normalizer ONNX."""
    skill_spec = get_skill(cfg.skill)
    facts = detect_machine()
    configure_torch_threads()

    num_envs = cfg.num_envs or min(8, facts.recommended_envs)
    device = facts.recommended_device if cfg.device == "auto" else cfg.device
    use_sym = skill_spec.use_symmetry if cfg.use_symmetry is None else cfg.use_symmetry

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_name = cfg.run_name or f"{cfg.skill}-{stamp}"
    run_dir = Path(cfg.runs_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save run metadata
    meta = {
        "run_name": run_name,
        "skill": cfg.skill,
        "title": skill_spec.title,
        "description": cfg.description or skill_spec.description,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            k: str(v) if isinstance(v, Path) else v
            for k, v in asdict(cfg).items()
        },
        "machine": asdict(facts),
        "use_symmetry": use_sym,
        "status": "running",
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))

    # Build vectorized normalized environment
    vec_env = make_skill_vec_env(
        skill_spec,
        num_envs=num_envs,
        seed=cfg.seed,
        backlash=cfg.backlash,
        use_bam=cfg.use_bam,
        dr_preset=cfg.dr_preset,
        reward_weight_overrides=cfg.reward_weight_overrides or None,
    )

    # Adjust n_steps so short smoke runs still complete rollouts cleanly
    n_steps = min(cfg.n_steps, max(32, cfg.total_steps // max(1, num_envs)))
    batch_size = min(cfg.batch_size, max(16, n_steps * num_envs))

    algo_cls = SymmetricPPO if use_sym else PPO
    extra_kwargs = {"mirror_loss_coeff": cfg.mirror_loss_coeff} if use_sym else {}

    if cfg.resume_from is not None:
        resume_dir = Path(cfg.resume_from)
        vn_file = resume_dir / "vecnormalize.pkl"
        if vn_file.exists():
            vec_env = VecNormalize.load(str(vn_file), vec_env.venv)
            vec_env.training = True
        model = algo_cls.load(
            str(resume_dir / "model.zip"),
            env=vec_env,
            device=device,
            tensorboard_log=str(run_dir / "tb"),
        )
    else:
        policy_kwargs = {
            "activation_fn": torch.nn.ELU,
            "net_arch": {"pi": list(cfg.net_arch), "vf": list(cfg.net_arch)},
            "log_std_init": cfg.log_std_init,
        }
        model = algo_cls(
            "MlpPolicy",
            vec_env,
            learning_rate=cfg.learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=cfg.n_epochs,
            gamma=cfg.gamma,
            gae_lambda=cfg.gae_lambda,
            clip_range=0.2,
            ent_coef=cfg.ent_coef,
            max_grad_norm=1.0,
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(run_dir / "tb"),
            device=device,
            seed=cfg.seed,
            verbose=0,
            **extra_kwargs,
        )

    cb = _TelemetryCallback(
        run_dir=run_dir,
        skill_name=cfg.skill,
        checkpoint_every=cfg.checkpoint_every_steps,
    )

    t0 = time.perf_counter()
    try:
        model.learn(
            total_timesteps=cfg.total_steps,
            callback=cb,
            reset_num_timesteps=cfg.resume_from is None,
            progress_bar=False,
        )
    finally:
        wall_s = max(1e-6, time.perf_counter() - t0)
        final_model_path = run_dir / "model.zip"
        vecnorm_path = run_dir / "vecnormalize.pkl"
        model.save(str(final_model_path))
        vec_env.save(str(vecnorm_path))
        vec_env.close()

    # Auto-export baked-normalizer ONNX and verify numerical parity
    onnx_path = run_dir / "policy.onnx"
    export_sb3_to_onnx(
        run_dir=run_dir,
        output_path=onnx_path,
        task_id=f"MargotDuck-{cfg.skill}",
    )

    ep_buf = list(model.ep_info_buffer) if model.ep_info_buffer else []
    mean_rew = float(np.mean([e["r"] for e in ep_buf])) if ep_buf else None
    mean_len = float(np.mean([e["l"] for e in ep_buf])) if ep_buf else None

    meta["status"] = "completed"
    meta["wall_seconds"] = round(wall_s, 2)
    meta["steps_per_sec"] = round(cfg.total_steps / wall_s, 1)
    meta["mean_ep_reward"] = round(mean_rew, 4) if mean_rew is not None else None
    meta["mean_ep_length"] = round(mean_len, 2) if mean_len is not None else None
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))

    return TrainResult(
        run_dir=run_dir,
        skill=cfg.skill,
        total_steps=cfg.total_steps,
        wall_seconds=wall_s,
        steps_per_sec=cfg.total_steps / wall_s,
        final_model_path=final_model_path,
        vecnorm_path=vecnorm_path,
        onnx_path=onnx_path,
        mean_ep_reward=mean_rew,
        mean_ep_length=mean_len,
    )
