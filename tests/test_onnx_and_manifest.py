"""Tests for baked-normalizer ONNX export, Schema-2 manifest validation, and bundle publishing."""

from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from margot_duck.contract import ACTION_DIM, OBS_DIM
from margot_duck.deployment.export_onnx import export_sb3_to_onnx
from margot_duck.deployment.manifest import (
    ManifestError,
    build_manifest,
    validate_manifest,
    validate_onnx_policy,
)
from margot_duck.deployment.publisher import package_and_publish


class _TinyDummyEnv(gym.Env[np.ndarray, np.ndarray]):
    def __init__(self) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Box(-10.0, 10.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(ACTION_DIM,), dtype=np.float32)
        self._rng = np.random.default_rng(0)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self._rng.normal(2.5, 1.7, size=(OBS_DIM,)).astype(np.float32), {}

    def step(self, action):
        obs = self._rng.normal(2.5, 1.7, size=(OBS_DIM,)).astype(np.float32)
        return obs, 0.0, False, False, {}


def test_baked_normalizer_onnx_export_and_bundle(tmp_path: Path) -> None:
    vec = VecNormalize(DummyVecEnv([_TinyDummyEnv]), norm_obs=True, norm_reward=False)
    # Run a few steps so obs_rms mean & variance are distinctly non-trivial
    obs = vec.reset()
    for _ in range(20):
        obs, _, _, _ = vec.step(np.zeros((1, ACTION_DIM), dtype=np.float32))

    ppo = PPO("MlpPolicy", vec, n_steps=16, batch_size=8, n_epochs=1, verbose=0, device="cpu")
    ppo.learn(total_timesteps=16)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ppo.save(str(run_dir / "model.zip"))
    vec.save(str(run_dir / "vecnormalize.pkl"))
    vec.close()

    rep = export_sb3_to_onnx(run_dir, task_id="MargotDuck-UnitTest")
    assert rep.onnx_path.exists()
    assert rep.normalizer_baked is True
    assert rep.max_abs_parity_err < 1e-4

    check = validate_onnx_policy(rep.onnx_path, benchmark_iters=10)
    assert check.passed
    assert check.input_shape[1] == OBS_DIM
    assert check.output_shape[1] == ACTION_DIM

    # Package as Schema-2 bundle without running MuJoCo eval
    bundle = package_and_publish(
        rep.onnx_path,
        tmp_path / "bundle",
        name="polite-bow",
        kind="episodic",
        duration_s=4.0,
        description="Unit-test polite bow policy.",
        run_eval=False,
        push=False,
    )
    manifest = json.loads(bundle.manifest_path.read_text())
    validate_manifest(manifest)
    assert manifest["schema_version"] == 2
    assert manifest["obs_len"] == 61
    assert manifest["action_len"] == 14
    assert manifest["duration_s"] == 4.0
    assert (bundle.bundle_dir / "policy.onnx").exists()
    assert "robotctl policy add polite-bow" in bundle.readme_path.read_text()


def test_schema2_manifest_refusal_rules() -> None:
    # Episodic requires duration_s > 0
    with pytest.raises(ManifestError):
        build_manifest(name="bow", kind="episodic", description="missing duration")

    # Perpetual forbids duration_s and chain=True
    with pytest.raises(ManifestError):
        build_manifest(name="walk", kind="perpetual", duration_s=4.0, description="bad")
    with pytest.raises(ManifestError):
        build_manifest(name="walk", kind="perpetual", chain=True, description="bad")

    # Bare name required (no slashes)
    with pytest.raises(ManifestError):
        build_manifest(name="user/bow", kind="episodic", duration_s=2.0, description="bad")

    # Valid perpetual held pose with unwind_s
    m = build_manifest(
        name="flamingo",
        kind="perpetual",
        unwind_s=1.5,
        entry_pose="standing",
        description="Stands on one leg.",
    )
    assert m["unwind_s"] == 1.5
