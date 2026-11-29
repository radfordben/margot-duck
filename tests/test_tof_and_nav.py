"""Tests for VL53L5CX 8x8 ToF sensor and hierarchical obstacle-avoidance environment."""

from __future__ import annotations

import numpy as np
import pytest

from margot_duck.contract import OFFICIAL_POLICIES_DIR, get_robot_assets_dir
from margot_duck.envs.obstacle_nav_env import MicroDuckObstacleNavEnv, ObstacleNavConfig
from margot_duck.physics.bam import load_microduck_model
from margot_duck.physics.tof import ToFConfig, VL53L5CXSensor

HAS_UPSTREAM = (get_robot_assets_dir() / "robot_walk.xml").exists()
HAS_VELSTAND = (OFFICIAL_POLICIES_DIR / "velstand.onnx").exists() or (
    OFFICIAL_POLICIES_DIR / "alpha_walking.onnx"
).exists()


@pytest.mark.upstream
@pytest.mark.skipif(not HAS_UPSTREAM, reason="Run ./scripts/setup.sh first")
def test_vl53l5cx_tof_shape_and_rate() -> None:
    model, data, _ = load_microduck_model("walk", use_bam=False)
    tof = VL53L5CXSensor(model, cfg=ToFConfig(noise_std_m=0.0, edge_dropout_prob=0.0))
    grid0 = tof.read(data, sim_time=0.0, force=True)
    assert grid0.shape == (8, 8)
    assert np.all(np.isfinite(grid0))
    assert np.all((grid0 >= 0.0) & (grid0 <= 4.0 + 1e-5))

    # Within 1/15 s period, cached reading is returned
    grid1 = tof.read(data, sim_time=0.02)
    np.testing.assert_array_equal(grid0, grid1)


@pytest.mark.upstream
@pytest.mark.skipif(not (HAS_UPSTREAM and HAS_VELSTAND), reason="Run ./scripts/setup.sh first")
def test_hierarchical_obstacle_nav_env_steps() -> None:
    env = MicroDuckObstacleNavEnv(ObstacleNavConfig(num_obstacles=4, episode_seconds=4.0))
    obs, info = env.reset(seed=42)
    assert obs.shape == (73,)
    assert np.all(np.isfinite(obs))

    for _ in range(5):
        obs, rew, term, trunc, info = env.step(np.array([0.5, 0.0, 0.0], dtype=np.float32))
        assert obs.shape == (73,)
        assert np.all(np.isfinite(obs))
        assert np.isfinite(rew)
        if term or trunc:
            break
    env.close()
