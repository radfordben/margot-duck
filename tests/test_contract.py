"""Contract tests locking the 61D obs / 14D action layout and bilateral symmetry."""

from __future__ import annotations

import numpy as np

from margot_duck.contract import (
    ACTION_DIM,
    CTRL_DT,
    CTRL_HZ,
    DECIMATION,
    DEFAULT_POSE,
    HEAD_JOINT_IDS,
    JOINT_NAMES,
    LEG_JOINT_IDS,
    OBS_DIM,
    PHYSICS_DT,
    build_observation,
    euler_rpy_to_quat,
    mirror_action,
    mirror_obs,
    quat_rotate,
    quat_rotate_inverse,
    quat_to_euler_rpy,
)


def test_dimensions_and_timing() -> None:
    assert OBS_DIM == 61
    assert ACTION_DIM == 14
    assert len(JOINT_NAMES) == 14
    assert DEFAULT_POSE.shape == (14,)
    assert len(LEG_JOINT_IDS) == 10
    assert len(HEAD_JOINT_IDS) == 4
    assert abs(PHYSICS_DT * DECIMATION - CTRL_DT) < 1e-9
    assert int(round(1.0 / CTRL_DT)) == CTRL_HZ == 50


def test_default_pose_is_left_right_symmetric() -> None:
    # Mirroring zero relative deviation must stay zero, and DEFAULT_POSE itself
    # satisfies left-right reflection with opposite leg signs.
    mirrored = mirror_action(DEFAULT_POSE)
    np.testing.assert_allclose(mirrored, DEFAULT_POSE, atol=1e-5)


def test_symmetry_is_exact_involution() -> None:
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(8, OBS_DIM)).astype(np.float32)
    act = rng.normal(size=(8, ACTION_DIM)).astype(np.float32)

    np.testing.assert_allclose(mirror_obs(mirror_obs(obs)), obs, atol=1e-6)
    np.testing.assert_allclose(mirror_action(mirror_action(act)), act, atol=1e-6)


def test_symmetry_command_signs() -> None:
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[48:51] = [0.3, 0.2, 0.7]  # twist: vx, vy, vyaw
    obs[51:55] = [0.1, 0.2, 0.3, 0.4]  # head: neck_p, head_p, head_y, head_r
    mir = mirror_obs(obs)
    np.testing.assert_allclose(mir[48:51], [0.3, -0.2, -0.7])
    np.testing.assert_allclose(mir[51:55], [0.1, 0.2, -0.3, -0.4])


def test_quat_rotation_roundtrip() -> None:
    q = euler_rpy_to_quat(0.25, -0.35, 0.8)
    r, p, y = quat_to_euler_rpy(q)
    np.testing.assert_allclose([r, p, y], [0.25, -0.35, 0.8], atol=1e-6)

    v = np.array([1.2, -0.5, 0.7], dtype=np.float32)
    v_back = quat_rotate(q, quat_rotate_inverse(q, v))
    np.testing.assert_allclose(v_back, v, atol=1e-5)


def test_build_observation_layout() -> None:
    obs = build_observation(
        base_ang_vel=np.array([1, 2, 3], dtype=np.float32),
        projected_gravity=np.array([0, 0, -1], dtype=np.float32),
        joint_pos=DEFAULT_POSE + 0.1,
        joint_vel=np.full(14, 0.5, dtype=np.float32),
        last_action=np.full(14, -0.2, dtype=np.float32),
        twist_cmd=np.array([0.2, 0.0, -0.3], dtype=np.float32),
    )
    assert obs.shape == (61,)
    np.testing.assert_allclose(obs[0:3], [1, 2, 3])
    np.testing.assert_allclose(obs[3:6], [0, 0, -1])
    np.testing.assert_allclose(obs[6:20], 0.1, atol=1e-5)
    np.testing.assert_allclose(obs[20:34], 0.5)
    np.testing.assert_allclose(obs[34:48], -0.2)
    np.testing.assert_allclose(obs[48:51], [0.2, 0.0, -0.3])
    np.testing.assert_allclose(obs[51:61], 0.0)
