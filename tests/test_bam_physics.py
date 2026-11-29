"""Physics tests for BAM M6 XL330 actuator, backlash encoder feedback, and non-accumulating DR."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from margot_duck.contract import DEFAULT_POSE, NUM_JOINTS, get_robot_assets_dir
from margot_duck.physics.bam import (
    XL330_MAX_CURRENT,
    XL330_MAX_TORQUE,
    BamActuatorConfig,
    DelayBuffer,
    load_microduck_model,
)
from margot_duck.physics.domain_rand import DomainRandomizer, DRConfig

HAS_UPSTREAM = (get_robot_assets_dir() / "robot_walk.xml").exists()
HAS_BACKLASH = (get_robot_assets_dir() / "robot_walk_backlash.xml").exists()


def test_delay_buffer_exact_lag() -> None:
    buf = DelayBuffer(dim=2, min_lag=3, max_lag=3)
    buf.reset(np.array([0.0, 0.0]))
    outs = []
    for k in range(1, 7):
        out = buf.push_and_read(np.array([float(k), -float(k)]))
        outs.append(out[0])
    # With fixed lag 3, step 4 should return step 1's target
    assert outs[3] == 1.0
    assert outs[4] == 2.0
    assert outs[5] == 3.0


@pytest.mark.upstream
@pytest.mark.skipif(not HAS_UPSTREAM, reason="Run ./scripts/setup.sh to fetch upstream MJCFs")
def test_bam_m6_torque_and_voltage_sag() -> None:
    cfg = BamActuatorConfig(
        vin=7.4,
        vin_drop_gain=0.2,
        vin_min=6.0,
        max_current=XL330_MAX_CURRENT,
        delay_min_lag=0,
        delay_max_lag=0,
    )
    model, data, bam = load_microduck_model("walk", bam_cfg=cfg, use_bam=True)
    assert bam is not None
    bam.reset(initial_target=DEFAULT_POSE)
    data.qpos[bam.qpos_ids] = DEFAULT_POSE
    mujoco.mj_forward(model, data)

    # Large step command should saturate cleanly within XL330 torque ceiling and sag voltage
    target = DEFAULT_POSE + 1.0
    tau = bam.apply_substep(target)
    assert tau.shape == (NUM_JOINTS,)
    assert np.all(np.isfinite(tau))
    assert float(np.max(np.abs(tau))) <= XL330_MAX_TORQUE + 1e-3

    # Next substep sees voltage sag from previous substep's total torque draw
    bam.apply_substep(target)
    assert cfg.vin_min <= bam.vin_eff < cfg.vin


@pytest.mark.upstream
@pytest.mark.skipif(not HAS_BACKLASH, reason="Backlash MJCF not present")
def test_backlash_encoder_reads_through_play() -> None:
    model, data, bam = load_microduck_model("walk_backlash", use_bam=True)
    assert bam is not None
    assert bam.has_backlash

    data.qpos[bam.qpos_ids] = DEFAULT_POSE
    # Inject +0.01 rad play on every backlash hinge
    for qid in bam.backlash_qpos_ids:
        assert qid >= 0
        data.qpos[qid] = 0.01
    mujoco.mj_forward(model, data)

    q_enc = bam.read_encoder_pos()
    np.testing.assert_allclose(q_enc, DEFAULT_POSE + 0.01, atol=1e-6)


@pytest.mark.upstream
@pytest.mark.skipif(not HAS_UPSTREAM, reason="Run ./scripts/setup.sh to fetch upstream MJCFs")
def test_domain_randomizer_does_not_accumulate() -> None:
    model, data, bam = load_microduck_model("walk", use_bam=True)
    dr = DomainRandomizer(model, bam, cfg=DRConfig.sim2real())
    orig_mass = model.body_mass.copy()
    orig_ipos = model.body_ipos.copy()
    orig_arm = model.dof_armature.copy()

    rng = np.random.default_rng(123)
    for _ in range(25):
        dr.randomize_episode(rng)

    dr.restore_defaults()
    np.testing.assert_allclose(model.body_mass, orig_mass, atol=0.0)
    np.testing.assert_allclose(model.body_ipos, orig_ipos, atol=0.0)
    np.testing.assert_allclose(model.dof_armature, orig_arm, atol=0.0)
