"""Contract, balance-pass, player, and dual-mode runner tests for Margot S0."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from margot_duck.contract import CTRL_DT, NUM_JOINTS, get_robot_assets_dir
from margot_duck.s0 import (
    EMOTION_NAMES,
    EMOTION_SPECS,
    NUM_EMOTIONS,
    S0_CROSSFADE_S,
    S0_GATE_RAMP_S,
    S0_LEG_ACTION_DIM,
    S0_MAX_FOOT_LIFT_S,
    S0_OBS_DIM,
    MicroDuckBalanceSolver,
    S0PolicyRunner,
    S0ReferenceLibrary,
    S0ReferencePlayer,
    build_s0_obs,
    combine_leg_and_head_action,
    extract_leg_action,
    load_reference_library,
    save_reference_library,
)
from margot_duck.s0.emotions import generate_raw_take

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_UPSTREAM = (get_robot_assets_dir() / "robot_walk.xml").exists()


def test_s0_contract_dimensions_and_combiner() -> None:
    assert S0_OBS_DIM == 119
    assert S0_LEG_ACTION_DIM == 10
    assert NUM_EMOTIONS == 21
    assert len(EMOTION_NAMES) == 21
    assert len(EMOTION_SPECS) == 21

    leg = np.arange(10, dtype=np.float32) * 0.1
    head = np.array([0.11, -0.22, 0.33, -0.44], dtype=np.float32)
    full = combine_leg_and_head_action(leg, head)
    assert full.shape == (NUM_JOINTS,)
    assert np.allclose(full[5:9], head)
    assert np.allclose(extract_leg_action(full), leg)


def test_s0_committed_refs_player_and_onnx_runner(tmp_path: Path) -> None:
    refs_path = REPO_ROOT / "data" / "s0_references.npz"
    lib = load_reference_library(refs_path)
    summary = lib.summary()
    assert summary["num_emotions"] == NUM_EMOTIONS
    assert lib.takes_per_emotion == 4
    assert summary["zmp_pass_count"] == summary["total_takes"] == NUM_EMOTIONS * 4
    assert summary["max_lift_dur_s"] <= S0_MAX_FOOT_LIFT_S + 1e-6

    # Verify lossless save/load round-trip without upstream MuJoCo XMLs
    roundtrip = load_reference_library(save_reference_library(lib, tmp_path / "refs.npz"))
    assert roundtrip.summary() == summary

    # Verify 0.5 s emotion crossfade continuity and 0.4 s standing/walking gate ramp
    player = S0ReferencePlayer(roundtrip, initial_emotion="neutral", seed=42)
    f0 = player.current_frame()
    assert f0.gate == pytest.approx(1.0)
    obs = build_s0_obs(np.zeros(48, dtype=np.float32), np.zeros(3, dtype=np.float32), f0)
    assert obs.shape == (S0_OBS_DIM,)
    assert obs[97 + 0] == 1.0
    assert obs[118] == pytest.approx(1.0)

    # Trigger emotion change -> check smooth crossfade over 0.5 s
    player.set_emotion("excited", take_idx=0)
    f_start = player.current_frame()
    assert np.allclose(f_start.q_ref_rel_now, f0.q_ref_rel_now, atol=1e-4)

    n_fade = int(round(S0_CROSSFADE_S / CTRL_DT))
    for _ in range(n_fade):
        player.advance((0.0, 0.0, 0.0))
    f_done = player.current_frame()
    assert f_done.emotion_id == EMOTION_NAMES.index("excited")
    assert f_done.gate == pytest.approx(1.0)

    # Command walking velocity -> gate must ramp smoothly from 1.0 to 0.0 in 0.40 s
    n_gate = int(round(S0_GATE_RAMP_S / CTRL_DT))
    for _ in range(n_gate // 2):
        f_mid = player.advance((0.25, 0.0, 0.0))
    assert 0.35 <= f_mid.gate <= 0.65
    for _ in range(n_gate):
        f_walk = player.advance((0.25, 0.0, 0.0))
    assert f_walk.gate == pytest.approx(0.0)

    # Stop walking -> gate ramps back to 1.0
    for _ in range(n_gate + 2):
        f_back = player.advance((0.0, 0.0, 0.0))
    assert f_back.gate == pytest.approx(1.0)

    # Verify committed 119D -> 10D S0 student ONNX inference and direct head passthrough
    student_onnx = REPO_ROOT / "policies" / "custom" / "s0-colab" / "s0_student.onnx"
    runner = S0PolicyRunner(student_onnx)
    assert runner.is_s0_student
    act = runner.act(np.zeros(48, dtype=np.float32), np.zeros(3, dtype=np.float32), f_done)
    assert act.shape == (NUM_JOINTS,)
    assert np.all(np.isfinite(act))
    assert np.allclose(act[5:9], f_done.q_ref_rel_now[5:9], atol=1e-6)


@pytest.mark.upstream
@pytest.mark.skipif(not HAS_UPSTREAM, reason="Run ./scripts/setup.sh to fetch upstream MJCFs")
def test_s0_mujoco_balance_solver(tmp_path: Path) -> None:
    solver = MicroDuckBalanceSolver()
    rng = np.random.default_rng(7)
    takes_groups = []
    # Verify representative calm + bouncy emotions with real MuJoCo IK + ZMP
    for eid, spec in enumerate(EMOTION_SPECS):
        raw = generate_raw_take(spec, eid, 0, rng, amplitude_scale=0.8 if spec.category == "bouncy" else 1.0)
        vt = solver.solve_take(raw)
        assert vt.q_ref_rel.shape[1] == NUM_JOINTS
        assert vt.body_pose.shape[1] == 6
        assert vt.foot_lift.shape[1] == 2
        assert vt.max_lift_dur_s <= S0_MAX_FOOT_LIFT_S + 1e-6
        assert np.all(np.isfinite(vt.q_ref_rel))
        takes_groups.append([vt])

    lib = S0ReferenceLibrary(emotion_names=EMOTION_NAMES, takes_per_emotion=1, takes=takes_groups)
    loaded = load_reference_library(save_reference_library(lib, tmp_path / "solved.npz"))
    assert loaded.summary() == lib.summary()
