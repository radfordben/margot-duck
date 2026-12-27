"""Tests for the DeepMind Robotics Stack integrations in MargotDuck.

Covers:
  1. Gemini Robotics ER 2 spatial pointing, safety clamping, and bounded orchestration.
  2. Automated rollout video QA with moment finding, progress brackets, and verdict fusion.
  3. Open X-Embodiment / RLDS 50 Hz episode recording, validation, and real BAM M6 capture.
"""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from margot_duck.companion import (
    GEMINI_ER2_MODEL,
    GEMINI_ER2_STREAMING_MODEL,
    CompanionAgent,
    CompanionVitals,
    GeminiER2Client,
    GeminiER2Director,
    GeminiER2Error,
    PerceptionFrame,
    SpatialPoint,
    parse_spatial_points,
    point_to_head_and_twist,
)
from margot_duck.contract import (
    ACTION_DIM,
    ANG_VEL_Z_RANGE,
    DEFAULT_POSE,
    HEAD_CMD_FULL_RANGES,
    LIN_VEL_X_RANGE,
    OBS_DIM,
    REPO_ROOT,
)
from margot_duck.data import (
    RLDS_SCHEMA_VERSION,
    RLDSEpisodeRecorder,
    load_rlds_episode,
    record_policy_rlds,
    validate_rlds_episode,
)
from margot_duck.deployment.video_judge import (
    combine_physics_and_visual_verdicts,
    judge_rollout_video,
)


class _DummyDispatcher:
    def __init__(self) -> None:
        self.emotions: list[str] = []
        self.twists: list[tuple[float, float, float]] = []
        self.heads: list[tuple[float, float, float, float]] = []
        self.tricks: list[str] = []

    def available_tricks(self) -> list[str]:
        return ["bow-colab", "spin-colab", "s0-colab"]

    def set_emotion(self, emotion: str) -> None:
        self.emotions.append(emotion)

    def set_twist(self, vx: float, vy: float, vyaw: float) -> None:
        self.twists.append((vx, vy, vyaw))

    def set_head(self, head: tuple[float, float, float, float]) -> None:
        self.heads.append(head)

    def activate_trick(self, bundle_name: str) -> bool:
        self.tricks.append(bundle_name)
        return True

    def return_to_s0(self) -> None:
        self.tricks.append("s0-colab")


def test_gemini_er2_spatial_point_to_head_twist_and_cliff_safety() -> None:
    raw_text = '```json\n[{"point": [250, 100], "label": "red ball"}]\n```'
    pts = parse_spatial_points(raw_text)
    assert len(pts) == 1
    assert pts[0] == SpatialPoint(y=250.0, x=100.0, label="red ball")

    # Target is upper-left -> positive yaw (turn left), negative pitch (look up)
    head, twist = point_to_head_and_twist(pts[0], approach=True, cliff_blocked=False)
    for val, (lo, hi) in zip(head, HEAD_CMD_FULL_RANGES, strict=True):
        assert lo <= val <= hi
    assert head[2] > 0.0
    assert head[1] < 0.0
    assert LIN_VEL_X_RANGE[0] <= twist[0] <= LIN_VEL_X_RANGE[1]
    assert ANG_VEL_Z_RANGE[0] <= twist[2] <= ANG_VEL_Z_RANGE[1]
    assert twist[2] > 0.0

    # Cliff guard MUST zero out locomotion even when approach=True
    head_cliff, twist_cliff = point_to_head_and_twist(pts[0], approach=True, cliff_blocked=True)
    assert head_cliff == head
    assert twist_cliff == (0.0, 0.0, 0.0)

    # Director tool execution also enforces cliff guard and clamps excessive velocities
    director = GeminiER2Director(api_key="test-key")
    cliff_perception = PerceptionFrame(cliff_detected=True, floor_range_m=1.45, cliff_turn_side="left")
    res, directive = director.execute_tool_call(
        "set_velocity",
        {"vx": 2.5, "vy": -1.5, "vyaw": 5.0},
        perception=cliff_perception,
        available_tricks=["bow-colab"],
    )
    assert res["status"] == "ok"
    assert res["cliff_blocked"] is True
    assert directive is not None
    assert directive.twist is not None
    assert directive.twist[0] == 0.0
    assert directive.twist[1] == pytest.approx(-0.3)
    assert directive.twist[2] == pytest.approx(1.0)


def test_gemini_er2_orchestration_loop_bounded_and_403_diagnostic() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def _mock_transport(
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float,
    ) -> dict[str, Any]:
        assert headers["x-goog-api-key"] == "fake-er2-key"
        assert payload["model"] == GEMINI_ER2_MODEL
        seen_payloads.append(payload)
        if len(seen_payloads) == 1:
            return {
                "id": "inter_001",
                "outputs": [
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "name": "do_skill",
                        "arguments": {"skill_name": "bow-colab", "duration_s": 4.0},
                    }
                ],
            }
        return {
            "id": "inter_002",
            "outputs": [{"type": "text", "text": "Bowing politely for you."}],
        }

    client = GeminiER2Client(api_key="fake-er2-key", transport=_mock_transport)
    director = GeminiER2Director(client=client, max_orchestration_steps=4)
    assert director.config_summary()["streaming_model"] == GEMINI_ER2_STREAMING_MODEL

    directive = director.decide_utterance(
        "please take a polite bow",
        PerceptionFrame(),
        CompanionVitals(),
        ["bow-colab", "spin-colab"],
    )
    assert len(seen_payloads) == 2
    assert seen_payloads[1]["previous_interaction_id"] == "inter_001"
    assert directive.trick == "bow-colab"
    assert directive.speech_reply == "Bowing politely for you."
    assert directive.source == "llm"

    # Infinite tool-call loop must stop cleanly at max_steps
    def _infinite_tool_transport(
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float,
    ) -> dict[str, Any]:
        return {
            "id": f"loop_{len(payload)}",
            "outputs": [
                {"type": "function_call", "id": "fc_loop", "name": "stop", "arguments": {}}
            ],
        }

    loop_client = GeminiER2Client(api_key="fake-er2-key", transport=_infinite_tool_transport)
    orch = loop_client.orchestrate_task(
        "keep stopping",
        tool_executor=lambda _n, _a: {"status": "ok"},
        max_steps=3,
    )
    assert orch.completed is False
    assert orch.steps_executed == 3
    assert orch.stopped_reason == "max_steps_reached"
    assert len(orch.tool_calls) == 3

    # HTTP 403 must produce an actionable unrestricted-key diagnostic
    err_body = io.BytesIO(b'{"error": {"message": "API key restrictions required"}}')
    http_403 = urllib.error.HTTPError(
        url="https://generativelanguage.googleapis.com/v1beta/interactions",
        code=403,
        msg="Forbidden",
        hdrs=None,  # type: ignore[arg-type]
        fp=err_body,
    )
    real_client = GeminiER2Client(api_key="unrestricted-key")
    with patch("urllib.request.urlopen", side_effect=http_403):
        with pytest.raises(GeminiER2Error) as exc_info:
            real_client.point_objects(b"\xff\xd8\xff", "duck")
    assert exc_info.value.status_code == 403
    assert "403 Forbidden" in str(exc_info.value)
    assert "Unrestricted API keys" in str(exc_info.value)


def test_companion_agent_er2_point_dispatch() -> None:
    def _point_transport(
        _url: str,
        _headers: dict[str, str],
        _payload: dict[str, Any],
        _timeout: float,
    ) -> dict[str, Any]:
        return {
            "id": "inter_pt",
            "outputs": [{"type": "text", "text": '[{"point": [600, 800], "label": "blue mug"}]'}],
        }

    disp = _DummyDispatcher()
    agent = CompanionAgent(
        disp,
        director=GeminiER2Director(client=GeminiER2Client(api_key="k", transport=_point_transport)),
    )
    points, directive = agent.point_visual_target(
        b"fakejpeg",
        "blue mug",
        PerceptionFrame(),
        approach=True,
    )
    assert points[0]["label"] == "blue mug"
    assert directive.head_look is not None
    assert len(disp.heads) == 1
    assert len(disp.twists) == 1
    assert disp.twists[0][2] < 0.0  # target on right (x=800) -> turn right (negative vyaw)


def test_video_judge_moment_finding_progress_and_reward_hacking_downgrade(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bow-colab"
    (bundle_dir / "media").mkdir(parents=True)
    (bundle_dir / "media" / "preview.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    (bundle_dir / "policy.json").write_text(
        json.dumps({"name": "bow-colab", "description": "Polite MicroDuck bow"}),
        encoding="utf-8",
    )
    (bundle_dir / "eval_report.json").write_text(
        json.dumps({"verdict": "PASS"}),
        encoding="utf-8",
    )

    # Case 1: Clean pass + saved report
    def _pass_transport(_u: str, _h: dict[str, str], _p: dict[str, Any], _t: float) -> dict[str, Any]:
        return {
            "id": "vid_pass",
            "outputs": [
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "completion_time_seconds": 2.35,
                            "progress_level": "80-100",
                            "reward_hacking_suspected": False,
                            "summary": "Duck dips torso forward into a balanced bow and recovers upright.",
                        }
                    ),
                }
            ],
        }

    rep_pass = judge_rollout_video(
        bundle_dir,
        client=GeminiER2Client(api_key="k", transport=_pass_transport),
        save_report=True,
    )
    assert rep_pass.completion_time_seconds == pytest.approx(2.35)
    assert rep_pass.progress_level == "80-100"
    assert rep_pass.visual_verdict == "PASS"
    assert rep_pass.physics_verdict == "PASS"
    assert rep_pass.combined_verdict == "PASS"
    assert (bundle_dir / "video_qa_report.json").exists()

    # Case 2: Physics PASS + reward hacking detected -> MUST downgrade to FAIL
    def _hack_transport(_u: str, _h: dict[str, str], _p: dict[str, Any], _t: float) -> dict[str, Any]:
        return {
            "id": "vid_hack",
            "outputs": [
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "completion_time_seconds": None,
                            "progress_level": "80-100",
                            "reward_hacking_suspected": True,
                            "summary": "Robot stands frozen upright without bowing to farm alive bonus.",
                        }
                    ),
                }
            ],
        }

    rep_hack = judge_rollout_video(
        bundle_dir,
        client=GeminiER2Client(api_key="k", transport=_hack_transport),
    )
    assert rep_hack.physics_verdict == "PASS"
    assert rep_hack.visual_verdict == "FAIL"
    assert rep_hack.combined_verdict == "FAIL"

    # Case 3: Partial progress (60-80) -> WARN
    assert combine_physics_and_visual_verdicts("PASS", "WARN") == "WARN"
    assert combine_physics_and_visual_verdicts("FAIL", "PASS") == "FAIL"


def test_rlds_episode_recorder_roundtrip_and_oxe_schema_validation(tmp_path: Path) -> None:
    ds_dir = tmp_path / "rlds_ds"
    rec = RLDSEpisodeRecorder(ds_dir, dataset_name="margot_test_rlds")
    rng = np.random.default_rng(7)

    ep_id = rec.start_episode("walk forward steadily", policy_name="velstand-colab")
    assert ep_id == "episode_0000"

    for _idx in range(12):
        obs = rng.normal(0.0, 0.1, size=(OBS_DIM,)).astype(np.float32)
        act = rng.normal(0.0, 0.2, size=(ACTION_DIM,)).astype(np.float32)
        img = rng.integers(0, 255, size=(16, 20, 3), dtype=np.uint8)
        tof = rng.uniform(0.2, 2.5, size=(8, 8)).astype(np.float32)
        rec.add_step(
            obs,
            act,
            reward=1.25,
            discount=1.0,
            image_rgb=img,
            tof_8x8=tof,
        )

    ep_path = rec.finish_episode(is_terminal=True)
    assert ep_path.exists()
    assert validate_rlds_episode(ep_path) == []

    loaded = load_rlds_episode(ep_path)
    meta = loaded["metadata"]
    steps = loaded["steps"]
    assert meta["schema"] == RLDS_SCHEMA_VERSION
    assert meta["embodiment"] == "pollen_microduck"
    assert meta["control_hz"] == 50
    assert meta["num_steps"] == 12
    assert meta["has_image_rgb"] is True
    assert meta["has_tof_8x8"] is True
    assert meta["terminated"] is True

    assert steps["observation/state_61d"].shape == (12, OBS_DIM)
    assert steps["action"].shape == (12, ACTION_DIM)
    assert steps["observation/image_rgb"].shape == (12, 16, 20, 3)
    assert steps["observation/tof_8x8"].shape == (12, 8, 8)
    assert np.allclose(
        steps["observation/joint_pos"],
        steps["observation/joint_pos_rel"] + DEFAULT_POSE,
        atol=1e-5,
    )
    assert bool(steps["is_first"][0]) is True
    assert not bool(np.any(steps["is_first"][1:]))
    assert bool(steps["is_last"][-1]) is True
    assert not bool(np.any(steps["is_last"][:-1]))
    assert bool(steps["is_terminal"][-1]) is True
    assert float(steps["discount"][-1]) == 0.0

    info = json.loads((ds_dir / "dataset_info.json").read_text(encoding="utf-8"))
    assert info["num_episodes"] == 1
    assert info["total_steps"] == 12
    assert info["schema"] == RLDS_SCHEMA_VERSION

    # Corrupt is_first and verify validator catches it
    corrupted = dict(steps)
    bad_first = np.array(corrupted["is_first"], copy=True)
    bad_first[3] = True
    corrupted["is_first"] = bad_first
    bad_path = ds_dir / "episodes" / "corrupt.npz"
    np.savez_compressed(bad_path, **corrupted)
    issues = validate_rlds_episode(bad_path)
    assert any("is_first" in msg for msg in issues)


@pytest.mark.upstream
def test_record_policy_rlds_real_mujoco_rollout(tmp_path: Path) -> None:
    bundle = REPO_ROOT / "policies" / "custom" / "velstand-colab"
    if not (bundle / "policy.onnx").exists():
        pytest.skip("velstand-colab bundle not present")

    out_dir = tmp_path / "mujoco_rlds"
    saved = record_policy_rlds(
        bundle,
        out_dir,
        episodes=1,
        duration_s=1.0,
        instruction="walk forward at 0.20 m/s",
        twist_cmd=(0.20, 0.0, 0.0),
        backlash=True,
        render_rgb=False,
        record_tof=True,
    )
    assert len(saved) == 1
    assert validate_rlds_episode(saved[0]) == []

    loaded = load_rlds_episode(saved[0])
    assert loaded["metadata"]["policy_name"] == "velstand-colab"
    assert loaded["metadata"]["has_tof_8x8"] is True
    assert loaded["steps"]["observation/state_61d"].shape == (50, OBS_DIM)
    assert loaded["steps"]["action"].shape == (50, ACTION_DIM)
    assert loaded["steps"]["observation/tof_8x8"].shape == (50, 8, 8)
