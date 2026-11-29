"""End-to-end verification tests against official Pollen Robotics ONNX policies."""

from __future__ import annotations

from pathlib import Path

import pytest

from margot_duck.contract import OFFICIAL_POLICIES_DIR, get_robot_assets_dir
from margot_duck.deployment.evaluator import evaluate_policy
from margot_duck.deployment.renderer import render_policy_rollout

HAS_UPSTREAM = (get_robot_assets_dir() / "robot_walk.xml").exists()
VELSTAND_PATH = OFFICIAL_POLICIES_DIR / "velstand.onnx"


@pytest.mark.upstream
@pytest.mark.skipif(
    not (HAS_UPSTREAM and VELSTAND_PATH.exists()),
    reason="Run ./scripts/setup.sh to fetch upstream MJCFs and official velstand.onnx",
)
def test_official_velstand_policy_passes_bam_safety_gates(tmp_path: Path) -> None:
    """Proves our 61D obs contract + BAM M6 XL330 physics matches Pollen's shipped velstand.onnx."""
    out_json = tmp_path / "eval_report.json"
    report = evaluate_policy(VELSTAND_PATH, suite="quick", out_json=out_json)
    assert out_json.exists()
    assert report.onnx_check["passed"] is True
    assert report.safety_gates["no_nan_ok"] is True
    assert report.summary["survival_rate"] == 1.0
    assert report.verdict in ("PASS", "WARN")


@pytest.mark.upstream
@pytest.mark.slow
@pytest.mark.skipif(
    not (HAS_UPSTREAM and VELSTAND_PATH.exists()),
    reason="Run ./scripts/setup.sh first",
)
def test_headless_render_produces_video_and_contact_sheet(tmp_path: Path) -> None:
    res = render_policy_rollout(
        VELSTAND_PATH,
        tmp_path / "render",
        seconds=1.2,
        twist_cmd=(0.2, 0.0, 0.0),
        width=320,
        height=240,
        fps=10,
    )
    assert res.video_path.exists() and res.video_path.stat().st_size > 1000
    assert res.contact_sheet_path.exists() and res.contact_sheet_path.stat().st_size > 1000
    assert res.frames_rendered >= 5
