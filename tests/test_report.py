"""Tests for standalone interactive HTML training progress report generator."""

from __future__ import annotations

import json
from pathlib import Path

from margot_duck.deployment.report import generate_training_report


def test_generate_training_report_multi_run(tmp_path: Path) -> None:
    runs = []
    for name, base_rew in (("run-a", 10.0), ("run-b", 120.0)):
        rdir = tmp_path / name
        rdir.mkdir()
        (rdir / "run_meta.json").write_text(
            json.dumps({"run_name": name, "skill": "stand", "status": "completed", "steps_per_sec": 380.0})
        )
        rows = [
            {
                "step": 2048 * (i + 1),
                "wall_s": 5.0 * (i + 1),
                "sps": 380.0,
                "ep_rew_mean": base_rew + 25.0 * i,
                "ep_len_mean": 50.0 + 40.0 * i,
                "policy_std_deg": 11.5 - 0.1 * i,
                "trunk_z_mean": 0.116,
                "tilt_deg_mean": 12.0 - 2.0 * i,
                "peak_torque_nm": 0.45,
                "terms": {"upright": 1.8 + 0.1 * i, "action_rate_l2": -0.2},
            }
            for i in range(4)
        ]
        (rdir / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        runs.append(rdir)

    out_html = tmp_path / "report.html"
    res = generate_training_report(runs, out_html)
    assert res.html_path.exists()
    assert res.runs_included == ["run-a", "run-b"]
    assert res.total_points == 8
    text = out_html.read_text(encoding="utf-8")
    assert "run-a" in text and "run-b" in text and "ep_rew_mean" in text
