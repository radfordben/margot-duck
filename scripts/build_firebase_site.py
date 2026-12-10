"""Export MargotDuck's custom skill videos, BAM M6 evals, and training curves into `firebase_public/`.

Run before deploying to Firebase Hosting:
    uv run python scripts/build_firebase_site.py
    npx -y firebase-tools@latest deploy --only hosting,firestore --project <PROJECT_ID>
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from margot_duck.hardware.rehearsal import rehearse_bundle_catalog  # noqa: E402
from margot_duck.studio.hub_data import (  # noqa: E402
    build_policy_catalog,
    build_training_runs_catalog,
    load_run_metrics,
)

PUBLIC_DIR = REPO_ROOT / "firebase_public"
DATA_DIR = PUBLIC_DIR / "data"
MEDIA_DIR = PUBLIC_DIR / "media"


def build_site(hf_user: str = "radfordben", host: str = "microduck.local") -> dict[str, int]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)

    catalog = build_policy_catalog()
    custom_items = []
    videos_copied = 0

    for item in catalog:
        if item.get("group") != "custom":
            continue
        name = str(item["name"])
        src_mp4 = REPO_ROOT / "policies" / "custom" / name / "media" / "preview.mp4"
        rel_video = None
        if src_mp4.exists():
            dst_mp4 = MEDIA_DIR / f"{name}.mp4"
            shutil.copy2(src_mp4, dst_mp4)
            rel_video = f"./media/{name}.mp4"
            videos_copied += 1

        custom_items.append(
            {
                "id": name,
                "name": name,
                "slot": item.get("slot", "walk"),
                "kind": item.get("kind", "episodic"),
                "obs_dim": item.get("obs_dim", 61),
                "action_dim": item.get("action_dim", 14),
                "is_s0": bool(item.get("is_s0", False)),
                "size_kb": item.get("size_kb", 0.0),
                "description": item.get("description", ""),
                "preview_mp4": rel_video,
                "eval": item.get("eval"),
                "deploy_cmd": item.get("deploy_cmd", ""),
                "view_cmd": f"uv run margot view policies/custom/{name}/{'s0_student.onnx' if item.get('is_s0') else 'policy.onnx'}",
            }
        )

    runs = build_training_runs_catalog()
    runs_out = []
    for r in runs:
        run_id = str(r["run_name"])
        metrics_payload = load_run_metrics(run_id)
        if isinstance(metrics_payload, dict):
            points = metrics_payload.get("points", [])
        elif isinstance(metrics_payload, list):
            points = metrics_payload
        else:
            points = []
        # Keep up to 120 points per run with scalar chart keys so static JSON stays tiny on CDN
        if len(points) > 120:
            stride = max(1, len(points) // 120)
            points = points[::stride] + ([points[-1]] if (len(points) - 1) % stride != 0 else [])
        keep_keys = (
            "step",
            "timesteps",
            "iteration",
            "iter",
            "ep_rew_mean",
            "primary_metric",
            "vel_xy_error",
            "bc_loss",
            "policy_std",
            "steps_per_sec",
        )
        slim_points = [
            {k: pt[k] for k in keep_keys if k in pt and pt[k] is not None}
            for pt in points
            if isinstance(pt, dict)
        ]
        runs_out.append(
            {
                "id": run_id,
                "name": run_id,
                "skill": r.get("task", ""),
                "accelerator": r.get("gpu", ""),
                "steps": r.get("total_steps", 0),
                "final_reward": r.get("ep_rew_mean"),
                "sps": r.get("steps_per_sec"),
                "points": slim_points,
            }
        )

    rehearsal = rehearse_bundle_catalog(host=host, hf_user=hf_user, allow_ephemeral_harness=True)
    rehearsal_payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "passing_bundles": len(rehearsal.passing_bundles),
        "total_bundles": len(rehearsal.bundles),
        "socket_passed": rehearsal.socket_rehearsal.passed,
        "socket_checks": len(rehearsal.socket_rehearsal.checks),
        "bundles": [
            {
                "name": b.name,
                "verdict": b.verdict,
                "contract": b.contract,
                "hardware_ready": b.ready_for_hardware,
                "hf_publish_cmd": b.hf_publish_cmd,
                "deploy_cmd": b.hardware_deploy_cmd,
                "rollback_cmd": b.rollback_cmd,
            }
            for b in rehearsal.bundles
        ],
    }

    (DATA_DIR / "catalog.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "skills": custom_items,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (DATA_DIR / "runs.json").write_text(
        json.dumps({"runs": runs_out}, indent=2) + "\n",
        encoding="utf-8",
    )
    (DATA_DIR / "rehearsal.json").write_text(
        json.dumps(rehearsal_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "skills": len(custom_items),
        "videos": videos_copied,
        "runs": len(runs_out),
        "passing_bundles": len(rehearsal.passing_bundles),
    }


def main() -> None:
    stats = build_site()
    print(
        f"Built Firebase Hosting bundle in {PUBLIC_DIR}: "
        f"{stats['skills']} skills, {stats['videos']} MP4 previews, "
        f"{stats['runs']} training runs, {stats['passing_bundles']} hardware-ready bundles."
    )


if __name__ == "__main__":
    main()
