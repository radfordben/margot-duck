"""Export MargotDuck's custom skill videos, BAM M6 evals, and training curves into `firebase_public/`.

Run before deploying to Firebase Hosting:
    uv run python scripts/build_firebase_site.py
    npx -y firebase-tools@latest deploy --only hosting,firestore --project <PROJECT_ID>
"""

from __future__ import annotations

import json
import shutil
import sys
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from margot_duck.contract import get_robot_assets_dir  # noqa: E402
from margot_duck.hardware.rehearsal import rehearse_bundle_catalog  # noqa: E402
from margot_duck.studio.hub_data import (  # noqa: E402
    build_policy_catalog,
    build_training_runs_catalog,
    load_run_metrics,
)

PUBLIC_DIR = REPO_ROOT / "firebase_public"
DATA_DIR = PUBLIC_DIR / "data"
MEDIA_DIR = PUBLIC_DIR / "media"
SIM_DIR = PUBLIC_DIR / "sim"
WEB_SIM_MODULES = REPO_ROOT / "web_sim" / "node_modules"

SCENE_WASM_XML = """<mujoco model="margot_wasm_scene">
  <option timestep="0.005" iterations="50" solver="Newton" tolerance="1e-10"/>
  <include file="robot_groundcontact.xml"/>
  <include file="ball.xml"/>
  <worldbody>
    <light pos="0 0 3.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" pos="0 0 0" type="plane" rgba="0.09 0.13 0.19 1" friction="1.0 0.005 0.0001"/>
  </worldbody>
</mujoco>
"""


def _stage_wasm_simulator(custom_items: list[dict]) -> dict[str, int]:
    """Copy zero-bundler MuJoCo WASM + ORT Web + Three.js + robot assets + passing 61D->14D ONNX files."""
    runtime_dir = SIM_DIR / "runtime"
    sim_xml_dir = SIM_DIR / "simulation"
    sim_assets_dir = sim_xml_dir / "assets"
    sim_policies_dir = SIM_DIR / "policies"

    for d in (runtime_dir, sim_xml_dir, sim_assets_dir, sim_policies_dir):
        d.mkdir(parents=True, exist_ok=True)

    runtime_sources = [
        WEB_SIM_MODULES / "three" / "build" / "three.module.min.js",
        WEB_SIM_MODULES / "three" / "examples" / "jsm" / "controls" / "OrbitControls.js",
        WEB_SIM_MODULES / "@mujoco" / "mujoco" / "mujoco.js",
        WEB_SIM_MODULES / "@mujoco" / "mujoco" / "mujoco.wasm",
        WEB_SIM_MODULES / "onnxruntime-web" / "dist" / "ort.wasm.bundle.min.mjs",
        WEB_SIM_MODULES / "onnxruntime-web" / "dist" / "ort-wasm-simd-threaded.mjs",
        WEB_SIM_MODULES / "onnxruntime-web" / "dist" / "ort-wasm-simd-threaded.wasm",
    ]
    runtime_copied = 0
    for src in runtime_sources:
        if src.exists():
            dst = runtime_dir / src.name
            shutil.copyfile(src, dst)
            dst.chmod(0o644)
            runtime_copied += 1

    # Stage robot XML + ball XML + exact referenced STLs
    robot_dir = get_robot_assets_dir()
    robot_xml = robot_dir / "robot_groundcontact.xml"
    ball_xml = robot_dir / "ball.xml"
    sim_files: list[str] = []
    if robot_xml.exists() and ball_xml.exists():
        (sim_xml_dir / "scene_wasm.xml").write_text(SCENE_WASM_XML, encoding="utf-8")
        shutil.copy2(robot_xml, sim_xml_dir / "robot_groundcontact.xml")
        shutil.copy2(ball_xml, sim_xml_dir / "ball.xml")
        sim_files.extend(["scene_wasm.xml", "robot_groundcontact.xml", "ball.xml"])

        root = ET.fromstring(robot_xml.read_text(encoding="utf-8"))
        seen_stls: set[str] = set()
        for mesh_el in root.findall(".//mesh"):
            fname = mesh_el.attrib.get("file")
            if not fname or fname in seen_stls:
                continue
            seen_stls.add(fname)
            src_stl = robot_dir / "assets" / fname
            if src_stl.exists():
                shutil.copy2(src_stl, sim_assets_dir / fname)
                sim_files.append(f"assets/{fname}")

        (sim_xml_dir / "files.json").write_text(
            json.dumps(sim_files, indent=2) + "\n",
            encoding="utf-8",
        )

    # Stage passing 61D -> 14D custom ONNX policies
    policies_manifest: list[dict] = []
    for item in custom_items:
        verdict = str((item.get("eval") or {}).get("verdict") or "").upper()
        if item.get("is_s0") or item.get("obs_dim") != 61 or item.get("action_dim") != 14:
            continue
        if verdict != "PASS":
            continue
        name = str(item["name"])
        bundle_dir = REPO_ROOT / "policies" / "custom" / name
        src_onnx = bundle_dir / "policy.onnx"
        manifest_path = bundle_dir / "manifest.json"
        if not src_onnx.exists() or not manifest_path.exists():
            continue

        shutil.copy2(src_onnx, sim_policies_dir / f"{name}.onnx")
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        policies_manifest.append(
            {
                "name": name,
                "kind": m.get("kind", "episodic"),
                "slot": m.get("slot", "walk"),
                "description": m.get("description", ""),
                "command": m.get("command", {}),
                "duration_s": m.get("duration_s"),
                "ramp_s": m.get("ramp_s"),
                "url": f"./sim/policies/{name}.onnx",
            }
        )

    (sim_policies_dir / "manifest.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "policies": policies_manifest,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "wasm_runtime_files": runtime_copied,
        "wasm_sim_files": len(sim_files),
        "wasm_policies": len(policies_manifest),
    }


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

        verdict = str((item.get("eval") or {}).get("verdict") or "").upper()
        wasm_playable = (
            not item.get("is_s0")
            and item.get("obs_dim") == 61
            and item.get("action_dim") == 14
            and verdict == "PASS"
        )

        custom_items.append(
            {
                "id": name,
                "name": name,
                "slot": item.get("slot", "walk"),
                "kind": item.get("kind", "episodic"),
                "obs_dim": item.get("obs_dim", 61),
                "action_dim": item.get("action_dim", 14),
                "is_s0": bool(item.get("is_s0", False)),
                "wasm_playable": wasm_playable,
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

    arena_src = REPO_ROOT / "policies" / "custom" / "arena_scores.json"
    arena_count = 0
    if arena_src.exists():
        shutil.copy2(arena_src, DATA_DIR / "arena_scores.json")
        arena_data = json.loads(arena_src.read_text(encoding="utf-8"))
        arena_count = len(arena_data.get("results", []))

    wasm_stats = _stage_wasm_simulator(custom_items)

    return {
        "skills": len(custom_items),
        "videos": videos_copied,
        "runs": len(runs_out),
        "passing_bundles": len(rehearsal.passing_bundles),
        "arena_scores": arena_count,
        **wasm_stats,
    }


def main() -> None:
    stats = build_site()
    print(
        f"Built Firebase Hosting bundle in {PUBLIC_DIR}: "
        f"{stats['skills']} skills, {stats['videos']} MP4 previews, "
        f"{stats['runs']} training runs, {stats['passing_bundles']} hardware-ready bundles, "
        f"{stats['wasm_policies']} WASM ONNX policies ({stats['wasm_sim_files']} sim files), "
        f"{stats['arena_scores']} Arena scores."
    )


if __name__ == "__main__":
    main()
