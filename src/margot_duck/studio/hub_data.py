"""Read-only data aggregators for the MargotDuck Hub (policies, eval reports, training runs, hardware).

Pure filesystem + metadata loaders with zero MuJoCo dependency so unit tests and Hub views
work instantaneously even before `./scripts/setup.sh`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from margot_duck.contract import OFFICIAL_POLICIES_DIR, REPO_ROOT
from margot_duck.hardware.robotd_client import DEFAULT_ROBOTD_SOCK, DEFAULT_SIM_SOCK


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _summarize_eval(eval_data: dict[str, Any] | None, s0_eval: dict[str, Any] | None) -> dict[str, Any]:
    if s0_eval is not None:
        stand_ok = int(s0_eval.get("standing_pass_count", 0))
        stand_tot = int(s0_eval.get("standing_total", 21))
        walk_ok = int(s0_eval.get("walking_pass_count", 0))
        walk_tot = int(s0_eval.get("walking_total", 21))
        trans_ok = bool(s0_eval.get("transition_survived", False))
        passed = stand_ok == stand_tot and walk_ok == walk_tot and trans_ok
        return {
            "type": "s0",
            "verdict": "PASS" if passed else "WARN",
            "standing_pass": f"{stand_ok}/{stand_tot}",
            "walking_pass": f"{walk_ok}/{walk_tot}",
            "transition_survived": trans_ok,
            "mean_leg_rmse_rad": s0_eval.get("mean_leg_rmse_rad"),
            "mean_head_rmse_rad": s0_eval.get("mean_head_rmse_rad"),
            "max_torque_nm": s0_eval.get("max_torque_nm"),
            "max_impact_az": s0_eval.get("max_impact_az"),
            "backlash": bool(s0_eval.get("backlash", True)),
            "rows": s0_eval.get("rows", []),
        }

    if eval_data is None:
        return {"type": "none", "verdict": "UNVERIFIED"}

    scenarios = eval_data.get("scenarios", [])
    n_scen = len(scenarios)
    surv_rate = (
        sum(1 for s in scenarios if s.get("survived")) / n_scen if n_scen else None
    )
    peak_tau = max((float(s.get("peak_torque_nm", 0.0)) for s in scenarios), default=None)
    peak_az = max((float(s.get("peak_impact_az", 0.0)) for s in scenarios), default=None)
    mean_tilt = (
        sum(float(s.get("mean_tilt_deg", 0.0)) for s in scenarios) / n_scen
        if n_scen
        else None
    )
    vel_errs = [
        float(s["vel_rmse"]) for s in scenarios if s.get("vel_rmse") is not None
    ]
    mean_vel_rmse = sum(vel_errs) / len(vel_errs) if vel_errs else None
    onnx_chk = eval_data.get("onnx_check") or {}

    return {
        "type": "bam_m6",
        "verdict": str(eval_data.get("verdict", "UNKNOWN")),
        "suite": eval_data.get("suite", "quick"),
        "survival_rate": round(surv_rate, 3) if surv_rate is not None else None,
        "peak_torque_nm": round(peak_tau, 3) if peak_tau is not None else None,
        "peak_impact_az": round(peak_az, 2) if peak_az is not None else None,
        "mean_tilt_deg": round(mean_tilt, 2) if mean_tilt is not None else None,
        "mean_vel_rmse": round(mean_vel_rmse, 4) if mean_vel_rmse is not None else None,
        "mean_latency_ms": onnx_chk.get("mean_latency_ms"),
        "safety_gates": eval_data.get("safety_gates", {}),
        "scenarios": scenarios,
    }


def _find_contact_sheet(bundle_name: str, bundle_dir: Path) -> str | None:
    # Check inside bundle media/ first, then renders/
    for cand in (
        bundle_dir / "media" / "contact_sheet.png",
        bundle_dir / "contact_sheet.png",
    ):
        if cand.exists():
            return f"/api/media/policy/{bundle_name}/{cand.name}"

    renders_dir = REPO_ROOT / "renders"
    if renders_dir.exists():
        # Match e.g. velstand-colab -> colab-velstand-v1 or exact name
        slug = bundle_name.replace("-colab", "").replace("-", "_")
        for rdir in sorted(renders_dir.iterdir()):
            if not rdir.is_dir():
                continue
            rslug = rdir.name.replace("-", "_")
            if (bundle_name in rdir.name or slug in rslug) and (rdir / "contact_sheet.png").exists():
                return f"/api/media/render/{rdir.name}/contact_sheet.png"
    return None


def build_policy_catalog(repo_root: Path | None = None) -> list[dict[str, Any]]:
    """Build rich catalog of custom bundles, official HF policies, local runs, and exports."""
    root = repo_root or REPO_ROOT
    items: list[dict[str, Any]] = []

    custom_dir = root / "policies" / "custom"
    if custom_dir.exists():
        for bundle_dir in sorted(custom_dir.iterdir()):
            if not bundle_dir.is_dir() or bundle_dir.name == "checkpoints":
                continue
            # Primary ONNX file: s0_student.onnx or policy.onnx or first *.onnx
            onnx_file = (
                bundle_dir / "s0_student.onnx"
                if (bundle_dir / "s0_student.onnx").exists()
                else bundle_dir / "policy.onnx"
                if (bundle_dir / "policy.onnx").exists()
                else next(iter(sorted(bundle_dir.glob("*.onnx"))), None)
            )
            if onnx_file is None:
                continue

            manifest = _read_json(bundle_dir / "manifest.json")
            eval_data = _read_json(bundle_dir / "eval_report.json")
            s0_eval = _read_json(bundle_dir / "s0_eval_report.json")
            run_summary = _read_json(bundle_dir / "run_summary.json")
            is_s0 = onnx_file.name == "s0_student.onnx" or s0_eval is not None
            is_tof_nav = onnx_file.name == "tof_nav.onnx"

            preview_mp4 = (
                f"/api/media/policy/{bundle_dir.name}/preview.mp4"
                if (bundle_dir / "media" / "preview.mp4").exists()
                else None
            )
            contact_sheet = _find_contact_sheet(bundle_dir.name, bundle_dir)
            readme_excerpt = ""
            readme = bundle_dir / "README.md"
            if readme.exists():
                lines = [ln.strip() for ln in readme.read_text(encoding="utf-8").splitlines() if ln.strip()]
                readme_excerpt = " ".join(lines[:4])[:280]

            slot = (manifest or {}).get("slot") or (
                "s0_unified" if is_s0 else ("tof_nav" if is_tof_nav else "walk")
            )
            kind = (manifest or {}).get("kind") or (
                "unified_s0" if is_s0 else ("navigator" if is_tof_nav else "perpetual")
            )
            obs_dim = 119 if is_s0 else (73 if is_tof_nav else int((manifest or {}).get("obs_len", 61)))
            act_dim = 10 if is_s0 else (3 if is_tof_nav else int((manifest or {}).get("action_len", 14)))
            description = (
                (manifest or {}).get("description")
                or (
                    "Unified Margot S0 walking + 21-emotion student (119 -> 10 legs; head & beak follow 50 Hz reference player)."
                    if is_s0
                    else (
                        "Learned 10 Hz VL53L5CX 8x8 ToF obstacle-avoidance navigator (73D -> 3D twist) steering velstand-colab / s0-colab."
                        if is_tof_nav
                        else readme_excerpt
                    )
                )
            )

            items.append(
                {
                    "id": f"custom/{bundle_dir.name}",
                    "name": bundle_dir.name,
                    "group": "custom",
                    "onnx_path": str(onnx_file),
                    "onnx_filename": onnx_file.name,
                    "size_kb": round(onnx_file.stat().st_size / 1024.0, 1),
                    "obs_dim": obs_dim,
                    "action_dim": act_dim,
                    "is_s0": is_s0,
                    "slot": slot,
                    "kind": kind,
                    "schema_version": (manifest or {}).get("schema_version"),
                    "description": description,
                    "preview_mp4": preview_mp4,
                    "contact_sheet": contact_sheet,
                    "eval": _summarize_eval(eval_data, s0_eval),
                    "training": run_summary,
                    "deploy_cmd": f"uv run margot duck deploy {onnx_file.relative_to(root)} --host microduck.local --slot {slot}",
                }
            )

    if OFFICIAL_POLICIES_DIR.exists():
        for p in sorted(OFFICIAL_POLICIES_DIR.glob("*.onnx")):
            items.append(
                {
                    "id": f"official/{p.stem}",
                    "name": p.stem,
                    "group": "official",
                    "onnx_path": str(p),
                    "onnx_filename": p.name,
                    "size_kb": round(p.stat().st_size / 1024.0, 1),
                    "obs_dim": 61,
                    "action_dim": 14,
                    "is_s0": False,
                    "slot": "walk",
                    "kind": "official",
                    "schema_version": 2,
                    "description": f"Pollen Robotics official baseline policy ({p.name}).",
                    "preview_mp4": None,
                    "contact_sheet": None,
                    "eval": {"type": "official", "verdict": "BASELINE"},
                    "training": None,
                    "deploy_cmd": f"uv run margot duck deploy {p} --host microduck.local --slot walk",
                }
            )

    runs_dir = root / "runs"
    if runs_dir.exists():
        for p in sorted(runs_dir.glob("*/*.onnx")):
            rname = p.parent.name
            meta = _read_json(p.parent / "run_meta.json") or _read_json(p.parent / "run_summary.json")
            items.append(
                {
                    "id": f"run/{rname}/{p.stem}",
                    "name": f"{rname}/{p.stem}",
                    "group": "local",
                    "onnx_path": str(p),
                    "onnx_filename": p.name,
                    "size_kb": round(p.stat().st_size / 1024.0, 1),
                    "obs_dim": 119 if "s0" in p.name or "teacher2" in p.name else 61,
                    "action_dim": 10 if "s0" in p.name or "teacher2" in p.name else 14,
                    "is_s0": "s0" in p.name,
                    "slot": (meta or {}).get("skill", "custom"),
                    "kind": "local_run",
                    "schema_version": None,
                    "description": (meta or {}).get("description") or f"Training run output from runs/{rname}.",
                    "preview_mp4": None,
                    "contact_sheet": None,
                    "eval": {"type": "none", "verdict": "LOCAL"},
                    "training": meta,
                    "deploy_cmd": f"uv run margot eval {p.relative_to(root)} --suite full",
                }
            )

    return items


def build_training_runs_catalog(repo_root: Path | None = None) -> list[dict[str, Any]]:
    """Aggregate all local runs (`runs/*`) and committed Colab checkpoint runs."""
    root = repo_root or REPO_ROOT
    by_name: dict[str, dict[str, Any]] = {}

    # 1. Committed Colab checkpoints (always available even in fresh clones!)
    ckpt_root = root / "policies" / "custom" / "checkpoints"
    if ckpt_root.exists():
        for cdir in sorted(ckpt_root.iterdir()):
            if not cdir.is_dir():
                continue
            summary = _read_json(cdir / "run_summary.json") or {}
            ckpts = sorted(p.name for p in cdir.glob("*.pt"))
            final_m = summary.get("final_metrics") or {}
            t2_m = summary.get("teacher2_final") or {}
            st_m = summary.get("student_final") or {}
            by_name[cdir.name] = {
                "run_name": cdir.name,
                "source": "colab_checkpoint",
                "task": summary.get("task") or summary.get("task_id") or summary.get("skill") or cdir.name,
                "gpu": summary.get("gpu", "Google Colab GPU"),
                "num_envs": summary.get("num_envs"),
                "max_iterations": summary.get("max_iterations") or summary.get("teacher2_iters"),
                "total_steps": final_m.get("total_timesteps")
                or summary.get("total_steps")
                or (
                    int(t2_m.get("step", 0)) + int(st_m.get("step", 0))
                    if (t2_m or st_m)
                    else None
                ),
                "wall_seconds": summary.get("train_elapsed_s")
                or summary.get("wall_seconds")
                or summary.get("total_elapsed_s"),
                "ep_rew_mean": final_m.get("ep_rew_mean") or t2_m.get("ep_rew_mean"),
                "policy_std": final_m.get("policy_std") or t2_m.get("policy_std"),
                "bc_loss": st_m.get("bc_loss") or final_m.get("expert_bc_loss"),
                "steps_per_sec": final_m.get("steps_per_sec") or t2_m.get("steps_per_sec"),
                "checkpoints": ckpts,
                "has_metrics": False,
                "has_onnx": True,
                "summary": summary,
            }

    # 2. Local runs/ (merges metrics.jsonl availability with Colab checkpoints!)
    runs_dir = root / "runs"
    if runs_dir.exists():
        for rdir in sorted(runs_dir.iterdir()):
            if not rdir.is_dir():
                continue
            meta = _read_json(rdir / "run_meta.json") or _read_json(rdir / "run_summary.json") or {}
            mfile = rdir / "metrics.jsonl"
            has_metrics = mfile.exists() and mfile.stat().st_size > 0
            metric_count = 0
            last_row: dict[str, Any] = {}
            if has_metrics:
                lines = [ln for ln in mfile.read_text(encoding="utf-8").splitlines() if ln.strip()]
                metric_count = len(lines)
                if lines:
                    try:
                        last_row = json.loads(lines[-1])
                    except Exception:
                        last_row = {}

            existing = by_name.get(rdir.name)
            if existing is not None:
                existing["has_metrics"] = has_metrics
                existing["metric_points"] = metric_count
                existing["local_dir"] = str(rdir.relative_to(root))
                if last_row and existing.get("ep_rew_mean") is None:
                    existing["ep_rew_mean"] = last_row.get("ep_rew_mean")
                if last_row and existing.get("steps_per_sec") is None:
                    existing["steps_per_sec"] = last_row.get("steps_per_sec")
                continue

            if not meta and not has_metrics:
                continue

            by_name[rdir.name] = {
                "run_name": rdir.name,
                "source": "local_run",
                "task": meta.get("skill") or meta.get("task") or meta.get("task_id") or rdir.name,
                "gpu": meta.get("gpu") or meta.get("device") or "local",
                "num_envs": meta.get("num_envs"),
                "max_iterations": meta.get("max_iterations"),
                "total_steps": meta.get("total_steps") or last_row.get("step") or last_row.get("total_timesteps"),
                "wall_seconds": meta.get("wall_seconds") or last_row.get("wall_s"),
                "ep_rew_mean": last_row.get("ep_rew_mean"),
                "policy_std": last_row.get("policy_std"),
                "bc_loss": last_row.get("bc_loss") or last_row.get("expert_bc_loss"),
                "steps_per_sec": meta.get("steps_per_sec") or last_row.get("steps_per_sec"),
                "checkpoints": sorted(p.name for p in rdir.glob("*.pt")) + sorted(p.name for p in rdir.glob("*.zip")),
                "has_metrics": has_metrics,
                "metric_points": metric_count,
                "has_onnx": any(rdir.glob("*.onnx")),
                "local_dir": str(rdir.relative_to(root)),
                "summary": meta,
            }

    return sorted(by_name.values(), key=lambda x: (x["source"] != "colab_checkpoint", x["run_name"]))


def load_run_metrics(run_name: str, repo_root: Path | None = None, max_points: int = 400) -> list[dict[str, Any]]:
    """Read and optionally downsample metrics.jsonl for smooth chart rendering."""
    root = repo_root or REPO_ROOT
    safe = Path(run_name).name
    candidates = [
        root / "runs" / safe / "metrics.jsonl",
        root / "policies" / "custom" / "checkpoints" / safe / "metrics.jsonl",
    ]
    mfile = next((c for c in candidates if c.exists()), None)
    if mfile is None:
        return []
    rows: list[dict[str, Any]] = []
    for line in mfile.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    if len(rows) > max_points:
        stride = max(1, len(rows) // max_points)
        sampled = rows[::stride]
        if sampled[-1] is not rows[-1]:
            sampled.append(rows[-1])
        return sampled
    return rows


def hardware_readiness_snapshot(repo_root: Path | None = None) -> dict[str, Any]:
    """Check local robotd sockets, upstream duck-sim presence, and deployable Schema-2 bundles."""
    root = repo_root or REPO_ROOT
    catalog = build_policy_catalog(root)
    custom_bundles = [c for c in catalog if c["group"] == "custom"]
    return {
        "robotd_socket": {
            "path": str(DEFAULT_ROBOTD_SOCK),
            "connected": DEFAULT_ROBOTD_SOCK.exists(),
        },
        "duck_sim_socket": {
            "path": str(DEFAULT_SIM_SOCK),
            "connected": DEFAULT_SIM_SOCK.exists(),
        },
        "custom_bundles_ready": len(custom_bundles),
        "s0_ready": any(c["is_s0"] for c in custom_bundles),
        "s0_refs_present": (root / "data" / "s0_references.npz").exists(),
        "rollback_cmd": "ssh microduck@microduck.local 'sudo robotctl policy reset walk'",
        "duck_sim_cmd": "uv run margot duck health",
    }
