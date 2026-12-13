"""Fleet Hugging Face Hub publisher for all hardware-ready Schema-2 MicroDuck bundles.

Validates every passing `61D -> 14D` bundle under `policies/custom/` against
upstream `robotd 0.24.2` Schema-2 manifest rules (`validate_manifest`) and ONNX
contract gates (`validate_onnx_policy`), ensures each bundle has a Policy
Playground-compatible `README.md` and `media/preview.mp4`, and pushes all ready
repos (`<hf_user>/microduck-<name>`) in one idempotent pass when `push=True`.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from margot_duck.contract import REPO_ROOT
from margot_duck.deployment.manifest import (
    ManifestError,
    validate_manifest,
    validate_onnx_policy,
)
from margot_duck.deployment.publisher import _render_model_card


@dataclass
class FleetBundlePlan:
    name: str
    bundle_dir: str
    repo_id: str
    slot: str
    kind: str
    encoding: str
    has_preview_mp4: bool
    manifest_ok: bool
    onnx_ok: bool
    ready: bool
    pushed: bool = False
    hub_url: str | None = None
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FleetPublishReport:
    hf_user: str
    dry_run: bool
    total_candidates: int
    ready_count: int
    pushed_count: int
    plans: list[FleetBundlePlan]

    def to_dict(self) -> dict[str, Any]:
        return {
            "hf_user": self.hf_user,
            "dry_run": self.dry_run,
            "total_candidates": self.total_candidates,
            "ready_count": self.ready_count,
            "pushed_count": self.pushed_count,
            "plans": [p.to_dict() for p in self.plans],
        }


def publish_fleet(
    *,
    hf_user: str = "radfordben",
    policies_dir: Path | None = None,
    push: bool = False,
    public: bool = True,
    token: str | None = None,
    only: set[str] | None = None,
) -> FleetPublishReport:
    """Validate and optionally push all passing 61D->14D MicroDuck bundles to Hugging Face Hub."""
    root = policies_dir or (REPO_ROOT / "policies" / "custom")
    plans: list[FleetBundlePlan] = []
    pushed_count = 0

    api = None
    if push:
        resolved_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        if not resolved_token:
            raise RuntimeError(
                "Hugging Face write token required for --push (set HF_TOKEN or pass --token)"
            )
        from huggingface_hub import HfApi

        api = HfApi(token=resolved_token)

    if root.exists():
        for bdir in sorted(p for p in root.iterdir() if p.is_dir() and p.name != "checkpoints"):
            if only is not None and bdir.name not in only:
                continue
            onnx_path = bdir / "policy.onnx"
            manifest_path = bdir / "manifest.json"
            if not onnx_path.exists() or not manifest_path.exists():
                continue

            issues: list[str] = []
            manifest: dict[str, Any] = {}
            manifest_ok = False
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                validate_manifest(manifest)
                manifest_ok = True
            except (ManifestError, Exception) as exc:
                issues.append(f"Manifest invalid: {exc}")

            verdict = str((manifest.get("eval") or {}).get("verdict", "UNKNOWN"))
            if verdict != "PASS":
                issues.append(f"BAM M6 verdict is {verdict} (skipping)")

            check = validate_onnx_policy(onnx_path, benchmark_iters=5)
            if not check.passed:
                issues.extend(check.errors)

            preview_ok = (bdir / "media" / "preview.mp4").exists()
            if not preview_ok:
                issues.append("Missing media/preview.mp4")

            repo_id = f"{hf_user}/microduck-{bdir.name}"
            ready = bool(manifest_ok and check.passed and verdict == "PASS" and preview_ok)
            plan = FleetBundlePlan(
                name=bdir.name,
                bundle_dir=str(bdir.relative_to(REPO_ROOT)),
                repo_id=repo_id,
                slot=str(manifest.get("slot") or "walk"),
                kind=str(manifest.get("kind") or "episodic"),
                encoding=str((manifest.get("command") or {}).get("encoding", "constant")),
                has_preview_mp4=preview_ok,
                manifest_ok=manifest_ok,
                onnx_ok=check.passed,
                ready=ready,
                issues=issues,
            )

            if ready and api is not None:
                readme_path = bdir / "README.md"
                if not readme_path.exists():
                    readme_path.write_text(_render_model_card(manifest, repo_id), encoding="utf-8")
                api.create_repo(repo_id=repo_id, repo_type="model", private=not public, exist_ok=True)
                api.upload_folder(
                    repo_id=repo_id,
                    repo_type="model",
                    folder_path=str(bdir),
                    commit_message=f"Publish MicroDuck Schema-2 policy: {bdir.name}",
                )
                plan.pushed = True
                plan.hub_url = f"https://huggingface.co/{repo_id}"
                pushed_count += 1

            plans.append(plan)

    return FleetPublishReport(
        hf_user=hf_user,
        dry_run=not push,
        total_candidates=len(plans),
        ready_count=sum(1 for p in plans if p.ready),
        pushed_count=pushed_count,
        plans=plans,
    )
