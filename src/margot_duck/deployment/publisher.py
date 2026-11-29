"""Package & publish MicroDuck policy bundles to disk or Hugging Face Hub.

Produces a complete, self-contained bundle matching `pollen-robotics/microduck`:
  bundle/
    policy.onnx         # 61D->14D with observation normalizer baked in
    manifest.json       # Official Schema-2 manifest validated before upload
    eval_report.json    # BAM M6 safety-gate report (if evaluated)
    media/preview.mp4   # Rollout preview (auto-discovered by robotctl policy search)
    README.md           # Model card with exact robotctl install & rollback commands
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from margot_duck.deployment.evaluator import evaluate_policy
from margot_duck.deployment.manifest import (
    POLICY_FILE,
    PREVIEW_FILE,
    build_manifest,
    validate_onnx_policy,
)


@dataclass(frozen=True)
class PublishResult:
    bundle_dir: Path
    manifest_path: Path
    readme_path: Path
    hub_url: str | None


def _render_model_card(
    *,
    name: str,
    repo_id: str | None,
    manifest: dict,
    eval_summary: dict | None,
) -> str:
    target = repo_id or f"<hf-user>/microduck-{name}"
    kind = manifest["kind"]
    slot = manifest.get("slot")

    if slot:
        install_cmd = f"sudo robotctl policy load {slot} {target}"
        reset_cmd = f"sudo robotctl policy reset {slot}"
    elif kind == "episodic":
        install_cmd = f"sudo robotctl policy add {name} {target}"
        reset_cmd = f"sudo robotctl policy remove {name}"
    else:
        install_cmd = f"sudo robotctl policy add {name} {target} --hold"
        reset_cmd = f"sudo robotctl policy remove {name}"

    eval_block = ""
    if eval_summary:
        eval_block = (
            "\n## Evaluation (BAM M6 XL330)\n\n"
            f"- **Verdict**: `{eval_summary.get('verdict', 'N/A')}`\n"
            f"- **Survival rate**: `{eval_summary.get('survival_rate', 'N/A')}`\n"
            f"- **Peak torque**: `{eval_summary.get('max_torque_nm', 'N/A')} Nm`\n"
            f"- **Peak impact |a_z|**: `{eval_summary.get('max_impact_az', 'N/A')} m/s²`\n"
            f"- **p95 CPU latency**: `{eval_summary.get('p95_inference_ms', 'N/A')} ms`\n"
        )

    return f"""---
tags:
  - microduck
  - pollen-robotics
  - reinforcement-learning
  - onnx
license: apache-2.0
---

# MicroDuck Policy: `{name}`

{manifest["description"]}

## Install on a real MicroDuck

```bash
# Install from Hugging Face Hub
{install_cmd}

# Monitor live telemetry & safety
robotctl monitor

# Roll back anytime
{reset_cmd}
```

## Contract

- **Schema version**: `{manifest["schema_version"]}`
- **Observation dim**: `{manifest["obs_len"]}` (61D shared hot-swap layout, normalizer baked in)
- **Action dim**: `{manifest["action_len"]}` (14 XL330 servos @ 50 Hz)
- **Kind**: `{kind}` (`entry_pose: {manifest.get("entry_pose", "standing")}`)
{eval_block}
"""


def package_and_publish(
    onnx_path: Path,
    bundle_dir: Path,
    *,
    name: str,
    kind: str,
    description: str,
    duration_s: float | None = None,
    unwind_s: float | None = None,
    chain: bool = False,
    entry_pose: str = "standing",
    slot: str | None = None,
    preview_mp4: Path | None = None,
    run_eval: bool = True,
    repo_id: str | None = None,
    push: bool = False,
    private: bool = True,
) -> PublishResult:
    """Validate, package, and optionally upload a Schema-2 MicroDuck policy bundle."""
    onnx_path = Path(onnx_path)
    check = validate_onnx_policy(onnx_path)
    if not check.passed:
        raise ValueError(f"ONNX gate failed for {onnx_path}: {'; '.join(check.errors)}")

    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    dst_onnx = bundle_dir / POLICY_FILE
    if onnx_path.resolve() != dst_onnx.resolve():
        shutil.copy2(onnx_path, dst_onnx)

    eval_summary: dict | None = None
    if run_eval:
        report = evaluate_policy(
            dst_onnx, suite="quick", out_json=bundle_dir / "eval_report.json"
        )
        eval_summary = {"verdict": report.verdict, **report.summary}

    if preview_mp4 is not None and Path(preview_mp4).exists():
        dst_preview = bundle_dir / PREVIEW_FILE
        dst_preview.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(preview_mp4, dst_preview)

    manifest = build_manifest(
        name=name,
        kind=kind,
        description=description,
        duration_s=duration_s,
        unwind_s=unwind_s,
        chain=chain,
        entry_pose=entry_pose,
        slot=slot,
        model_api=check.model_api,
        training={"source_file": onnx_path.name},
        eval_summary=eval_summary,
    )
    manifest_path = bundle_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    readme_path = bundle_dir / "README.md"
    readme_path.write_text(
        _render_model_card(
            name=name,
            repo_id=repo_id,
            manifest=manifest,
            eval_summary=eval_summary,
        )
    )

    hub_url: str | None = None
    if push:
        if not repo_id:
            raise ValueError("repo_id (e.g. 'username/microduck-my-skill') is required when push=True")
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(
            folder_path=str(bundle_dir),
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Publish MicroDuck policy '{name}' (schema 2)",
        )
        hub_url = f"https://huggingface.co/{repo_id}"

    return PublishResult(
        bundle_dir=bundle_dir,
        manifest_path=manifest_path,
        readme_path=readme_path,
        hub_url=hub_url,
    )
