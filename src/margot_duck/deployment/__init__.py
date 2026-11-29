"""Deployment pipeline: baked-normalizer ONNX export, Schema-2 manifest, safety gates, rendering, publishing."""

from margot_duck.deployment.evaluator import EvalReport, evaluate_policy
from margot_duck.deployment.export_onnx import ExportReport, export_sb3_to_onnx
from margot_duck.deployment.manifest import (
    ManifestError,
    OnnxCheckResult,
    build_manifest,
    validate_manifest,
    validate_onnx_policy,
)
from margot_duck.deployment.publisher import PublishResult, package_and_publish
from margot_duck.deployment.renderer import RenderResult, render_policy_rollout

__all__ = [
    "EvalReport",
    "ExportReport",
    "ManifestError",
    "OnnxCheckResult",
    "PublishResult",
    "RenderResult",
    "build_manifest",
    "evaluate_policy",
    "export_sb3_to_onnx",
    "package_and_publish",
    "render_policy_rollout",
    "validate_manifest",
    "validate_onnx_policy",
]
