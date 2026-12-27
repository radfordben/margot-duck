"""Gemini Robotics ER 2 visual spatial reasoning and tool-calling director for MargotDuck.

Implements the official Google GenAI Interactions API contract for:
  - `gemini-robotics-er-2-preview` (spatial pointing, scene understanding, multi-step orchestration)
  - `gemini-robotics-er-2-streaming-preview` (Live API bidirectional camera + voice model constant)

Design invariants:
  - Zero mandatory heavy SDK dependency: uses stdlib `urllib.request` with a pluggable
    `transport` hook for deterministic offline unit tests.
  - Never blocks the 50 Hz physics loop: `decide_autonomous` always delegates to `RuleBasedDirector`.
  - Every velocity and head command produced from ER 2 spatial points or tool calls is clamped
    through `clamp_twist`, `HEAD_CMD_FULL_RANGES`, and the VL53L5CX cliff guard.
  - Surfaces an explicit diagnostic when Google returns HTTP 403 for an unrestricted API key.
"""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np

from margot_duck.companion.brain import RuleBasedDirector
from margot_duck.companion.state import (
    CompanionDirective,
    CompanionVitals,
    PerceptionFrame,
    QuackStyle,
    clamp_twist,
)
from margot_duck.contract import HEAD_CMD_FULL_RANGES
from margot_duck.s0.contract import EMOTION_NAMES

GEMINI_ER2_MODEL = "gemini-robotics-er-2-preview"
GEMINI_ER2_STREAMING_MODEL = "gemini-robotics-er-2-streaming-preview"
GEMINI_INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"

ThinkingLevel = Literal["low", "medium", "high"]
JsonTransport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]

_VALID_QUACKS: frozenset[str] = frozenset({"happy", "curious", "alarm", "proud", "sleepy", "playful"})
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

# Bounded MicroDuck tool declarations exposed to Gemini Robotics ER 2 multi-step orchestration.
MICRODUCK_ER2_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "set_velocity",
        "description": (
            "Walk or turn the MicroDuck within safe hardware velocity limits. "
            "Forward vx is automatically zeroed if the bottom-row ToF cliff guard is active."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "vx": {"type": "number", "description": "Forward velocity in m/s (-0.4 to 0.4)."},
                "vy": {"type": "number", "description": "Lateral velocity in m/s (-0.3 to 0.3)."},
                "vyaw": {"type": "number", "description": "Yaw turn rate in rad/s (-1.0 to 1.0)."},
            },
            "required": ["vx", "vy", "vyaw"],
        },
    },
    {
        "type": "function",
        "name": "set_head_pose",
        "description": "Aim the MicroDuck 4-DOF neck and head in radians relative to neutral pose.",
        "parameters": {
            "type": "object",
            "properties": {
                "neck_pitch": {"type": "number", "description": "Neck pitch delta rad (-0.35 to 0.35)."},
                "head_pitch": {"type": "number", "description": "Head pitch delta rad (-0.45 to 0.45)."},
                "head_yaw": {"type": "number", "description": "Head yaw delta rad (-0.60 to 0.60, +left)."},
                "head_roll": {"type": "number", "description": "Head roll delta rad (-0.30 to 0.30)."},
            },
            "required": ["neck_pitch", "head_pitch", "head_yaw", "head_roll"],
        },
    },
    {
        "type": "function",
        "name": "do_skill",
        "description": "Trigger one of the MicroDuck's trained ONNX skill bundles for a bounded duration.",
        "parameters": {
            "type": "object",
            "properties": {
                "skill_name": {"type": "string", "description": "Installed skill bundle name (e.g. bow-colab)."},
                "duration_s": {"type": "number", "description": "Skill duration in seconds (1.0 to 10.0)."},
            },
            "required": ["skill_name"],
        },
    },
    {
        "type": "function",
        "name": "set_emotion",
        "description": "Switch the Margot S0 student to one of the 21 expressive emotions.",
        "parameters": {
            "type": "object",
            "properties": {
                "emotion": {"type": "string", "enum": list(EMOTION_NAMES)},
            },
            "required": ["emotion"],
        },
    },
    {
        "type": "function",
        "name": "speak_quack",
        "description": "Synthesize a MicroDuck quack sound and return a short companion reply.",
        "parameters": {
            "type": "object",
            "properties": {
                "style": {"type": "string", "enum": sorted(_VALID_QUACKS)},
                "speech_reply": {"type": "string", "description": "One short sentence from Margot."},
            },
            "required": ["style", "speech_reply"],
        },
    },
    {
        "type": "function",
        "name": "stop",
        "description": "Immediately halt locomotion and return to a calm standing posture.",
        "parameters": {"type": "object", "properties": {}},
    },
]


class GeminiER2Error(RuntimeError):
    """Raised when a Gemini Robotics ER 2 Interactions API call fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class SpatialPoint:
    """Normalized [y, x] image coordinate returned by Gemini Robotics ER 2 (0..1000, top-left origin)."""

    y: float
    x: float
    label: str = "target"

    def to_dict(self) -> dict[str, Any]:
        return {"point": [round(self.y, 1), round(self.x, 1)], "label": self.label}


@dataclass(frozen=True)
class ToolCallRecord:
    """Single bounded tool call executed during an ER 2 orchestration loop."""

    step: int
    call_id: str
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


@dataclass(frozen=True)
class OrchestrationResult:
    """Audit trail of a bounded Gemini Robotics ER 2 multi-step orchestration run."""

    completed: bool
    steps_executed: int
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    final_text: str = ""
    interaction_ids: list[str] = field(default_factory=list)
    stopped_reason: Literal["model_finished", "max_steps_reached", "no_output"] = "model_finished"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def clamp_head_pose(
    neck_pitch: float,
    head_pitch: float,
    head_yaw: float,
    head_roll: float,
) -> tuple[float, float, float, float]:
    """Clamp 4-DOF head commands strictly inside MicroDuck's trained HEAD_CMD_FULL_RANGES."""
    vals = (neck_pitch, head_pitch, head_yaw, head_roll)
    clamped = [
        float(np.clip(val, lo, hi))
        for val, (lo, hi) in zip(vals, HEAD_CMD_FULL_RANGES, strict=True)
    ]
    return (clamped[0], clamped[1], clamped[2], clamped[3])


def point_to_head_and_twist(
    point: SpatialPoint,
    *,
    approach: bool = False,
    cliff_blocked: bool = False,
    nearest_obstacle_m: float = 4.0,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float]]:
    """Map an ER 2 normalized [y, x] point (0..1000) to safe MicroDuck head pose and body twist.

    Coordinates use Gemini ER 2's top-left origin:
      - x = 0 (left edge) .. 500 (center) .. 1000 (right edge)
      - y = 0 (top edge)  .. 500 (center) .. 1000 (bottom edge)
    """
    x_clamped = float(np.clip(point.x, 0.0, 1000.0))
    y_clamped = float(np.clip(point.y, 0.0, 1000.0))
    err_x = (x_clamped - 500.0) / 500.0  # -1 left .. +1 right
    err_y = (y_clamped - 500.0) / 500.0  # -1 up   .. +1 down

    # Positive head_yaw turns MicroDuck's beak left; positive head_pitch/neck_pitch tilts down.
    head_pose = clamp_head_pose(
        neck_pitch=0.18 * err_y,
        head_pitch=0.35 * err_y,
        head_yaw=-0.55 * err_x,
        head_roll=0.0,
    )

    if not approach or cliff_blocked:
        return head_pose, (0.0, 0.0, 0.0)

    vyaw = -0.65 * err_x
    if nearest_obstacle_m < 0.34:
        vx = 0.0
    else:
        vx = 0.22 * max(0.0, 1.0 - abs(err_x))

    return head_pose, clamp_twist(vx, 0.0, vyaw)


def strip_json_fence(text: str) -> str:
    """Remove leading/trailing Markdown code fences from a model JSON response."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    return cleaned


def parse_spatial_points(text: str) -> list[SpatialPoint]:
    """Parse Gemini Robotics ER 2 `[{\"point\": [y, x], \"label\": \"...\"}]` JSON output."""
    cleaned = strip_json_fence(text)
    if not cleaned:
        return []
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
        if not match:
            return []
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []

    if isinstance(parsed, dict):
        items = parsed.get("points", [parsed])
    elif isinstance(parsed, list):
        items = parsed
    else:
        return []

    points: list[SpatialPoint] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        pt = item.get("point")
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            continue
        try:
            y_val = float(np.clip(float(pt[0]), 0.0, 1000.0))
            x_val = float(np.clip(float(pt[1]), 0.0, 1000.0))
        except (TypeError, ValueError):
            continue
        label = str(item.get("label", "target")).strip() or "target"
        points.append(SpatialPoint(y=y_val, x=x_val, label=label))
    return points


def _default_urllib_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            detail = str(exc)
        if exc.code == 403:
            raise GeminiER2Error(
                "Gemini Robotics ER 2 returned HTTP 403 Forbidden. "
                "Unrestricted API keys or keys without ER 2 preview access are rejected by this endpoint; "
                "use a scoped Gemini API key with Robotics ER 2 enabled in Google AI Studio. "
                f"Server detail: {detail}",
                status_code=403,
            ) from exc
        raise GeminiER2Error(
            f"Gemini Robotics ER 2 HTTP {exc.code}: {detail}",
            status_code=exc.code,
        ) from exc
    except urllib.error.URLError as exc:
        raise GeminiER2Error(f"Gemini Robotics ER 2 network error: {exc.reason}") from exc


def _extract_outputs(response: dict[str, Any]) -> tuple[str, list[dict[str, Any]], str | None]:
    """Extract text, function calls, and interaction id from an Interactions API JSON response."""
    interaction_id = response.get("id")
    if interaction_id is not None:
        interaction_id = str(interaction_id)

    texts: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    outputs = response.get("outputs")
    if isinstance(outputs, list):
        for item in outputs:
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type", "")).lower()
            if item_type == "text" and isinstance(item.get("text"), str):
                texts.append(item["text"])
            elif item_type in ("function_call", "tool_call"):
                args = item.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                tool_calls.append(
                    {
                        "id": str(item.get("id") or item.get("call_id") or f"call_{len(tool_calls)}"),
                        "name": str(item.get("name", "")),
                        "arguments": args if isinstance(args, dict) else {},
                    }
                )
    elif isinstance(response.get("candidates"), list):
        # Fallback for generateContent-shaped payloads in mocks or proxies
        for cand in response["candidates"]:
            parts = cand.get("content", {}).get("parts", [])
            for part in parts:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    texts.append(part["text"])
                elif isinstance(part, dict) and isinstance(part.get("functionCall"), dict):
                    fc = part["functionCall"]
                    tool_calls.append(
                        {
                            "id": str(fc.get("id") or f"call_{len(tool_calls)}"),
                            "name": str(fc.get("name", "")),
                            "arguments": fc.get("args", {}) if isinstance(fc.get("args"), dict) else {},
                        }
                    )

    return "\n".join(t for t in texts if t).strip(), tool_calls, interaction_id


class GeminiER2Client:
    """Lightweight Interactions API client for `gemini-robotics-er-2-preview`."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = GEMINI_ER2_MODEL,
        streaming_model: str = GEMINI_ER2_STREAMING_MODEL,
        interactions_url: str = GEMINI_INTERACTIONS_URL,
        timeout_s: float = 30.0,
        thinking_level: ThinkingLevel = "low",
        transport: JsonTransport | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        self.model = model
        self.streaming_model = streaming_model
        self.interactions_url = interactions_url
        self.timeout_s = float(timeout_s)
        self.thinking_level: ThinkingLevel = thinking_level
        self._transport: JsonTransport = transport or _default_urllib_transport

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def create_interaction(
        self,
        input_payload: Any,
        *,
        tools: list[dict[str, Any]] | None = None,
        previous_interaction_id: str | None = None,
        thinking_level: ThinkingLevel | None = None,
        system_instruction: str | None = None,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise GeminiER2Error(
                "GEMINI_API_KEY is not set. Export GEMINI_API_KEY or pass api_key explicitly."
            )
        payload: dict[str, Any] = {
            "model": self.model,
            "input": input_payload,
            "generation_config": {
                "thinking_level": thinking_level or self.thinking_level,
            },
        }
        if tools:
            payload["tools"] = tools
        if previous_interaction_id:
            payload["previous_interaction_id"] = previous_interaction_id
        if system_instruction:
            payload["system_instruction"] = system_instruction

        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        return self._transport(self.interactions_url, headers, payload, self.timeout_s)

    def point_objects(
        self,
        image_bytes: bytes,
        prompt: str,
        *,
        mime_type: str = "image/jpeg",
        thinking_level: ThinkingLevel | None = None,
    ) -> list[SpatialPoint]:
        """Ask Gemini Robotics ER 2 to point to objects in an image in `[y, x]` 0..1000 coordinates."""
        encoded = base64.b64encode(image_bytes).decode("ascii")
        pointing_prompt = (
            f"Point to {prompt}. "
            'Return ONLY a JSON array formatted as [{"point": [y, x], "label": "name"}] '
            "with y and x normalized to 0-1000 from top-left."
        )
        parts = [
            {"type": "image", "data": encoded, "mime_type": mime_type},
            {"type": "text", "text": pointing_prompt},
        ]
        response = self.create_interaction(parts, thinking_level=thinking_level)
        text, _calls, _iid = _extract_outputs(response)
        return parse_spatial_points(text)

    def analyze_media_json(
        self,
        media_bytes: bytes,
        prompt: str,
        *,
        mime_type: str = "video/mp4",
        thinking_level: ThinkingLevel | None = None,
    ) -> dict[str, Any]:
        """Run Gemini Robotics ER 2 video or image QA and parse a JSON object response."""
        encoded = base64.b64encode(media_bytes).decode("ascii")
        part_type = "video" if mime_type.startswith("video/") else "image"
        parts = [
            {"type": part_type, "data": encoded, "mime_type": mime_type},
            {"type": "text", "text": prompt},
        ]
        response = self.create_interaction(parts, thinking_level=thinking_level or "medium")
        text, _calls, _iid = _extract_outputs(response)
        cleaned = strip_json_fence(text)
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group(0))
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    pass
        raise GeminiER2Error(f"Expected JSON object from Gemini Robotics ER 2, got: {text[:240]!r}")

    def orchestrate_task(
        self,
        instruction: str,
        *,
        tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
        image_bytes: bytes | None = None,
        mime_type: str = "image/jpeg",
        tools: list[dict[str, Any]] | None = None,
        max_steps: int = 6,
        thinking_level: ThinkingLevel | None = None,
        system_instruction: str | None = None,
    ) -> OrchestrationResult:
        """Execute a strictly bounded multi-step Interactions API tool-calling loop."""
        capped_steps = max(1, int(max_steps))
        tool_defs = tools if tools is not None else MICRODUCK_ER2_TOOLS

        initial_parts: list[dict[str, Any]] = []
        if image_bytes is not None:
            initial_parts.append(
                {
                    "type": "image",
                    "data": base64.b64encode(image_bytes).decode("ascii"),
                    "mime_type": mime_type,
                }
            )
        initial_parts.append({"type": "text", "text": instruction})

        current_input: Any = initial_parts
        prev_id: str | None = None
        interaction_ids: list[str] = []
        records: list[ToolCallRecord] = []
        final_text = ""

        for step_idx in range(1, capped_steps + 1):
            resp = self.create_interaction(
                current_input,
                tools=tool_defs,
                previous_interaction_id=prev_id,
                thinking_level=thinking_level,
                system_instruction=system_instruction if step_idx == 1 else None,
            )
            text, calls, iid = _extract_outputs(resp)
            if iid:
                interaction_ids.append(iid)
                prev_id = iid
            if text:
                final_text = text
            if not calls:
                return OrchestrationResult(
                    completed=True,
                    steps_executed=step_idx,
                    tool_calls=records,
                    final_text=final_text,
                    interaction_ids=interaction_ids,
                    stopped_reason="model_finished" if (text or records) else "no_output",
                )

            result_parts: list[dict[str, Any]] = []
            for call in calls:
                name = call["name"]
                args = call["arguments"]
                call_id = call["id"]
                outcome = tool_executor(name, args)
                records.append(
                    ToolCallRecord(
                        step=step_idx,
                        call_id=call_id,
                        name=name,
                        arguments=args,
                        result=outcome,
                    )
                )
                result_parts.append(
                    {
                        "type": "function_result",
                        "call_id": call_id,
                        "name": name,
                        "result": outcome,
                    }
                )
            current_input = result_parts

        return OrchestrationResult(
            completed=False,
            steps_executed=capped_steps,
            tool_calls=records,
            final_text=final_text,
            interaction_ids=interaction_ids,
            stopped_reason="max_steps_reached",
        )


class GeminiER2Director:
    """CompanionDirector backed by Gemini Robotics ER 2 with RuleBasedDirector safety fallback."""

    def __init__(
        self,
        *,
        client: GeminiER2Client | None = None,
        fallback: RuleBasedDirector | None = None,
        api_key: str | None = None,
        model: str = GEMINI_ER2_MODEL,
        streaming_model: str = GEMINI_ER2_STREAMING_MODEL,
        max_orchestration_steps: int = 4,
    ) -> None:
        self.fallback = fallback or RuleBasedDirector()
        self.client = client or GeminiER2Client(
            api_key=api_key,
            model=model,
            streaming_model=streaming_model,
        )
        self.max_orchestration_steps = max(1, int(max_orchestration_steps))

    @property
    def enabled(self) -> bool:
        return self.client.enabled

    def configure(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        streaming_model: str | None = None,
        enabled: bool | None = None,
    ) -> dict[str, Any]:
        if api_key is not None:
            self.client.api_key = api_key.strip()
        if model is not None and model.strip():
            self.client.model = model.strip()
        if streaming_model is not None and streaming_model.strip():
            self.client.streaming_model = streaming_model.strip()
        if enabled is False:
            self.client.api_key = ""
        return self.config_summary()

    def config_summary(self) -> dict[str, Any]:
        return {
            "provider": "gemini_er2",
            "enabled": self.enabled,
            "base_url": self.client.interactions_url,
            "model": self.client.model,
            "streaming_model": self.client.streaming_model,
            "has_api_key": bool(self.client.api_key),
            "is_local": False,
        }

    def decide_autonomous(
        self,
        perception: PerceptionFrame,
        vitals: CompanionVitals,
    ) -> CompanionDirective:
        # Keep the high-rate autonomous loop local and non-blocking.
        return self.fallback.decide_autonomous(perception, vitals)

    def execute_tool_call(
        self,
        name: str,
        args: dict[str, Any],
        *,
        perception: PerceptionFrame,
        available_tricks: list[str],
    ) -> tuple[dict[str, Any], CompanionDirective | None]:
        """Validate and safety-clamp a single Gemini Robotics ER 2 tool invocation."""
        if name == "stop":
            directive = CompanionDirective(
                emotion="calm",
                twist=(0.0, 0.0, 0.0),
                trick="s0-colab" if "s0-colab" in available_tricks else None,
                quack="curious",
                speech_reply="Holding still.",
                reason="Gemini ER 2 tool call: stop",
                goal="hold",
                source="llm",
            )
            return {"status": "ok", "clamped_twist": [0.0, 0.0, 0.0]}, directive

        if name == "set_velocity":
            raw_vx = float(args.get("vx", 0.0))
            raw_vy = float(args.get("vy", 0.0))
            raw_vyaw = float(args.get("vyaw", 0.0))
            if perception.cliff_detected and raw_vx > 0.0:
                raw_vx = 0.0
            twist = clamp_twist(raw_vx, raw_vy, raw_vyaw)
            directive = CompanionDirective(
                emotion="alert" if perception.cliff_detected else "curious",
                twist=twist,
                reason=(
                    f"Gemini ER 2 set_velocity -> {twist}"
                    + (" (cliff guard clamped vx=0)" if perception.cliff_detected else "")
                ),
                goal="avoid_cliff" if perception.cliff_detected else "walk",
                source="llm",
            )
            return {
                "status": "ok",
                "clamped_twist": list(twist),
                "cliff_blocked": perception.cliff_detected,
            }, directive

        if name == "set_head_pose":
            head = clamp_head_pose(
                float(args.get("neck_pitch", 0.0)),
                float(args.get("head_pitch", 0.0)),
                float(args.get("head_yaw", 0.0)),
                float(args.get("head_roll", 0.0)),
            )
            directive = CompanionDirective(
                head_look=head,
                reason=f"Gemini ER 2 set_head_pose -> {head}",
                goal="look",
                source="llm",
            )
            return {"status": "ok", "clamped_head_pose": list(head)}, directive

        if name == "do_skill":
            skill_name = str(args.get("skill_name", "")).strip()
            dur_s = float(np.clip(float(args.get("duration_s", 4.5)), 1.0, 10.0))
            if skill_name not in available_tricks:
                return {
                    "status": "rejected",
                    "error": f"Unknown skill '{skill_name}'",
                    "available_skills": list(available_tricks),
                }, None
            directive = CompanionDirective(
                emotion="excited",
                twist=(0.0, 0.0, 0.0),
                trick=skill_name,
                trick_duration_s=dur_s,
                quack="playful",
                speech_reply=f"Running {skill_name}.",
                reason=f"Gemini ER 2 do_skill -> {skill_name} ({dur_s:.1f}s)",
                goal=f"trick:{skill_name}",
                source="llm",
            )
            return {"status": "ok", "skill_name": skill_name, "duration_s": dur_s}, directive

        if name == "set_emotion":
            emo = str(args.get("emotion", "curious")).strip()
            if emo not in EMOTION_NAMES:
                return {"status": "rejected", "error": f"Unknown emotion '{emo}'"}, None
            directive = CompanionDirective(
                emotion=emo,
                reason=f"Gemini ER 2 set_emotion -> {emo}",
                goal=f"emote:{emo}",
                source="llm",
            )
            return {"status": "ok", "emotion": emo}, directive

        if name == "speak_quack":
            style = str(args.get("style", "curious")).strip()
            if style not in _VALID_QUACKS:
                style = "curious"
            reply = str(args.get("speech_reply", "Quack!")).strip()[:200]
            quack_style: QuackStyle = style  # type: ignore[assignment]
            directive = CompanionDirective(
                quack=quack_style,
                speech_reply=reply,
                reason=f"Gemini ER 2 speak_quack ({style})",
                goal="social",
                source="llm",
            )
            return {"status": "ok", "style": style}, directive

        return {"status": "rejected", "error": f"Unknown tool '{name}'"}, None

    def point_and_direct(
        self,
        image_bytes: bytes,
        target_prompt: str,
        perception: PerceptionFrame,
        *,
        approach: bool = False,
        mime_type: str = "image/jpeg",
    ) -> tuple[list[SpatialPoint], CompanionDirective]:
        """Point to an object in an image and convert the primary point to a clamped directive."""
        points = self.client.point_objects(image_bytes, target_prompt, mime_type=mime_type)
        if not points:
            return [], CompanionDirective(
                emotion="confused",
                twist=(0.0, 0.0, 0.0),
                quack="curious",
                speech_reply=f"I could not spot {target_prompt} in that frame.",
                reason=f"Gemini ER 2 found no spatial points for {target_prompt!r}",
                goal="idle",
                source="llm",
            )

        primary = points[0]
        head_pose, twist = point_to_head_and_twist(
            primary,
            approach=approach,
            cliff_blocked=perception.cliff_detected,
            nearest_obstacle_m=perception.nearest_obstacle_m,
        )
        if perception.cliff_detected and approach:
            reply = f"I see {primary.label}, but stopping for the edge ahead."
            emo = "alert"
            goal = "avoid_cliff"
        elif approach:
            reply = f"Spotted {primary.label} and moving toward it."
            emo = "curious"
            goal = "approach_visual_target"
        else:
            reply = f"Looking at {primary.label}."
            emo = "curious"
            goal = "look_at_target"

        directive = CompanionDirective(
            emotion=emo,
            twist=twist,
            head_look=head_pose,
            quack="alarm" if perception.cliff_detected and approach else "curious",
            speech_reply=reply,
            reason=(
                f"Gemini ER 2 point [{primary.y:.0f}, {primary.x:.0f}] ({primary.label}) -> "
                f"head={tuple(round(v, 2) for v in head_pose)}, twist={tuple(round(v, 2) for v in twist)}"
            ),
            goal=goal,
            source="llm",
        )
        return points, directive

    def decide_utterance(
        self,
        utterance: str,
        perception: PerceptionFrame,
        vitals: CompanionVitals,
        available_tricks: list[str],
        *,
        image_bytes: bytes | None = None,
        mime_type: str = "image/jpeg",
    ) -> CompanionDirective:
        """Orchestrate a natural-language command with Gemini ER 2 tools, falling back cleanly."""
        if not self.enabled:
            return self.fallback.decide_utterance(utterance, perception, vitals, available_tricks)

        directives: list[CompanionDirective] = []

        def _exec(tool_name: str, tool_args: dict[str, Any]) -> dict[str, Any]:
            result, directive = self.execute_tool_call(
                tool_name,
                tool_args,
                perception=perception,
                available_tricks=available_tricks,
            )
            if directive is not None:
                directives.append(directive)
            return result

        sys_inst = (
            "You are Margot, a small bipedal Pollen Robotics MicroDuck companion. "
            f"Available skills: {', '.join(available_tricks) or 'none'}. "
            f"Current sensors: fallen={perception.fallen}, cliff_detected={perception.cliff_detected}, "
            f"nearest_obstacle_m={perception.nearest_obstacle_m:.2f}, energy={vitals.energy:.2f}. "
            "Use the provided bounded robot tools to fulfill the user's request safely, then reply briefly."
        )
        try:
            res = self.client.orchestrate_task(
                utterance,
                tool_executor=_exec,
                image_bytes=image_bytes,
                mime_type=mime_type,
                max_steps=self.max_orchestration_steps,
                system_instruction=sys_inst,
            )
        except GeminiER2Error:
            return self.fallback.decide_utterance(utterance, perception, vitals, available_tricks)

        if not directives:
            return CompanionDirective(
                emotion="curious",
                twist=(0.0, 0.0, 0.0),
                quack="curious",
                speech_reply=res.final_text or "Quack!",
                reason=f"Gemini ER 2 ({self.client.model}) text response",
                goal="idle",
                source="llm",
            )

        # Merge the sequence of bounded tool directives into one final CompanionDirective.
        merged_emo: str | None = None
        merged_twist: tuple[float, float, float] | None = None
        merged_head: tuple[float, float, float, float] | None = None
        merged_trick: str | None = None
        merged_trick_dur = 5.0
        merged_quack: QuackStyle | None = None
        merged_reply = ""
        merged_goal = "idle"
        reasons: list[str] = []

        for d in directives:
            if d.emotion is not None:
                merged_emo = d.emotion
            if d.twist is not None:
                merged_twist = d.twist
            if d.head_look is not None:
                merged_head = d.head_look
            if d.trick is not None:
                merged_trick = d.trick
                merged_trick_dur = d.trick_duration_s
            if d.quack is not None:
                merged_quack = d.quack
            if d.speech_reply:
                merged_reply = d.speech_reply
            merged_goal = d.goal
            if d.reason:
                reasons.append(d.reason)

        return CompanionDirective(
            emotion=merged_emo or "curious",
            twist=merged_twist,
            head_look=merged_head,
            trick=merged_trick,
            trick_duration_s=merged_trick_dur,
            quack=merged_quack or "curious",
            speech_reply=res.final_text or merged_reply or "Quack!",
            reason=" | ".join(reasons) or f"Gemini ER 2 ({self.client.model})",
            goal=merged_goal,
            source="llm",
        )
