"""Companion decision directors: offline RuleBasedDirector + optional OpenAI-compatible LLMDirector.

Design invariant:
  - Never blocks the 50 Hz physics loop.
  - Works 100% offline with zero API keys via `RuleBasedDirector`.
  - When `OPENAI_API_KEY` (and optional `MARGOT_LLM_BASE_URL` / `MARGOT_LLM_MODEL`) is set,
    `LLMDirector` enriches natural-language chat/voice utterances with structured JSON directives
    and falls back cleanly to `RuleBasedDirector` on timeout or error.
"""

from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from typing import Any, Protocol

import numpy as np

from margot_duck.companion.state import (
    CompanionDirective,
    CompanionVitals,
    PerceptionFrame,
    QuackStyle,
    clamp_twist,
)
from margot_duck.s0.contract import EMOTION_NAMES

# Natural-language synonyms -> canonical Margot S0 emotion name
EMOTION_SYNONYMS: dict[str, str] = {
    "neutral": "neutral",
    "normal": "neutral",
    "reset": "neutral",
    "happy": "happy",
    "joy": "happy",
    "glad": "happy",
    "cheerful": "happy",
    "smile": "happy",
    "excited": "excited",
    "hype": "excited",
    "yay": "excited",
    "celebrate": "excited",
    "party": "excited",
    "curious": "curious",
    "wonder": "curious",
    "hmm": "curious",
    "investigate": "curious",
    "explore": "curious",
    "sad": "sad",
    "sorry": "sad",
    "aww": "sad",
    "down": "sad",
    "cry": "sad",
    "angry": "angry",
    "mad": "angry",
    "furious": "angry",
    "grumpy": "grumpy",
    "annoyed": "grumpy",
    "meh": "grumpy",
    "surprised": "surprised",
    "shocked": "surprised",
    "boo": "surprised",
    "whoa": "surprised",
    "scared": "scared",
    "afraid": "scared",
    "spooked": "scared",
    "shy": "shy",
    "bashful": "shy",
    "blush": "shy",
    "proud": "proud",
    "boss": "proud",
    "hero": "proud",
    "sleepy": "sleepy",
    "nap": "sleepy",
    "bedtime": "sleepy",
    "yawn": "sleepy",
    "tired": "tired",
    "exhausted": "tired",
    "bored": "bored",
    "playful": "playful",
    "silly": "playful",
    "goofy": "playful",
    "dance": "playful",
    "affectionate": "affectionate",
    "love": "affectionate",
    "cuddle": "affectionate",
    "sweet": "affectionate",
    "confused": "confused",
    "huh": "confused",
    "puzzled": "confused",
    "alert": "alert",
    "guard": "alert",
    "watch": "alert",
    "calm": "calm",
    "relax": "calm",
    "chill": "calm",
    "zen": "calm",
    "focused": "focused",
    "focus": "focused",
    "locked in": "focused",
    "nervous": "nervous",
    "anxious": "nervous",
}

# Natural-language keywords -> (bundle_name, duration_s, reply, emotion_after)
TRICK_PATTERNS: list[tuple[tuple[str, ...], str, float, str, str]] = [
    (
        ("roulade", "somersault", "barrel roll", "do a flip", "tumble", "roll over"),
        "roulade-colab",
        5.5,
        "Tucking in for a somersault roulade.",
        "proud",
    ),
    (
        ("kick left", "left kick", "left foot", "southpaw"),
        "kick-left-colab",
        4.0,
        "Lining up a left-foot soccer kick.",
        "excited",
    ),
    (
        ("kick", "soccer", "punt", "football"),
        "kick-right-colab",
        4.5,
        "Lining up a right-foot kick.",
        "excited",
    ),
    (
        ("pick up", "ground pick", "grab", "forage", "peck"),
        "ground-pick-colab",
        4.5,
        "Dipping down to inspect the floor.",
        "curious",
    ),
    (
        ("sneak", "stealth", "creep", "tiptoe", "low crouch"),
        "sneak-colab",
        5.5,
        "Dropping into a sneaky crouch waddle.",
        "focused",
    ),
    (
        ("sit down", "take a seat", "sit", "crouch"),
        "sit-stand-colab",
        6.0,
        "Settling into a gentle sit.",
        "calm",
    ),
    (
        ("one leg", "flamingo", "balance trick"),
        "one-leg-colab",
        6.0,
        "Holding a flamingo one-leg balance.",
        "proud",
    ),
    (
        ("hop", "jump", "bounce", "boing"),
        "hop-colab",
        5.0,
        "Popping a few bouncy two-foot hops.",
        "playful",
    ),
    (
        ("spin", "pirouette", "twirl", "360"),
        "spin-colab",
        5.0,
        "Spinning a full 360-degree duck pirouette.",
        "excited",
    ),
    (
        ("waddle dance", "happy dance", "celebration", "tap dance", "party dance"),
        "waddle-dance-colab",
        5.5,
        "Breaking into a full-body celebration waddle dance.",
        "playful",
    ),
    (
        ("sprint", "run fast", "zoom", "dash"),
        "sprint-colab",
        5.0,
        "Switching to sprint gait.",
        "excited",
    ),
    (
        ("take a bow", "polite bow", "bow", "curtsy"),
        "bow-colab",
        4.5,
        "Taking a polite duck bow.",
        "proud",
    ),
    (
        ("nod dance", "head bob", "boogie", "groove", "vibe", "jam", "dance"),
        "nod-dance-colab",
        5.0,
        "Grooving into a head-bobbing duck dance.",
        "playful",
    ),
]


class CompanionDirector(Protocol):
    def decide_autonomous(
        self,
        perception: PerceptionFrame,
        vitals: CompanionVitals,
    ) -> CompanionDirective: ...

    def decide_utterance(
        self,
        utterance: str,
        perception: PerceptionFrame,
        vitals: CompanionVitals,
        available_tricks: list[str],
    ) -> CompanionDirective: ...


class RuleBasedDirector:
    """Fast deterministic companion director with learned ToF obstacle avoidance, target follow, and chat NLP."""

    def __init__(self, seed: int = 42, *, use_learned_tof_nav: bool = True) -> None:
        self._rng = np.random.default_rng(seed)
        self._wander_phase_until = 0.0
        self._wander_twist: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._wander_emotion: str = "curious"
        self._tof_nav: Any | None = None
        if use_learned_tof_nav:
            self._try_load_tof_nav()

    def _try_load_tof_nav(self) -> None:
        try:
            from margot_duck.companion.tof_nav import DEFAULT_TOF_NAV_ONNX, LearnedToFNavigator

            if DEFAULT_TOF_NAV_ONNX.exists():
                self._tof_nav = LearnedToFNavigator(DEFAULT_TOF_NAV_ONNX)
        except Exception:
            self._tof_nav = None

    @property
    def has_learned_tof_nav(self) -> bool:
        return self._tof_nav is not None

    def decide_autonomous(
        self,
        perception: PerceptionFrame,
        vitals: CompanionVitals,
    ) -> CompanionDirective:
        # 1. Safety reflex on fall
        if perception.fallen:
            return CompanionDirective(
                emotion="surprised",
                twist=(0.0, 0.0, 0.0),
                trick="velstand-colab",
                trick_duration_s=4.0,
                quack="alarm",
                speech_reply="Whoa, tipped over. Running recovery.",
                reason=f"Fall reflex triggered (tilt={perception.tilt_deg:.1f} deg, z={perception.trunk_z:.3f} m)",
                goal="recover",
                source="reflex",
            )

        # 1.5. Safety reflex on VL53L5CX bottom-row cliff/stairwell drop
        if perception.cliff_detected:
            turn = 0.60 if perception.cliff_turn_side != "right" else -0.60
            return CompanionDirective(
                emotion="alert",
                twist=clamp_twist(0.0, 0.0, turn),
                quack="alarm",
                speech_reply="Whoa, drop ahead! Stopping before the edge.",
                reason=(
                    f"VL53L5CX cliff guard triggered (floor={perception.floor_range_m:.2f} m); "
                    f"halted vx and steering {perception.cliff_turn_side}"
                ),
                goal="avoid_cliff",
                source="reflex",
            )

        # 2. Target / person following (clicked 3D waypoint or tracked person)
        if perception.target_xy is not None and perception.target_distance_m is not None:
            dist = perception.target_distance_m
            bearing = perception.target_bearing_rad or 0.0
            if dist < 0.22:
                if self._tof_nav is not None:
                    self._tof_nav.reset()
                return CompanionDirective(
                    emotion="affectionate" if vitals.affection > 0.6 else "happy",
                    twist=(0.0, 0.0, 0.0),
                    quack="happy",
                    speech_reply="Made it right to you.",
                    reason=f"Arrived at target ({dist:.2f} m)",
                    goal="arrived",
                    source="autonomous",
                )
            # Prefer learned 73D -> 3D VL53L5CX ToF obstacle navigator when trained ONNX & ToF grid exist
            if self._tof_nav is not None and perception.tof_flat is not None and len(perception.tof_flat) == 64:
                twist = self._tof_nav.compute_twist(perception)
                head_yaw = float(np.clip(bearing * 0.65, -0.55, 0.55))
                avoiding = perception.nearest_obstacle_m < 0.50
                return CompanionDirective(
                    emotion="focused" if avoiding else ("excited" if dist > 0.6 else "curious"),
                    twist=twist,
                    head_look=(0.0, 0.05, head_yaw, 0.0),
                    reason=(
                        f"Learned ToF nav (dist={dist:.2f} m, min_tof={perception.nearest_obstacle_m:.2f} m, "
                        f"cmd=({twist[0]:+.2f},{twist[1]:+.2f},{twist[2]:+.2f}))"
                    ),
                    goal="avoid_obstacle" if avoiding else "follow_target",
                    source="autonomous",
                )
            # Fallback heuristic obstacle avoidance when learned ToF ONNX is not loaded
            if perception.nearest_obstacle_m < 0.34:
                turn = 0.55 if perception.clear_side == "left" else -0.55
                return CompanionDirective(
                    emotion="curious",
                    twist=clamp_twist(0.0, 0.0, turn),
                    reason=f"ToF obstacle at {perception.nearest_obstacle_m:.2f} m; steering {perception.clear_side}",
                    goal="avoid_obstacle",
                    source="autonomous",
                )
            vyaw = float(np.clip(1.1 * bearing, -0.75, 0.75))
            vx = float(np.clip(0.26 * max(0.0, math.cos(bearing)), 0.0, 0.28))
            head_yaw = float(np.clip(bearing * 0.7, -0.55, 0.55))
            return CompanionDirective(
                emotion="excited" if dist > 0.6 else "curious",
                twist=clamp_twist(vx, 0.0, vyaw),
                head_look=(0.0, 0.05, head_yaw, 0.0),
                reason=f"Following target (dist={dist:.2f} m, bearing={math.degrees(bearing):+.0f} deg)",
                goal="follow_target",
                source="autonomous",
            )

        # 2.5. Vision follow-me / duck greeting from Pollen NPU person/duck detector
        if perception.detected_target is not None:
            from margot_duck.companion.vision import DetectionBox, follow_twist_from_detection

            dt = perception.detected_target
            box = DetectionBox(
                label="duck" if dt.get("label") == "duck" else "person",
                score=float(dt.get("score", 0.8)),
                cx=float(dt.get("cx", 0.5)),
                cy=float(dt.get("cy", 0.5)),
                w=float(dt.get("w", 0.2)),
                h=float(dt.get("h", 0.2)),
            )
            twist, head_look = follow_twist_from_detection(box)
            if box.label == "duck":
                return CompanionDirective(
                    emotion="excited",
                    twist=twist,
                    head_look=head_look,
                    quack="playful",
                    speech_reply="Spotted another MicroDuck!",
                    reason=f"Pollen duck detector lock (score={box.score:.2f}, cx={box.cx:.2f}, h={box.h:.2f})",
                    goal="greet_duck",
                    source="autonomous",
                )
            return CompanionDirective(
                emotion="curious" if twist[0] > 0.05 else "happy",
                twist=twist,
                head_look=head_look,
                reason=f"Pollen person detector follow-me (score={box.score:.2f}, cx={box.cx:.2f}, h={box.h:.2f})",
                goal="follow_person",
                source="autonomous",
            )

        # 3. VL53L5CX ToF obstacle avoidance during autonomous roam
        if perception.nearest_obstacle_m < 0.36:
            turn = 0.50 if perception.clear_side == "left" else -0.50
            return CompanionDirective(
                emotion="alert",
                twist=clamp_twist(0.0, 0.0, turn),
                reason=f"ToF obstacle at {perception.nearest_obstacle_m:.2f} m; turning {perception.clear_side}",
                goal="avoid_obstacle",
                source="autonomous",
            )

        # 4. Tamagotchi idle curiosity & energy-driven mood cycle
        if vitals.energy < 0.28:
            return CompanionDirective(
                emotion="sleepy" if vitals.energy < 0.18 else "tired",
                twist=(0.0, 0.0, 0.0),
                quack="sleepy",
                reason=f"Low energy ({vitals.energy:.2f}); resting in place",
                goal="rest",
                source="autonomous",
            )

        if perception.sim_time >= self._wander_phase_until:
            dur = float(self._rng.uniform(3.0, 6.0))
            self._wander_phase_until = perception.sim_time + dur
            roll = float(self._rng.random())
            if roll < 0.45 and vitals.curiosity > 0.45:
                # Curious gentle stroll
                vx = float(self._rng.uniform(0.14, 0.24))
                vyaw = float(self._rng.uniform(-0.35, 0.35))
                self._wander_twist = clamp_twist(vx, 0.0, vyaw)
                self._wander_emotion = str(self._rng.choice(["curious", "happy", "playful", "alert"]))
            else:
                # Expressive standing emote
                self._wander_twist = (0.0, 0.0, 0.0)
                if vitals.playfulness > 0.72:
                    self._wander_emotion = str(self._rng.choice(["playful", "excited", "happy", "proud"]))
                elif vitals.affection > 0.75:
                    self._wander_emotion = str(self._rng.choice(["affectionate", "happy", "calm"]))
                else:
                    self._wander_emotion = str(self._rng.choice(["curious", "calm", "alert", "neutral"]))

        moving = abs(self._wander_twist[0]) > 0.03 or abs(self._wander_twist[2]) > 0.03
        return CompanionDirective(
            emotion=self._wander_emotion,
            twist=self._wander_twist,
            reason="Autonomous explore stroll" if moving else f"Autonomous standing emote ({self._wander_emotion})",
            goal="explore" if moving else "emote",
            source="autonomous",
        )

    def decide_utterance(
        self,
        utterance: str,
        perception: PerceptionFrame,
        vitals: CompanionVitals,
        available_tricks: list[str],
    ) -> CompanionDirective:
        text = utterance.strip()
        low = text.lower()
        avail = set(available_tricks)

        # 1. Stop / freeze / halt commands
        if re.search(r"\b(stop|halt|freeze|stay|wait|still|stand still)\b", low):
            return CompanionDirective(
                emotion="calm",
                twist=(0.0, 0.0, 0.0),
                trick="s0-colab" if "s0-colab" in avail else None,
                quack="curious",
                speech_reply="Holding still right here.",
                reason=f"Stop command from utterance: {text!r}",
                goal="hold",
                source="chat",
            )

        # 2. Affection / pet / treat / praise
        if re.search(r"\b(good duck|good girl|good boy|pet|pat|treat|snack|crumbs|bread|love you|cute)\b", low):
            vitals.affection = min(1.0, vitals.affection + 0.18)
            vitals.energy = min(1.0, vitals.energy + 0.12)
            vitals.playfulness = min(1.0, vitals.playfulness + 0.10)
            return CompanionDirective(
                emotion="affectionate" if "love" in low or "pet" in low else "happy",
                twist=(0.0, 0.0, 0.0),
                quack="happy",
                speech_reply="Quack! That made my feathers fluff up.",
                reason=f"Positive social interaction: {text!r}",
                goal="social",
                source="chat",
            )

        # 3. Direct trick requests
        for keywords, bundle, dur_s, reply, _after_emo in TRICK_PATTERNS:
            if any(k in low for k in keywords):
                if bundle in avail:
                    vitals.playfulness = min(1.0, vitals.playfulness + 0.08)
                    vitals.energy = max(0.05, vitals.energy - 0.08)
                    return CompanionDirective(
                        emotion="excited",
                        twist=(0.35, 0.0, 0.0) if bundle == "sprint-colab" else (0.0, 0.0, 0.0),
                        trick=bundle,
                        trick_duration_s=dur_s,
                        quack="playful",
                        speech_reply=reply,
                        reason=f"Matched trick bundle '{bundle}' from {text!r}",
                        goal=f"trick:{bundle}",
                        source="chat",
                    )
                return CompanionDirective(
                    emotion="confused",
                    twist=(0.0, 0.0, 0.0),
                    quack="curious",
                    speech_reply=f"I do not have {bundle} trained yet, but I can still emote for you.",
                    reason=f"Requested unavailable trick '{bundle}'",
                    goal="idle",
                    source="chat",
                )

        # 4. Directional walking commands
        if re.search(r"\b(walk forward|come here|forward|ahead|march)\b", low):
            return CompanionDirective(
                emotion="happy",
                twist=clamp_twist(0.24, 0.0, 0.0),
                quack="happy",
                speech_reply="Waddling forward.",
                reason=f"Forward walk command: {text!r}",
                goal="walk",
                source="chat",
            )
        if re.search(r"\b(back up|backward|reverse|step back)\b", low):
            return CompanionDirective(
                emotion="alert",
                twist=clamp_twist(-0.18, 0.0, 0.0),
                quack="curious",
                speech_reply="Stepping back carefully.",
                reason=f"Backward walk command: {text!r}",
                goal="walk",
                source="chat",
            )
        if re.search(r"\b(turn left|spin left|look left)\b", low):
            return CompanionDirective(
                emotion="curious",
                twist=clamp_twist(0.0, 0.0, 0.65),
                quack="curious",
                speech_reply="Turning left to take a look.",
                reason=f"Left turn command: {text!r}",
                goal="turn",
                source="chat",
            )
        if re.search(r"\b(turn right|spin right|look right)\b", low):
            return CompanionDirective(
                emotion="curious",
                twist=clamp_twist(0.0, 0.0, -0.65),
                quack="curious",
                speech_reply="Turning right to take a look.",
                reason=f"Right turn command: {text!r}",
                goal="turn",
                source="chat",
            )

        # 5. Direct emotion match across all 21 S0 emotions & synonyms
        for word, canonical in EMOTION_SYNONYMS.items():
            if re.search(rf"\b{re.escape(word)}\b", low):
                quack: QuackStyle = (
                    "happy"
                    if canonical in ("happy", "excited", "affectionate", "playful")
                    else "sleepy"
                    if canonical in ("sleepy", "tired", "calm")
                    else "alarm"
                    if canonical in ("scared", "surprised", "angry")
                    else "proud"
                    if canonical == "proud"
                    else "curious"
                )
                return CompanionDirective(
                    emotion=canonical,
                    twist=(0.0, 0.0, 0.0),
                    trick="s0-colab" if "s0-colab" in avail else None,
                    quack=quack,
                    speech_reply=f"Switching to {canonical} mode.",
                    reason=f"Matched S0 emotion '{canonical}' via keyword '{word}'",
                    goal=f"emote:{canonical}",
                    source="chat",
                )

        # 6. Autonomous / wander toggle via speech
        if re.search(r"\b(wander|roam|autonomous|do your thing)\b", low):
            vitals.autonomous_enabled = True
            return CompanionDirective(
                emotion="curious",
                twist=clamp_twist(0.18, 0.0, 0.15),
                quack="curious",
                speech_reply="Autonomous curiosity mode is on. Exploring around.",
                reason="Enabled autonomous roam from utterance",
                goal="explore",
                source="chat",
            )

        # 7. Friendly conversational fallback
        return CompanionDirective(
            emotion="curious",
            twist=(0.0, 0.0, 0.0),
            quack="curious",
            speech_reply=(
                f"Quack! I heard '{text}'. Try asking for any of my 21 emotions, "
                "walking commands, or tricks like roulade, kick, sit, one leg, hop, or sprint."
            ),
            reason="Conversational fallback",
            goal="idle",
            source="chat",
        )


class LLMDirector:
    """Optional OpenAI-compatible LLM director that cleanly falls back to RuleBasedDirector."""

    def __init__(
        self,
        *,
        fallback: RuleBasedDirector | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 6.0,
    ) -> None:
        self.fallback = fallback or RuleBasedDirector()
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (
            base_url
            if base_url is not None
            else os.environ.get("MARGOT_LLM_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.model = model if model is not None else os.environ.get("MARGOT_LLM_MODEL", "gpt-4o-mini")
        self.timeout_s = float(timeout_s)
        self._explicit_local_enabled = bool(
            os.environ.get("MARGOT_LLM_BASE_URL") and self._is_local_url(self.base_url)
        )

    @staticmethod
    def _is_local_url(url: str) -> bool:
        low = url.lower()
        return low.startswith("http://localhost") or low.startswith("http://127.0.0.1")

    @property
    def enabled(self) -> bool:
        return bool(self.api_key) or (self._explicit_local_enabled and self._is_local_url(self.base_url))

    def configure(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        enabled: bool | None = None,
    ) -> dict[str, Any]:
        if base_url is not None and base_url.strip():
            self.base_url = base_url.strip().rstrip("/")
        if model is not None and model.strip():
            self.model = model.strip()
        if api_key is not None:
            self.api_key = api_key.strip()
        if enabled is False:
            self.api_key = ""
            self._explicit_local_enabled = False
        elif enabled is True and self._is_local_url(self.base_url):
            self._explicit_local_enabled = True
        return self.config_summary()

    def config_summary(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "base_url": self.base_url,
            "model": self.model,
            "has_api_key": bool(self.api_key),
            "is_local": self._is_local_url(self.base_url),
        }

    def decide_autonomous(
        self,
        perception: PerceptionFrame,
        vitals: CompanionVitals,
    ) -> CompanionDirective:
        # Keep autonomous loop instant and local; reserve LLM calls for utterances
        return self.fallback.decide_autonomous(perception, vitals)

    def decide_utterance(
        self,
        utterance: str,
        perception: PerceptionFrame,
        vitals: CompanionVitals,
        available_tricks: list[str],
    ) -> CompanionDirective:
        if not self.enabled:
            return self.fallback.decide_utterance(utterance, perception, vitals, available_tricks)

        sys_prompt = (
            "You are Margot, a tiny expressive bipedal MicroDuck companion robot. "
            "Respond ONLY with a JSON object containing keys: "
            "emotion (one of " + ", ".join(EMOTION_NAMES) + "), "
            "vx (float -0.35..0.35), vy (float -0.25..0.25), vyaw (float -0.8..0.8), "
            "trick (null or one of " + ", ".join(available_tricks) + "), "
            "quack (happy|curious|alarm|proud|sleepy|playful), "
            "speech_reply (1 short charming sentence)."
        )
        user_payload = {
            "utterance": utterance,
            "vitals": vitals.to_dict(),
            "nearest_obstacle_m": perception.nearest_obstacle_m,
            "fallen": perception.fallen,
        }
        body = json.dumps(
            {
                "model": self.model,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": json.dumps(user_payload)},
                ],
                "temperature": 0.6,
                "max_tokens": 180,
            }
        ).encode("utf-8")

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            content = raw["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            emo = str(parsed.get("emotion", "curious"))
            if emo not in EMOTION_NAMES:
                emo = "curious"
            trick = parsed.get("trick")
            if trick not in available_tricks:
                trick = None
            quack = parsed.get("quack", "happy")
            if quack not in ("happy", "curious", "alarm", "proud", "sleepy", "playful"):
                quack = "happy"
            twist = clamp_twist(
                float(parsed.get("vx", 0.0)),
                float(parsed.get("vy", 0.0)),
                float(parsed.get("vyaw", 0.0)),
            )
            return CompanionDirective(
                emotion=emo,
                twist=twist,
                trick=trick,
                quack=quack,  # type: ignore[arg-type]
                speech_reply=str(parsed.get("speech_reply", "Quack!")),
                reason=f"LLM ({self.model}) response",
                goal=f"trick:{trick}" if trick else f"emote:{emo}",
                source="llm",
            )
        except Exception:
            return self.fallback.decide_utterance(utterance, perception, vitals, available_tricks)
