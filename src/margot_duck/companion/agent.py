"""CompanionAgent orchestrator and dual dispatchers (Hub Simulator + real MicroDuck robotd)."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from margot_duck.companion.brain import CompanionDirector, LLMDirector, RuleBasedDirector
from margot_duck.companion.state import (
    CompanionDirective,
    CompanionVitals,
    PerceptionFrame,
    QuackStyle,
    clamp_twist,
)
from margot_duck.contract import REPO_ROOT
from margot_duck.hardware.robotd_client import RobotdClient


class CompanionDispatcher(Protocol):
    """Unified actuator target implemented by both Hub simulator and real robotd."""

    def available_tricks(self) -> list[str]: ...
    def set_emotion(self, emotion: str) -> None: ...
    def set_twist(self, vx: float, vy: float, vyaw: float) -> None: ...
    def set_head(self, head: tuple[float, float, float, float]) -> None: ...
    def activate_trick(self, bundle_name: str) -> bool: ...
    def return_to_s0(self) -> None: ...


class RobotdDispatcher:
    """Dispatches Companion directives safely to real MicroDuck hardware or `duck-sim`."""

    def __init__(self, client: RobotdClient | None = None) -> None:
        self.client = client or RobotdClient()

    def available_tricks(self) -> list[str]:
        custom_dir = REPO_ROOT / "policies" / "custom"
        if not custom_dir.exists():
            return []
        return sorted(p.name for p in custom_dir.iterdir() if p.is_dir() and (p / "policy.onnx").exists())

    def set_emotion(self, emotion: str) -> None:
        # Stock robotd maps expressive head/emotion cues when S0 daemon isn't running
        self.client.call("robot.setEmotion", {"emotion": emotion})

    def set_twist(self, vx: float, vy: float, vyaw: float) -> None:
        cvx, cvy, cvyaw = clamp_twist(vx, vy, vyaw)
        self.client.set_velocity(cvx, cvy, cvyaw)

    def set_head(self, head: tuple[float, float, float, float]) -> None:
        self.client.set_head(head[0], head[1], head[2], head[3])

    def activate_trick(self, bundle_name: str) -> bool:
        self.client.trigger_skill(bundle_name)
        return True

    def return_to_s0(self) -> None:
        self.client.stand()


@dataclass
class QuackEvent:
    seq: int
    style: QuackStyle
    timestamp: float


class CompanionAgent:
    """Thread-safe owner of Margot's autonomous behavior, Tamagotchi vitals, and decision history."""

    def __init__(
        self,
        dispatcher: CompanionDispatcher,
        *,
        director: CompanionDirector | None = None,
        tick_interval_s: float = 0.25,
    ) -> None:
        self._lock = threading.Lock()
        self.dispatcher = dispatcher
        self.director: CompanionDirector = director or LLMDirector(fallback=RuleBasedDirector())
        self.tick_interval_s = float(tick_interval_s)

        self.vitals = CompanionVitals()
        self.target_xy: tuple[float, float] | None = None
        self._last_tick_sim_time: float = -1.0
        self._active_trick: str | None = None
        self._active_trick_until_sim_s: float = -1.0
        self._last_emotion_sent: str | None = None
        self._last_twist_sent: tuple[float, float, float] | None = None
        self._last_goal_logged: str | None = None
        self._quack_seq: int = 0
        self._last_quack: QuackEvent | None = None
        self._log: deque[dict[str, Any]] = deque(maxlen=60)
        self._chat_history: deque[dict[str, Any]] = deque(maxlen=40)

    def _record_decision(self, d: CompanionDirective, *, user_text: str | None = None) -> None:
        entry: dict[str, Any] = {
            "ts": round(d.timestamp, 2),
            "source": d.source,
            "goal": d.goal,
            "emotion": d.emotion,
            "trick": d.trick,
            "twist": list(d.twist) if d.twist is not None else None,
            "quack": d.quack,
            "reason": d.reason,
            "reply": d.speech_reply,
        }
        self._log.appendleft(entry)
        if user_text is not None or d.speech_reply:
            self._chat_history.append(
                {
                    "ts": round(d.timestamp, 2),
                    "user": user_text,
                    "duck": d.speech_reply,
                    "emotion": d.emotion,
                    "trick": d.trick,
                    "quack": d.quack,
                    "source": d.source,
                }
            )

    def _emit_quack(self, style: QuackStyle) -> None:
        self._quack_seq += 1
        self._last_quack = QuackEvent(seq=self._quack_seq, style=style, timestamp=time.time())

    def _apply_directive(self, d: CompanionDirective, sim_time: float) -> None:
        if d.trick is not None:
            if d.trick == "s0-colab":
                self.dispatcher.return_to_s0()
                self._active_trick = None
                self._active_trick_until_sim_s = -1.0
            else:
                ok = self.dispatcher.activate_trick(d.trick)
                if ok:
                    self._active_trick = d.trick
                    self._active_trick_until_sim_s = sim_time + float(d.trick_duration_s)
                    self.vitals.tricks_performed += 1

        if d.emotion is not None and d.emotion != self._last_emotion_sent:
            try:
                self.dispatcher.set_emotion(d.emotion)
                self._last_emotion_sent = d.emotion
                self.vitals.mood = d.emotion
            except Exception:
                pass

        if d.twist is not None:
            tw = clamp_twist(*d.twist)
            if self._last_twist_sent is None or any(
                abs(a - b) > 0.015 for a, b in zip(tw, self._last_twist_sent, strict=True)
            ):
                self.dispatcher.set_twist(*tw)
                self._last_twist_sent = tw

        if d.head_look is not None:
            self.dispatcher.set_head(d.head_look)

        if d.quack is not None:
            self._emit_quack(d.quack)

        self.vitals.active_goal = d.goal

    def set_autonomous(self, enabled: bool) -> dict[str, Any]:
        with self._lock:
            self.vitals.autonomous_enabled = bool(enabled)
            if not enabled:
                self.vitals.active_goal = "manual"
                self.dispatcher.set_twist(0.0, 0.0, 0.0)
                self._last_twist_sent = (0.0, 0.0, 0.0)
            return self.state_dict_unlocked()

    def set_target(self, x: float, y: float) -> dict[str, Any]:
        with self._lock:
            self.target_xy = (float(x), float(y))
            self.vitals.autonomous_enabled = True
            self.vitals.active_goal = "follow_target"
            self._emit_quack("curious")
            return self.state_dict_unlocked()

    def clear_target(self) -> dict[str, Any]:
        with self._lock:
            self.target_xy = None
            return self.state_dict_unlocked()

    def interact(
        self,
        kind: Literal["pet", "treat", "summon", "reset"],
        sim_time: float = 0.0,
    ) -> CompanionDirective:
        with self._lock:
            self.vitals.interactions_count += 1
            self.vitals.last_interaction_ts = time.time()
            if kind == "pet":
                self.vitals.affection = min(1.0, self.vitals.affection + 0.22)
                self.vitals.playfulness = min(1.0, self.vitals.playfulness + 0.08)
                d = CompanionDirective(
                    emotion="affectionate",
                    twist=(0.0, 0.0, 0.0),
                    quack="happy",
                    speech_reply="Happy little head wiggle. Thank you for the pets.",
                    reason="User petted Margot",
                    goal="social",
                    source="interaction",
                )
            elif kind == "treat":
                self.vitals.energy = min(1.0, self.vitals.energy + 0.30)
                self.vitals.affection = min(1.0, self.vitals.affection + 0.14)
                d = CompanionDirective(
                    emotion="excited",
                    twist=(0.0, 0.0, 0.0),
                    quack="proud",
                    speech_reply="Crunch crunch. Energy restored.",
                    reason="User gave Margot a treat",
                    goal="social",
                    source="interaction",
                )
            elif kind == "summon":
                self.target_xy = (0.0, 0.0)
                self.vitals.autonomous_enabled = True
                d = CompanionDirective(
                    emotion="alert",
                    quack="curious",
                    speech_reply="Heading back to home spot.",
                    reason="Summoned back to origin (0, 0)",
                    goal="follow_target",
                    source="interaction",
                )
            else:
                self.vitals = CompanionVitals(autonomous_enabled=self.vitals.autonomous_enabled)
                self.target_xy = None
                self._active_trick = None
                self._active_trick_until_sim_s = -1.0
                d = CompanionDirective(
                    emotion="neutral",
                    twist=(0.0, 0.0, 0.0),
                    trick="s0-colab",
                    quack="curious",
                    speech_reply="Vitals refreshed and ready.",
                    reason="Companion vitals reset",
                    goal="idle",
                    source="interaction",
                )

            self._apply_directive(d, sim_time)
            self._record_decision(d)
            return d

    def handle_utterance(
        self,
        utterance: str,
        perception: PerceptionFrame,
        *,
        source: Literal["chat", "voice"] = "chat",
    ) -> CompanionDirective:
        with self._lock:
            self.vitals.interactions_count += 1
            self.vitals.last_interaction_ts = time.time()
            avail = self.dispatcher.available_tricks()
            d = self.director.decide_utterance(utterance, perception, self.vitals, avail)
            if source == "voice" and d.source == "chat":
                d = CompanionDirective(
                    emotion=d.emotion,
                    twist=d.twist,
                    head_look=d.head_look,
                    trick=d.trick,
                    trick_duration_s=d.trick_duration_s,
                    quack=d.quack,
                    speech_reply=d.speech_reply,
                    reason=d.reason,
                    goal=d.goal,
                    source="voice",
                )
            self._apply_directive(d, perception.sim_time)
            self._record_decision(d, user_text=utterance)
            return d

    def tick(self, perception: PerceptionFrame) -> None:
        """Called from the sim loop; executes throttled autonomous updates at ~4 Hz."""
        with self._lock:
            if (
                self._last_tick_sim_time >= 0.0
                and perception.sim_time >= self._last_tick_sim_time
                and (perception.sim_time - self._last_tick_sim_time) < self.tick_interval_s
            ):
                return
            dt = (
                max(0.0, perception.sim_time - self._last_tick_sim_time)
                if self._last_tick_sim_time >= 0.0 and perception.sim_time >= self._last_tick_sim_time
                else self.tick_interval_s
            )
            self._last_tick_sim_time = perception.sim_time

            speed = abs(perception.lin_vel_body[0]) + abs(perception.lin_vel_body[1])
            self.vitals.decay(dt, moving=speed > 0.05)

            # Auto-return from episodic trick to unified S0 student once its timer expires
            if self._active_trick is not None and perception.sim_time >= self._active_trick_until_sim_s:
                finished = self._active_trick
                self._active_trick = None
                self._active_trick_until_sim_s = -1.0
                self.dispatcher.return_to_s0()
                self.dispatcher.set_twist(0.0, 0.0, 0.0)
                self._last_twist_sent = (0.0, 0.0, 0.0)
                done_dir = CompanionDirective(
                    emotion="proud",
                    twist=(0.0, 0.0, 0.0),
                    quack="proud",
                    speech_reply=f"Finished {finished} and switched back to S0 mode.",
                    reason=f"Trick '{finished}' completed; returned to S0 student",
                    goal="idle",
                    source="autonomous",
                )
                self._apply_directive(done_dir, perception.sim_time)
                self._record_decision(done_dir)
                return

            if not self.vitals.autonomous_enabled or self._active_trick is not None:
                return

            d = self.director.decide_autonomous(perception, self.vitals)
            # Clear waypoint once arrived so duck enjoys the moment instead of re-logging forever
            if d.goal == "arrived":
                self.target_xy = None
            self._apply_directive(d, perception.sim_time)
            if d.goal != self._last_goal_logged or d.source == "reflex":
                self._record_decision(d)
                self._last_goal_logged = d.goal

    def configure_llm(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        enabled: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if not isinstance(self.director, LLMDirector):
                fallback = (
                    self.director if isinstance(self.director, RuleBasedDirector) else RuleBasedDirector()
                )
                self.director = LLMDirector(fallback=fallback)
            self.director.configure(
                api_key=api_key,
                base_url=base_url,
                model=model,
                enabled=enabled,
            )
            return self.state_dict_unlocked()

    def configure_gemini_er2(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        streaming_model: str | None = None,
        enabled: bool | None = None,
    ) -> dict[str, Any]:
        from margot_duck.companion.gemini_er import GeminiER2Director

        with self._lock:
            if not isinstance(self.director, GeminiER2Director):
                fallback = (
                    self.director
                    if isinstance(self.director, RuleBasedDirector)
                    else getattr(self.director, "fallback", None) or RuleBasedDirector()
                )
                self.director = GeminiER2Director(fallback=fallback)
            self.director.configure(
                api_key=api_key,
                model=model,
                streaming_model=streaming_model,
                enabled=enabled,
            )
            return self.state_dict_unlocked()

    def point_visual_target(
        self,
        image_bytes: bytes,
        target_prompt: str,
        perception: PerceptionFrame,
        *,
        approach: bool = False,
        mime_type: str = "image/jpeg",
    ) -> tuple[list[dict[str, Any]], CompanionDirective]:
        from margot_duck.companion.gemini_er import GeminiER2Director

        with self._lock:
            er_director = (
                self.director
                if isinstance(self.director, GeminiER2Director)
                else GeminiER2Director(fallback=RuleBasedDirector())
            )
            points, directive = er_director.point_and_direct(
                image_bytes,
                target_prompt,
                perception,
                approach=approach,
                mime_type=mime_type,
            )
            self.vitals.interactions_count += 1
            self.vitals.last_interaction_ts = time.time()
            self._apply_directive(directive, perception.sim_time)
            self._record_decision(directive, user_text=f"[er2-point] {target_prompt}")
            return [p.to_dict() for p in points], directive

    def state_dict_unlocked(self) -> dict[str, Any]:
        cfg_fn = getattr(self.director, "config_summary", None)
        llm_cfg = (
            cfg_fn()
            if callable(cfg_fn)
            else {"enabled": False, "base_url": "", "model": "", "has_api_key": False, "is_local": False}
        )
        return {
            "vitals": self.vitals.to_dict(),
            "active_trick": self._active_trick,
            "target_xy": list(self.target_xy) if self.target_xy is not None else None,
            "llm_enabled": bool(llm_cfg["enabled"]),
            "llm_config": llm_cfg,
            "director_name": type(self.director).__name__,
            "available_tricks": self.dispatcher.available_tricks(),
            "quack": (
                {
                    "seq": self._last_quack.seq,
                    "style": self._last_quack.style,
                    "ts": round(self._last_quack.timestamp, 2),
                }
                if self._last_quack is not None
                else None
            ),
            "decisions": list(self._log)[:20],
            "chat": list(self._chat_history)[-20:],
        }

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            return self.state_dict_unlocked()


def run_robotd_companion_loop(
    *,
    socket_path: Path | None = None,
    autonomous: bool = True,
    hz: float = 4.0,
) -> None:
    """Run the autonomous companion live against a real MicroDuck or `duck-sim` socket."""
    client = RobotdClient(socket_path=socket_path)
    dispatcher = RobotdDispatcher(client)
    agent = CompanionAgent(dispatcher, tick_interval_s=1.0 / max(1.0, hz))
    agent.set_autonomous(autonomous)
    t0 = time.monotonic()
    try:
        while True:
            sim_t = time.monotonic() - t0
            st = client.state() or {}
            tilt = float(st.get("tilt_deg", 0.0))
            trunk_z = float(st.get("trunk_z", 0.145))
            perception = PerceptionFrame(
                sim_time=sim_t,
                trunk_z=trunk_z,
                tilt_deg=tilt,
                fallen=tilt > 52.0 or trunk_z < 0.068,
            )
            agent.tick(perception)
            time.sleep(1.0 / max(1.0, hz))
    except KeyboardInterrupt:
        client.stop()
