"""50 Hz stateful Margot S0 Reference Player.

Shared single source of truth across training, CPU MuJoCo verification, `margot studio`,
and on-robot inference:
  - Loops through the 4 verified takes of the active emotion seamlessly.
  - Crossfades smoothly over `0.50 s` (raised cosine) whenever the emotion changes.
  - Computes the standing/walking gate (`1.0` when standing so the whole body emotes,
    ramping linearly to `0.0` over `0.40 s` when a velocity command is active so the
    legs walk while the head and beak keep performing the emotion).
  - Emits exact `now` and `+0.20 s` lookahead frames every 20 ms tick.
"""

from __future__ import annotations

import numpy as np

from margot_duck.contract import CTRL_DT
from margot_duck.s0.balance import S0ReferenceLibrary, VerifiedTake
from margot_duck.s0.contract import (
    EMOTION_TO_ID,
    NUM_EMOTIONS,
    S0_CROSSFADE_S,
    S0_GATE_RAMP_S,
    S0RefFrame,
    lookahead_steps,
)


class S0ReferencePlayer:
    """Deterministic 50 Hz player with 0.5 s emotion crossfade and 0.4 s walk gate."""

    def __init__(
        self,
        library: S0ReferenceLibrary,
        *,
        initial_emotion: str | int = "neutral",
        crossfade_s: float = S0_CROSSFADE_S,
        gate_ramp_s: float = S0_GATE_RAMP_S,
        twist_deadband: float = 0.03,
        seed: int = 42,
    ) -> None:
        self.library = library
        self.crossfade_s = max(CTRL_DT, float(crossfade_s))
        self.gate_ramp_s = max(CTRL_DT, float(gate_ramp_s))
        self.twist_deadband = float(twist_deadband)
        self._rng = np.random.default_rng(seed)
        self._lookahead = lookahead_steps()

        eid = self._resolve_emotion(initial_emotion)
        self.emotion_id: int = eid
        self.take_idx: int = 0
        self.step_idx: int = 0
        self.gate: float = 1.0

        # Active crossfade source snapshot
        self._prev_emotion_id: int | None = None
        self._prev_take_idx: int = 0
        self._prev_step_idx: int = 0
        self._fade_elapsed_s: float = self.crossfade_s

    @staticmethod
    def _resolve_emotion(emotion: str | int) -> int:
        if isinstance(emotion, int):
            if not (0 <= emotion < NUM_EMOTIONS):
                raise ValueError(f"Emotion id out of range: {emotion}")
            return emotion
        if emotion not in EMOTION_TO_ID:
            raise KeyError(f"Unknown emotion {emotion!r}; available: {sorted(EMOTION_TO_ID)}")
        return EMOTION_TO_ID[emotion]

    @property
    def emotion_name(self) -> str:
        return self.library.emotion_names[self.emotion_id]

    def reset(
        self,
        *,
        emotion: str | int = "neutral",
        take_idx: int | None = None,
        step_idx: int = 0,
        gate: float = 1.0,
    ) -> S0RefFrame:
        self.emotion_id = self._resolve_emotion(emotion)
        self.take_idx = int(take_idx) if take_idx is not None else int(self._rng.integers(0, self.library.takes_per_emotion))
        take = self.library.get_take(self.emotion_id, self.take_idx)
        self.step_idx = int(step_idx) % take.q_ref_rel.shape[0]
        self.gate = float(np.clip(gate, 0.0, 1.0))
        self._prev_emotion_id = None
        self._fade_elapsed_s = self.crossfade_s
        return self.current_frame()

    def set_emotion(self, emotion: str | int, *, take_idx: int | None = None) -> None:
        """Switch to a new emotion with a smooth 0.5 s cosine crossfade."""
        new_eid = self._resolve_emotion(emotion)
        if new_eid == self.emotion_id and take_idx is None:
            return
        self._prev_emotion_id = self.emotion_id
        self._prev_take_idx = self.take_idx
        self._prev_step_idx = self.step_idx
        self._fade_elapsed_s = 0.0

        self.emotion_id = new_eid
        self.take_idx = (
            int(take_idx)
            if take_idx is not None
            else int(self._rng.integers(0, self.library.takes_per_emotion))
        )
        self.step_idx = 0

    def _sample_take(self, take: VerifiedTake, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        t_len = take.q_ref_rel.shape[0]
        k = idx % t_len
        return take.q_ref_rel[k], take.body_pose[k], take.foot_lift[k], float(take.beak[k])

    def current_frame(self) -> S0RefFrame:
        """Read the current 50 Hz frame (including active 0.5 s crossfade + 0.2 s lookahead)."""
        take = self.library.get_take(self.emotion_id, self.take_idx)
        t_len = take.q_ref_rel.shape[0]
        q_now, b_now, f_now, bk_now = self._sample_take(take, self.step_idx)
        q_fut, b_fut, f_fut, _ = self._sample_take(take, self.step_idx + self._lookahead)

        if self._prev_emotion_id is not None and self._fade_elapsed_s < self.crossfade_s:
            u = float(np.clip(self._fade_elapsed_s / self.crossfade_s, 0.0, 1.0))
            alpha = 0.5 * (1.0 - np.cos(np.pi * u))  # smooth C1 cosine crossfade
            prev_take = self.library.get_take(self._prev_emotion_id, self._prev_take_idx)
            pq_now, pb_now, pf_now, pbk_now = self._sample_take(prev_take, self._prev_step_idx)
            pq_fut, pb_fut, pf_fut, _ = self._sample_take(prev_take, self._prev_step_idx + self._lookahead)
            q_now = (1.0 - alpha) * pq_now + alpha * q_now
            b_now = (1.0 - alpha) * pb_now + alpha * b_now
            f_now = (1.0 - alpha) * pf_now + alpha * f_now
            bk_now = (1.0 - alpha) * pbk_now + alpha * bk_now
            q_fut = (1.0 - alpha) * pq_fut + alpha * q_fut
            b_fut = (1.0 - alpha) * pb_fut + alpha * b_fut
            f_fut = (1.0 - alpha) * pf_fut + alpha * f_fut

        return S0RefFrame(
            q_ref_rel_now=q_now.astype(np.float32),
            body_pose_now=b_now.astype(np.float32),
            foot_lift_now=f_now.astype(np.float32),
            q_ref_rel_future=q_fut.astype(np.float32),
            body_pose_future=b_fut.astype(np.float32),
            foot_lift_future=f_fut.astype(np.float32),
            beak=float(np.clip(bk_now, 0.0, 1.0)),
            phase=float((self.step_idx % t_len) / t_len),
            emotion_id=self.emotion_id,
            gate=self.gate,
        )

    def advance(self, twist_cmd: tuple[float, float, float] | np.ndarray) -> S0RefFrame:
        """Advance player by one 20 ms tick, updating take loop, crossfade, and walk gate."""
        tw = np.asarray(twist_cmd, dtype=np.float32).reshape(3)
        moving = float(np.linalg.norm(tw)) > self.twist_deadband
        target_gate = 0.0 if moving else 1.0
        max_delta = CTRL_DT / self.gate_ramp_s
        if self.gate < target_gate:
            self.gate = min(target_gate, self.gate + max_delta)
        elif self.gate > target_gate:
            self.gate = max(target_gate, self.gate - max_delta)

        # Advance main take loop; cycle through the 4 takes on wrap
        take = self.library.get_take(self.emotion_id, self.take_idx)
        self.step_idx += 1
        if self.step_idx >= take.q_ref_rel.shape[0]:
            self.step_idx = 0
            self.take_idx = (self.take_idx + 1) % self.library.takes_per_emotion

        # Advance active crossfade
        if self._prev_emotion_id is not None:
            self._prev_step_idx += 1
            self._fade_elapsed_s += CTRL_DT
            if self._fade_elapsed_s >= self.crossfade_s:
                self._prev_emotion_id = None

        return self.current_frame()
