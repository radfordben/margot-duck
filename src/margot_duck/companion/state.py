"""Typed state, perception, and directive dataclasses for the Margot Autonomous Companion."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np

from margot_duck.contract import ANG_VEL_Z_RANGE, LIN_VEL_X_RANGE, LIN_VEL_Y_RANGE

QuackStyle = Literal["happy", "curious", "alarm", "proud", "sleepy", "playful"]
DirectiveSource = Literal["autonomous", "voice", "chat", "llm", "reflex", "interaction"]


def clamp_twist(vx: float, vy: float, vyaw: float) -> tuple[float, float, float]:
    """Clamp twist strictly inside MicroDuck's trained velocity envelope."""
    return (
        float(np.clip(vx, LIN_VEL_X_RANGE[0], LIN_VEL_X_RANGE[1])),
        float(np.clip(vy, LIN_VEL_Y_RANGE[0], LIN_VEL_Y_RANGE[1])),
        float(np.clip(vyaw, ANG_VEL_Z_RANGE[0], ANG_VEL_Z_RANGE[1])),
    )


@dataclass
class CompanionVitals:
    """Tamagotchi-style internal state that drives autonomous curiosity and emotional drift."""

    energy: float = 0.85
    curiosity: float = 0.65
    affection: float = 0.72
    playfulness: float = 0.70
    mood: str = "happy"
    active_goal: str = "idle"
    autonomous_enabled: bool = False
    interactions_count: int = 0
    tricks_performed: int = 0
    last_interaction_ts: float = field(default_factory=time.time)

    def clamp_all(self) -> None:
        self.energy = float(np.clip(self.energy, 0.0, 1.0))
        self.curiosity = float(np.clip(self.curiosity, 0.0, 1.0))
        self.affection = float(np.clip(self.affection, 0.0, 1.0))
        self.playfulness = float(np.clip(self.playfulness, 0.0, 1.0))

    def decay(self, dt_s: float, *, moving: bool = False) -> None:
        """Apply gentle Tamagotchi state drift over wall/sim time."""
        dt = max(0.0, float(dt_s))
        # Moving burns slightly more energy; resting gently recovers it
        if moving:
            self.energy -= 0.004 * dt
            self.curiosity -= 0.003 * dt
        else:
            self.energy += 0.002 * dt
            self.curiosity += 0.004 * dt
        # Affection slowly longs for attention over minutes
        self.affection -= 0.0005 * dt
        self.playfulness += 0.001 * dt
        self.clamp_all()

    def to_dict(self) -> dict[str, Any]:
        return {
            "energy": round(self.energy, 3),
            "curiosity": round(self.curiosity, 3),
            "affection": round(self.affection, 3),
            "playfulness": round(self.playfulness, 3),
            "mood": self.mood,
            "active_goal": self.active_goal,
            "autonomous_enabled": self.autonomous_enabled,
            "interactions_count": self.interactions_count,
            "tricks_performed": self.tricks_performed,
            "last_interaction_ts": round(self.last_interaction_ts, 2),
        }


@dataclass(frozen=True)
class PerceptionFrame:
    """Compact sensor snapshot passed to the Companion director (sim or real robotd)."""

    sim_time: float = 0.0
    trunk_z: float = 0.145
    tilt_deg: float = 0.0
    fallen: bool = False
    lin_vel_body: tuple[float, float, float] = (0.0, 0.0, 0.0)
    duck_pos_xy: tuple[float, float] = (0.0, 0.0)
    duck_yaw_rad: float = 0.0
    nearest_obstacle_m: float = 4.0
    clear_side: Literal["center", "left", "right"] = "center"
    target_xy: tuple[float, float] | None = None
    target_distance_m: float | None = None
    target_bearing_rad: float | None = None
    tof_flat: tuple[float, ...] | None = None
    cliff_detected: bool = False
    floor_range_m: float = 0.66
    cliff_turn_side: Literal["left", "right", "none"] = "none"
    detected_target: dict[str, Any] | None = None

    @classmethod
    def from_sim_telemetry(
        cls,
        *,
        sim_time: float,
        trunk_z: float,
        tilt_deg: float,
        lin_vel_body: tuple[float, float, float],
        duck_pos_xy: tuple[float, float],
        duck_yaw_rad: float,
        tof_grid: np.ndarray | list[list[float]] | None = None,
        target_xy: tuple[float, float] | None = None,
    ) -> PerceptionFrame:
        nearest = 4.0
        clear_side: Literal["center", "left", "right"] = "center"
        tof_flat: tuple[float, ...] | None = None
        cliff_detected = False
        floor_range_m = 0.66
        cliff_turn_side: Literal["left", "right", "none"] = "none"
        if tof_grid is not None:
            arr = np.asarray(tof_grid, dtype=np.float32)
            if arr.shape == (8, 8):
                # Focus on mid-height rows 2..5 (ignore floor rows 6..7)
                mid = arr[2:6, :]
                center_d = float(np.min(mid[:, 2:6]))
                left_d = float(np.mean(mid[:, 0:3]))
                right_d = float(np.mean(mid[:, 5:8]))
                nearest = center_d
                if center_d < 0.45:
                    clear_side = "left" if left_d >= right_d else "right"
                tof_flat = tuple(float(v) for v in arr.reshape(-1))
                # Bottom row 7 drop/cliff guard (flat floor ~0.64-0.69 m)
                row7_center = arr[7, 1:7]
                valid_floor = row7_center[row7_center > 0.05]
                if valid_floor.size > 0:
                    floor_range_m = float(np.median(valid_floor))
                    if int(np.sum(valid_floor > 1.15)) >= 3:
                        cliff_detected = True
                        left_fl = float(np.mean(arr[7, 0:3]))
                        right_fl = float(np.mean(arr[7, 5:8]))
                        cliff_turn_side = "left" if left_fl <= right_fl else "right"

        dist_m: float | None = None
        bearing_rad: float | None = None
        if target_xy is not None:
            dx = float(target_xy[0] - duck_pos_xy[0])
            dy = float(target_xy[1] - duck_pos_xy[1])
            dist_m = math.hypot(dx, dy)
            world_angle = math.atan2(dy, dx)
            # Wrap relative bearing to [-pi, pi]
            rel = (world_angle - duck_yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
            bearing_rad = rel

        fallen = bool(tilt_deg > 52.0 or trunk_z < 0.068)
        return cls(
            sim_time=float(sim_time),
            trunk_z=float(trunk_z),
            tilt_deg=float(tilt_deg),
            fallen=fallen,
            lin_vel_body=lin_vel_body,
            duck_pos_xy=duck_pos_xy,
            duck_yaw_rad=float(duck_yaw_rad),
            nearest_obstacle_m=round(nearest, 3),
            clear_side=clear_side,
            target_xy=target_xy,
            target_distance_m=round(dist_m, 3) if dist_m is not None else None,
            target_bearing_rad=round(bearing_rad, 3) if bearing_rad is not None else None,
            tof_flat=tof_flat,
            cliff_detected=cliff_detected,
            floor_range_m=round(floor_range_m, 3),
            cliff_turn_side=cliff_turn_side,
        )


@dataclass(frozen=True)
class CompanionDirective:
    """Action packet produced by a Companion director and executed by a dispatcher."""

    emotion: str | None = None
    twist: tuple[float, float, float] | None = None
    head_look: tuple[float, float, float, float] | None = None
    trick: str | None = None
    trick_duration_s: float = 5.0
    quack: QuackStyle | None = None
    speech_reply: str = ""
    reason: str = ""
    goal: str = "idle"
    source: DirectiveSource = "autonomous"
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
