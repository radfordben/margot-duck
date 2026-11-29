"""Battle-tested MicroDuck reward & penalty terms.

Conventions:
  - kind="reward":    returns value >= 0.0, used with weight >= 0.0
  - kind="penalty":   returns cost  >= 0.0, used with weight <= 0.0
  - kind="potential": returns signed delta (unfarmable progress shaping)

Incorporates lessons from:
  - pollen-robotics/microduck_rl (upright std^2=0.05, leg-only pose, air_time,
    foot_clearance, head_pose tracking, |a_z| impact guard, slewed transitions)
  - Qi-hub-dot/microduck-locomotion-diagnosis (motion-gated velocity tracking
    to avoid issue #46 standing-still local optimum)
  - Lulzx/microduck-backflip (hardware torque & impact safety shaping)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from margot_duck.contract import (
    DEFAULT_POSE,
    HEAD_JOINT_IDS,
    LEG_JOINT_IDS,
    NOMINAL_SIT_Z,
    NOMINAL_STAND_Z,
    SEATED_POSE,
)
from margot_duck.physics.bam import XL330_MAX_TORQUE
from margot_duck.rewards.registry import RewardFeatures, register_reward

# ---------------------------------------------------------------------------
# Locomotion & balance rewards
# ---------------------------------------------------------------------------


@register_reward(
    "track_lin_vel",
    kind="reward",
    description="Exponential tracking of commanded planar velocity (vx, vy)",
    std=math.sqrt(0.1),
)
def track_lin_vel(f: RewardFeatures, p: dict[str, Any]) -> float:
    err_sq = float(np.sum((f.lin_vel_body[:2] - f.twist_cmd[:2]) ** 2))
    return math.exp(-err_sq / (p["std"] ** 2))


@register_reward(
    "track_lin_vel_motion_gated",
    kind="reward",
    description="Motion-gated velocity tracking (prevents issue #46 standing-still local optimum)",
    std=math.sqrt(0.1),
    cmd_threshold=0.03,
    min_progress_ratio=0.15,
)
def track_lin_vel_motion_gated(f: RewardFeatures, p: dict[str, Any]) -> float:
    cmd_xy = f.twist_cmd[:2]
    cmd_speed = float(np.linalg.norm(cmd_xy))
    err_sq = float(np.sum((f.lin_vel_body[:2] - cmd_xy) ** 2))
    base = math.exp(-err_sq / (p["std"] ** 2))
    if cmd_speed < p["cmd_threshold"]:
        return base
    # Project achieved velocity onto desired direction; scale down if standing frozen
    proj = float(np.dot(f.lin_vel_body[:2], cmd_xy)) / (cmd_speed + 1e-8)
    ratio = np.clip(proj / (cmd_speed + 1e-8), 0.0, 1.0)
    gate = 0.2 + 0.8 * min(1.0, ratio / max(p["min_progress_ratio"], 1e-3))
    return float(base * gate)


@register_reward(
    "track_ang_vel",
    kind="reward",
    description="Exponential tracking of commanded yaw rate (vyaw)",
    std=math.sqrt(0.5),
)
def track_ang_vel(f: RewardFeatures, p: dict[str, Any]) -> float:
    err_sq = float((f.ang_vel_body[2] - f.twist_cmd[2]) ** 2)
    return math.exp(-err_sq / (p["std"] ** 2))


@register_reward(
    "forward_speed",
    kind="reward",
    description="Positive forward velocity reward for sprint tasks (capped to prevent instability)",
    max_speed=0.75,
)
def forward_speed(f: RewardFeatures, p: dict[str, Any]) -> float:
    vx = max(0.0, float(f.lin_vel_body[0]))
    return min(vx, float(p["max_speed"])) / float(p["max_speed"])


@register_reward(
    "upright",
    kind="reward",
    description="Strong uprightness reward (std^2=0.05 prevents steady forward lean)",
    std=math.sqrt(0.05),
)
def upright(f: RewardFeatures, p: dict[str, Any]) -> float:
    # Upright projected gravity is [0, 0, -1]
    err_sq = float(f.projected_gravity[0] ** 2 + f.projected_gravity[1] ** 2)
    if f.projected_gravity[2] > 0.0:
        err_sq += 2.0  # inverted penalty floor
    return math.exp(-err_sq / (p["std"] ** 2))


@register_reward(
    "upright_coarse",
    kind="reward",
    description="Wide-basin uprightness reward for fall-recovery tasks",
    std=0.6,
)
def upright_coarse(f: RewardFeatures, p: dict[str, Any]) -> float:
    # cos(tilt) = -projected_gravity[2] in [-1, 1]
    err = max(0.0, 1.0 - (-float(f.projected_gravity[2])))
    return math.exp(-(err * err) / (p["std"] ** 2))


@register_reward(
    "delta_upright",
    kind="potential",
    description="Potential-based Δcos(tilt) rising reward (unfarmable: holding pays 0)",
)
def delta_upright(f: RewardFeatures, p: dict[str, Any]) -> float:
    cur_cos = -float(f.projected_gravity[2])
    return float(np.clip(cur_cos - f.prev_upright_cos, -0.5, 0.5))


@register_reward(
    "trunk_height",
    kind="reward",
    description="Track target trunk height z (m)",
    target_z=NOMINAL_STAND_Z,
    std=0.03,
)
def trunk_height(f: RewardFeatures, p: dict[str, Any]) -> float:
    dz = float(f.trunk_pos[2]) - float(p["target_z"])
    return math.exp(-(dz * dz) / (p["std"] ** 2))


@register_reward(
    "leg_pose",
    kind="reward",
    description="Leg joint deviation from STAND2 (excludes head so head commands never fight pose)",
    std_standing=0.15,
    std_walking=0.45,
    cmd_threshold=0.02,
)
def leg_pose(f: RewardFeatures, p: dict[str, Any]) -> float:
    moving = float(np.linalg.norm(f.twist_cmd)) > p["cmd_threshold"]
    std = p["std_walking"] if moving else p["std_standing"]
    diff = f.joint_pos[LEG_JOINT_IDS] - DEFAULT_POSE[LEG_JOINT_IDS]
    return math.exp(-float(np.mean(diff * diff)) / (std * std))


@register_reward(
    "head_pose_tracking",
    kind="reward",
    description="Track commanded 4D head deltas from DEFAULT_POSE",
    std=0.25,
)
def head_pose_tracking(f: RewardFeatures, p: dict[str, Any]) -> float:
    target = DEFAULT_POSE[HEAD_JOINT_IDS] + f.head_cmd
    diff = f.joint_pos[HEAD_JOINT_IDS] - target
    return math.exp(-float(np.mean(diff * diff)) / (p["std"] ** 2))


@register_reward(
    "body_pose_tracking",
    kind="reward",
    description="Track commanded body z, roll, pitch deltas while standing",
    z_std=0.025,
    angle_std=0.15,
)
def body_pose_tracking(f: RewardFeatures, p: dict[str, Any]) -> float:
    target_z = NOMINAL_STAND_Z + float(f.body_cmd[2])
    target_roll = float(f.body_cmd[3])
    target_pitch = float(f.body_cmd[4])
    dz = (float(f.trunk_pos[2]) - target_z) / p["z_std"]
    dr = (f.trunk_rpy[0] - target_roll) / p["angle_std"]
    dp = (f.trunk_rpy[1] - target_pitch) / p["angle_std"]
    return math.exp(-0.5 * (dz * dz + dr * dr + dp * dp))


@register_reward(
    "air_time",
    kind="reward",
    description="Reward clean alternating foot swing air-time in [0.125, 0.300] s when moving",
    threshold_min=0.125,
    threshold_max=0.300,
    cmd_threshold=0.02,
)
def air_time(f: RewardFeatures, p: dict[str, Any]) -> float:
    if float(np.linalg.norm(f.twist_cmd)) < p["cmd_threshold"]:
        return 0.0
    score = 0.0
    for i in range(2):
        if f.foot_just_landed[i]:
            t_air = float(f.foot_last_air_time[i])
            if p["threshold_min"] <= t_air <= p["threshold_max"]:
                score += 1.0
            elif t_air > 0.04:
                score += 0.25 * min(t_air / p["threshold_min"], 1.0)
    return score


@register_reward(
    "foot_clearance",
    kind="reward",
    description="Reward lifting swing foot to target height (2 cm) while moving",
    target_height=0.02,
    std=0.015,
    cmd_threshold=0.02,
)
def foot_clearance(f: RewardFeatures, p: dict[str, Any]) -> float:
    if float(np.linalg.norm(f.twist_cmd)) < p["cmd_threshold"]:
        return 0.0
    score = 0.0
    for i in range(2):
        if not f.foot_contacts[i]:
            err = float(f.foot_heights[i]) - float(p["target_height"])
            score += math.exp(-(err * err) / (p["std"] ** 2))
    return 0.5 * score


@register_reward(
    "stillness_at_zero",
    kind="reward",
    description="Reward calm two-foot stillness when twist command is zero",
    cmd_threshold=0.02,
    vel_std=0.20,
)
def stillness_at_zero(f: RewardFeatures, p: dict[str, Any]) -> float:
    if float(np.linalg.norm(f.twist_cmd)) >= p["cmd_threshold"]:
        return 0.0
    both_planted = 1.0 if (f.foot_contacts[0] and f.foot_contacts[1]) else 0.2
    v2 = float(np.sum(f.lin_vel_body**2) + 0.5 * np.sum(f.ang_vel_body**2))
    return both_planted * math.exp(-v2 / (p["vel_std"] ** 2))


@register_reward(
    "alive",
    kind="reward",
    description="Constant survival bonus per non-terminated step",
)
def alive(f: RewardFeatures, p: dict[str, Any]) -> float:
    return 1.0


# ---------------------------------------------------------------------------
# Skill-specific rewards (bow, one_leg, nod_dance, sit_stand, hop)
# ---------------------------------------------------------------------------


@register_reward(
    "polite_bow",
    kind="reward",
    description="Episodic bow profile: pitch trunk forward smoothly mid-episode, return upright",
    peak_pitch_rad=0.48,
    duration_s=4.0,
    std=0.16,
)
def polite_bow(f: RewardFeatures, p: dict[str, Any]) -> float:
    # Smooth raised-cosine envelope over [0.5s, duration-0.5s]
    t = f.sim_time
    dur = float(p["duration_s"])
    if t < 0.4 or t > dur - 0.4:
        target_pitch = 0.0
    else:
        phase = (t - 0.4) / max(dur - 0.8, 0.2)
        target_pitch = float(p["peak_pitch_rad"]) * 0.5 * (1.0 - math.cos(2.0 * math.pi * phase))
    err = f.trunk_rpy[1] - target_pitch
    planted = 1.0 if (f.foot_contacts[0] and f.foot_contacts[1]) else 0.15
    return planted * math.exp(-(err * err) / (p["std"] ** 2))


@register_reward(
    "one_leg_flamingo",
    kind="reward",
    description="Balance on left foot with right foot lifted >= target_height",
    target_lift=0.035,
    lift_std=0.02,
)
def one_leg_flamingo(f: RewardFeatures, p: dict[str, Any]) -> float:
    left_planted = bool(f.foot_contacts[0])
    right_lifted = not bool(f.foot_contacts[1])
    if not left_planted:
        return 0.0
    h_err = float(f.foot_heights[1]) - float(p["target_lift"])
    lift_score = math.exp(-(h_err * h_err) / (p["lift_std"] ** 2))
    return lift_score if right_lifted else 0.15 * lift_score


@register_reward(
    "nod_dance_rhythm",
    kind="reward",
    description="Rhythmic head-nod and gentle trunk roll sway with both feet planted",
    freq_hz=1.25,
    roll_amp=0.14,
    head_amp=0.35,
    std=0.15,
)
def nod_dance_rhythm(f: RewardFeatures, p: dict[str, Any]) -> float:
    omega = 2.0 * math.pi * float(p["freq_hz"])
    target_roll = float(p["roll_amp"]) * math.sin(omega * f.sim_time)
    target_head_pitch = float(DEFAULT_POSE[6]) + float(p["head_amp"]) * math.sin(
        2.0 * omega * f.sim_time
    )
    err_roll = (f.trunk_rpy[0] - target_roll) / p["std"]
    err_head = (float(f.joint_pos[6]) - target_head_pitch) / (1.5 * p["std"])
    planted = 1.0 if (f.foot_contacts[0] and f.foot_contacts[1]) else 0.1
    return planted * math.exp(-0.5 * (err_roll * err_roll + err_head * err_head))


@register_reward(
    "slewed_sit_stand",
    kind="reward",
    description="Track slewed sit<->stand target pose & height (no-jackpot transition)",
    pose_std=0.35,
    z_std=0.025,
)
def slewed_sit_stand(f: RewardFeatures, p: dict[str, Any]) -> float:
    # f.slew_progress in [0.0=stand, 1.0=sit] slewed at constant rate by env
    alpha = float(np.clip(f.slew_progress, 0.0, 1.0))
    target_q = (1.0 - alpha) * DEFAULT_POSE + alpha * SEATED_POSE
    target_z = (1.0 - alpha) * NOMINAL_STAND_Z + alpha * NOMINAL_SIT_Z
    q_err = float(np.mean((f.joint_pos[LEG_JOINT_IDS] - target_q[LEG_JOINT_IDS]) ** 2))
    z_err = (float(f.trunk_pos[2]) - target_z) ** 2
    r_q = math.exp(-q_err / (p["pose_std"] ** 2))
    r_z = math.exp(-z_err / (p["z_std"] ** 2))
    return 0.5 * (r_q + r_z)


@register_reward(
    "controlled_hop",
    kind="reward",
    description="Reward clean airborne phase mid-episode and planted upright landing",
    hop_window=(0.6, 1.2),
    target_clearance=0.05,
    std=0.03,
)
def controlled_hop(f: RewardFeatures, p: dict[str, Any]) -> float:
    t0, t1 = p["hop_window"]
    in_window = t0 <= f.sim_time <= t1
    if in_window:
        both_air = (not f.foot_contacts[0]) and (not f.foot_contacts[1])
        min_foot_h = float(min(f.foot_heights[0], f.foot_heights[1]))
        h_score = math.exp(-((min_foot_h - p["target_clearance"]) ** 2) / (p["std"] ** 2))
        return h_score if both_air else 0.1 * h_score
    # Outside hop window: both feet firmly planted and upright
    planted = 1.0 if (f.foot_contacts[0] and f.foot_contacts[1]) else 0.0
    dz = float(f.trunk_pos[2]) - NOMINAL_STAND_Z
    return planted * math.exp(-(dz * dz) / (0.03**2))


# ---------------------------------------------------------------------------
# Penalties (ALL return cost >= 0.0 and MUST be paired with weight <= 0.0)
# ---------------------------------------------------------------------------


@register_reward(
    "action_rate_l2",
    kind="penalty",
    description="Squared change in policy action between steps (smoothness)",
)
def action_rate_l2(f: RewardFeatures, p: dict[str, Any]) -> float:
    diff = f.action - f.prev_action
    return float(np.sum(diff * diff))


@register_reward(
    "torque_l2",
    kind="penalty",
    description="Motor torque effort normalized by XL330 firmware stall torque (0.64 Nm)",
)
def torque_l2(f: RewardFeatures, p: dict[str, Any]) -> float:
    norm_tau = f.applied_torque / XL330_MAX_TORQUE
    return float(np.mean(norm_tau * norm_tau))


@register_reward(
    "joint_vel_l2",
    kind="penalty",
    description="Mean squared joint velocity (prevents frantic jitter)",
)
def joint_vel_l2(f: RewardFeatures, p: dict[str, Any]) -> float:
    return float(np.mean(f.joint_vel * f.joint_vel))


@register_reward(
    "lin_vel_z_l2",
    kind="penalty",
    description="Penalize vertical trunk bouncing during walking/standing",
)
def lin_vel_z_l2(f: RewardFeatures, p: dict[str, Any]) -> float:
    return float(f.lin_vel_body[2] ** 2)


@register_reward(
    "ang_vel_xy_l2",
    kind="penalty",
    description="Penalize body roll/pitch angular velocity wobble",
)
def ang_vel_xy_l2(f: RewardFeatures, p: dict[str, Any]) -> float:
    return float(f.ang_vel_body[0] ** 2 + f.ang_vel_body[1] ** 2)


@register_reward(
    "foot_slip",
    kind="penalty",
    description="Penalize planar sliding of stance feet in contact with the ground",
)
def foot_slip(f: RewardFeatures, p: dict[str, Any]) -> float:
    cost = 0.0
    for i in range(2):
        if f.foot_contacts[i]:
            cost += float(f.foot_xy_speeds[i] ** 2)
    return cost


@register_reward(
    "impact_accel_z",
    kind="penalty",
    description="Hardware safety penalty on excessive vertical landing impacts |a_z| > threshold",
    threshold_mps2=25.0,
)
def impact_accel_z(f: RewardFeatures, p: dict[str, Any]) -> float:
    excess = max(0.0, float(f.impact_accel_z) - float(p["threshold_mps2"]))
    return (excess / 25.0) ** 2


@register_reward(
    "self_collision",
    kind="penalty",
    description="Penalty for non-foot body self-collisions",
)
def self_collision(f: RewardFeatures, p: dict[str, Any]) -> float:
    return float(f.self_collision_count)


@register_reward(
    "drift_xy",
    kind="penalty",
    description="Penalize planar drift away from origin for in-place tricks",
)
def drift_xy(f: RewardFeatures, p: dict[str, Any]) -> float:
    return float(f.trunk_pos[0] ** 2 + f.trunk_pos[1] ** 2)


@register_reward(
    "lateral_vel_l2",
    kind="penalty",
    description="Penalize sideways drift during straight-line sprint",
)
def lateral_vel_l2(f: RewardFeatures, p: dict[str, Any]) -> float:
    return float(f.lin_vel_body[1] ** 2)
