"""10 built-in ready-to-train MicroDuck skills covering locomotion, tricks, and recovery."""

from __future__ import annotations

from margot_duck.skills.base import CommandProfile, SkillSpec, register_skill

register_skill(
    SkillSpec(
        name="stand",
        title="Quiet Stand + Body Pose",
        description="Stable two-foot standing with head & gentle trunk roll/pitch/height steering.",
        model_variant="walk",
        command_profile=CommandProfile(
            mode="body_pose",
            sample_head_pose=True,
            sample_body_pose=True,
            resample_s=(2.0, 4.0),
        ),
        reward_weights={
            "upright": 2.5,
            "trunk_height": 1.5,
            "leg_pose": 1.5,
            "head_pose_tracking": 1.0,
            "body_pose_tracking": 1.0,
            "stillness_at_zero": 1.0,
            "alive": 1.0,
            "action_rate_l2": -0.10,
            "torque_l2": -0.10,
            "ang_vel_xy_l2": -0.05,
            "lin_vel_z_l2": -0.5,
            "drift_xy": -0.5,
        },
        episode_seconds=8.0,
        use_symmetry=True,
        dr_preset="light",
        manifest_kind="perpetual",
        manifest_slot="stand",
        mjlab_task_id="Mjlab-StandUp-Flat-Backlash-MicroDuck",
    )
)

register_skill(
    SkillSpec(
        name="walk",
        title="Omnidirectional Walk",
        description=(
            "Velocity-commanded bipedal walk (vx, vy, vyaw) + head steering with "
            "motion-gated tracking to prevent standing-still local optima."
        ),
        model_variant="walk",
        command_profile=CommandProfile(
            mode="velocity",
            lin_vel_x=(-0.35, 0.35),
            lin_vel_y=(-0.25, 0.25),
            ang_vel_z=(-1.0, 1.0),
            standing_prob=0.10,
            turn_in_place_prob=0.15,
            resample_s=(3.0, 6.0),
            sample_head_pose=True,
        ),
        reward_weights={
            "track_lin_vel_motion_gated": 2.5,
            "track_ang_vel": 2.0,
            "upright": 2.0,
            "leg_pose": 1.0,
            "head_pose_tracking": 0.6,
            "air_time": 2.5,
            "foot_clearance": 1.0,
            "stillness_at_zero": 0.5,
            "alive": 0.5,
            "action_rate_l2": -0.15,
            "torque_l2": -0.05,
            "lin_vel_z_l2": -1.0,
            "ang_vel_xy_l2": -0.05,
            "foot_slip": -0.15,
            "impact_accel_z": -0.25,
        },
        episode_seconds=12.0,
        use_symmetry=True,
        dr_preset="sim2real",
        manifest_kind="perpetual",
        manifest_slot="walk",
        mjlab_task_id="Mjlab-Velocity-Flat-Backlash-MicroDuck",
    )
)

register_skill(
    SkillSpec(
        name="velstand",
        title="Unified Walk + Quiet Stand",
        description=(
            "Official v5+ robotd pattern: single policy that walks cleanly on command "
            "and settles into a quiet, steerable stand at zero twist."
        ),
        model_variant="groundcontact",
        command_profile=CommandProfile(
            mode="velstand",
            lin_vel_x=(-0.35, 0.35),
            lin_vel_y=(-0.25, 0.25),
            ang_vel_z=(-1.0, 1.0),
            standing_prob=0.30,
            turn_in_place_prob=0.15,
            resample_s=(3.0, 6.0),
            sample_head_pose=True,
            sample_body_pose=True,
        ),
        reward_weights={
            "track_lin_vel_motion_gated": 2.5,
            "track_ang_vel": 2.0,
            "upright": 2.2,
            "leg_pose": 1.2,
            "head_pose_tracking": 0.6,
            "body_pose_tracking": 0.4,
            "air_time": 2.5,
            "foot_clearance": 1.0,
            "stillness_at_zero": 1.2,
            "alive": 0.5,
            "action_rate_l2": -0.2,
            "torque_l2": -0.08,
            "lin_vel_z_l2": -1.0,
            "ang_vel_xy_l2": -0.05,
            "foot_slip": -0.15,
            "impact_accel_z": -0.25,
        },
        episode_seconds=12.0,
        use_symmetry=True,
        dr_preset="sim2real",
        manifest_kind="perpetual",
        manifest_slot="walk",
        mjlab_task_id="Mjlab-VelStand-Rough-Backlash-MicroDuck",
    )
)

register_skill(
    SkillSpec(
        name="sprint",
        title="Arena 2m Sprint",
        description="High-speed straight-line forward sprint tuned for Microduck Arena sprint-2m.",
        model_variant="walk",
        command_profile=CommandProfile(
            mode="sprint",
            lin_vel_x=(0.35, 0.60),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(0.0, 0.0),
            standing_prob=0.0,
            turn_in_place_prob=0.0,
            resample_s=(4.0, 8.0),
        ),
        reward_weights={
            "forward_speed": 4.0,
            "track_lin_vel_motion_gated": 1.5,
            "track_ang_vel": 1.5,
            "upright": 1.8,
            "air_time": 2.0,
            "foot_clearance": 0.8,
            "alive": 0.4,
            "action_rate_l2": -0.1,
            "lateral_vel_l2": -1.5,
            "lin_vel_z_l2": -0.8,
            "ang_vel_xy_l2": -0.05,
            "impact_accel_z": -0.2,
        },
        episode_seconds=10.0,
        use_symmetry=True,
        dr_preset="sim2real",
        manifest_kind="perpetual",
        manifest_slot="walk",
        mjlab_task_id="Mjlab-Sprint2m-MicroDuck",
    )
)

register_skill(
    SkillSpec(
        name="bow",
        title="Polite Bow",
        description="Bows forward smoothly from two-foot stand and returns upright (episodic 4s).",
        model_variant="walk",
        command_profile=CommandProfile(mode="zero"),
        reward_weights={
            "polite_bow": 4.0,
            "trunk_height": 0.8,
            "alive": 0.5,
            "action_rate_l2": -0.25,
            "torque_l2": -0.1,
            "ang_vel_xy_l2": -0.08,
            "drift_xy": -0.8,
            "foot_slip": -0.3,
        },
        reward_params={"polite_bow": {"duration_s": 4.0, "peak_pitch_rad": 0.48}},
        episode_seconds=4.0,
        fall_tilt_deg=70.0,
        use_symmetry=True,
        dr_preset="light",
        manifest_kind="episodic",
        manifest_duration_s=4.0,
        manifest_entry_pose="standing",
        mjlab_task_id="Mjlab-Velocity-Flat-Backlash-MicroDuck",
    )
)

register_skill(
    SkillSpec(
        name="one_leg",
        title="Flamingo One-Leg Balance",
        description="Stands calmly on the left foot with right foot lifted >= 3.5 cm.",
        model_variant="walk",
        command_profile=CommandProfile(mode="zero"),
        reward_weights={
            "one_leg_flamingo": 4.0,
            "upright": 2.0,
            "trunk_height": 1.0,
            "alive": 0.5,
            "action_rate_l2": -0.2,
            "torque_l2": -0.1,
            "ang_vel_xy_l2": -0.08,
            "drift_xy": -0.5,
        },
        episode_seconds=6.0,
        use_symmetry=False,  # asymmetric skill!
        dr_preset="light",
        manifest_kind="perpetual",
        manifest_unwind_s=1.5,
        manifest_entry_pose="standing",
        mjlab_task_id="Mjlab-StandUp-Flat-Backlash-MicroDuck",
    )
)

register_skill(
    SkillSpec(
        name="nod_dance",
        title="Happy Head-Nod & Sway Dance",
        description="Rhythmic head nod and side-to-side body sway with both feet planted (4s).",
        model_variant="walk",
        command_profile=CommandProfile(mode="zero"),
        reward_weights={
            "nod_dance_rhythm": 4.0,
            "trunk_height": 1.0,
            "alive": 0.5,
            "action_rate_l2": -0.2,
            "torque_l2": -0.1,
            "drift_xy": -0.8,
            "foot_slip": -0.3,
        },
        episode_seconds=4.0,
        use_symmetry=False,
        dr_preset="light",
        manifest_kind="episodic",
        manifest_duration_s=4.0,
        manifest_entry_pose="standing",
        mjlab_task_id="Mjlab-GotATalent-MicroDuck",
    )
)

register_skill(
    SkillSpec(
        name="sit_stand",
        title="Gentle Sit <-> Stand",
        description="Commanded sit/stand transition via twist.vx posture flag with slewed no-jackpot target.",
        model_variant="groundcontact",
        command_profile=CommandProfile(
            mode="posture_flag",
            resample_s=(3.5, 5.5),
            sample_head_pose=True,
        ),
        reward_weights={
            "slewed_sit_stand": 4.0,
            "upright": 1.8,
            "head_pose_tracking": 0.8,
            "alive": 0.5,
            "action_rate_l2": -0.3,
            "torque_l2": -0.1,
            "impact_accel_z": -0.5,
            "drift_xy": -0.5,
        },
        episode_seconds=10.0,
        min_trunk_z=0.055,
        use_symmetry=True,
        dr_preset="sim2real",
        manifest_kind="scripted",
        manifest_slot="sitstand",
        mjlab_task_id="Mjlab-SitStand-Flat-MicroDuck",
    )
)

register_skill(
    SkillSpec(
        name="hop",
        title="Controlled Vertical Hop",
        description="Two-foot vertical hop with strict landing-impact |a_z| hardware safety guard.",
        model_variant="groundcontact",
        command_profile=CommandProfile(mode="zero"),
        reward_weights={
            "controlled_hop": 4.0,
            "upright": 2.0,
            "alive": 0.4,
            "action_rate_l2": -0.15,
            "torque_l2": -0.08,
            "impact_accel_z": -1.5,
            "drift_xy": -0.5,
        },
        episode_seconds=2.5,
        use_symmetry=True,
        dr_preset="light",
        manifest_kind="episodic",
        manifest_duration_s=2.5,
        manifest_entry_pose="standing",
        mjlab_task_id="Mjlab-Velocity-Flat-Backlash-MicroDuck",
    )
)

register_skill(
    SkillSpec(
        name="recover",
        title="Fall Recovery (Get Up)",
        description=(
            "Stands up from forced prone, supine, and sitting spawns using unfarmable "
            "potential-based delta_upright shaping and two-layer uprightness."
        ),
        model_variant="groundcontact",
        command_profile=CommandProfile(mode="zero"),
        spawn_modes=("face_down", "face_up", "sitting", "standing"),
        reward_weights={
            "delta_upright": 6.0,
            "upright_coarse": 1.5,
            "upright": 2.0,
            "trunk_height": 1.5,
            "leg_pose": 0.6,
            "action_rate_l2": -0.2,
            "torque_l2": -0.05,
            "impact_accel_z": -0.4,
        },
        episode_seconds=8.0,
        terminate_on_fall=False,
        use_symmetry=True,
        dr_preset="sim2real",
        manifest_kind="perpetual",
        manifest_slot="stand",
        mjlab_task_id="Mjlab-StandUp-Rough-Backlash-MicroDuck",
    )
)
