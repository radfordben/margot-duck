# AGENTS.md — Playbook for AI Coding Agents in `margot-duck`

This repository is a complete local-to-sim2real RL training, evaluation, 3D studio, and hardware deployment environment for the **Pollen Robotics MicroDuck**.

Read this playbook before modifying observations, rewards, physics, or export code.

## Hard Invariants (NEVER break these)

1. **Shared 61D obs / 14D action / 50 Hz ONNX contract (`src/margot_duck/contract.py`)**
   - Obs order is the robot's live hot-swap contract:
     `[base_ang_vel(3), projected_gravity(3), joint_pos_rel(14), joint_vel(14), last_action(14), twist_cmd(3), head_pose_cmd(4), body_pose_cmd(6)]`
   - Never reorder, drop, or add observation dimensions per skill — zero-pad unused command slots.
   - Joint order: `0–4` left leg (`hip_yaw, hip_roll, hip_pitch, knee, ankle`), `5–8` neck/head (`neck_pitch, head_pitch, head_yaw, head_roll`), `9–13` right leg.
   - Action target: `motor_target = DEFAULT_POSE + action * action_scale` (unfiltered 50 Hz; no hidden EMA action filter).

2. **Baked observation normalizer (`src/margot_duck/deployment/export_onnx.py`)**
   - Always export via `export_sb3_to_onnx()` / `uv run margot export`. It bakes `VecNormalize` stats inside the ONNX graph (`actor(normalizer(obs))`) and asserts numerical parity `< 1e-4` against `onnxruntime`.
   - Never hand-convert a checkpoint without its normalizer.

3. **Penalty sign invariant (`src/margot_duck/rewards/registry.py`)**
   - Every `kind="penalty"` function returns a non-negative cost (`>= 0.0`) and MUST carry `weight <= 0.0`.
   - Every `kind="reward"` function returns `>= 0.0` and MUST carry `weight >= 0.0`.
   - `PenaltySignGuard` enforces this statically and at runtime. Never bypass it.

4. **Non-accumulating Domain Randomization (`src/margot_duck/physics/domain_rand.py`)**
   - Always snapshot compile-time MuJoCo defaults once on construction and restore before sampling each episode. Never multiply or add cumulatively across episodes.

5. **BAM M6 + Backlash honesty (`src/margot_duck/physics/bam.py`)**
   - Under BAM, `dof_frictionloss` is computed dynamically every substep from motor + external load; do not randomize static `dof_frictionloss` expecting it to persist — randomize `bam.friction_scale`.
   - On `*_backlash.xml` models, both firmware PD and actor observations read through the passive backlash hinge (`q_enc = q_servo + q_backlash`).

6. **Symmetry only on symmetric skills**
   - Enable `use_symmetry=True` only when left/right reflection preserves the task. Keep `use_symmetry=False` for asymmetric tricks (e.g., `one_leg`, single-foot kicks).

## Reward-Design Rules (learned across `microduck_rl` & community repos)

- **No jackpots**: rate-limit or slew transitions (`slewed_sit_stand`). Never pay an uncapped per-step arrival jackpot that encourages violent slamming.
- **No positive rewards gated on fallen/bad states**: use potential-based progress (`delta_upright` = `Δcos(tilt)`) where rising pays and holding a flop pays zero.
- **Motion-gated locomotion**: use `track_lin_vel_motion_gated` so a walking policy cannot farm alive/upright bonuses by standing frozen (upstream issue #46).
- **Leg-only pose regularizer**: `leg_pose` excludes head joints (`5–8`) so head commands never fight the pose regularizer.
- **Hardware safety shaping**: keep `impact_accel_z` active on dynamic tasks to protect XL330 plastic/metal gears from violent landings.

## Verification Discipline (before claiming a policy works)

1. Run unit & contract tests: `uv run --group dev pytest -v -m "not slow"`
2. Run BAM M6 safety gates: `uv run margot eval <policy.onnx> --suite full`
3. **Render and look**: `uv run margot render <policy.onnx> --out renders/<name>` and inspect `contact_sheet.png` — reward curves alone lie.
4. For recovery/standup claims, use forced spawns (`--spawn face_down|face_up|sitting`) in single unbroken rollouts — never mistake an episode reset teleport for a get-up.
5. Before deploying to real hardware, rehearse in `scripts/duck-sim` (`pollen-robotics/microduck`) and verify Schema-2 manifest validation via `uv run margot publish`.
