# Architecture — `margot-duck` v2

`margot-duck` is organized into six cleanly separated subsystems sharing one canonical hardware contract (`src/margot_duck/contract.py`).

```
                       ┌──────────────────────────────────────┐
                       │         contract.py (61D/14D)        │
                       │  STAND2 · 50 Hz · Symmetry · MJCFs   │
                       └──────────────────┬───────────────────┘
                                          │
      ┌─────────────────┬─────────────────┼─────────────────┬─────────────────┐
      ▼                 ▼                 ▼                 ▼                 ▼
  physics/          rewards/ &        envs/ &           deployment/       studio/ &
  - bam.py          skills/           training/         - export_onnx.py  hardware/
  - domain_rand.py  - registry.py     - skill_env.py    - manifest.py     - server.py (3D)
  - tof.py (8×8)    - terms.py        - obstacle_nav    - evaluator.py    - robotd_client.py
                    - builtins (10)   - symmetry PPO    - renderer.py
                    - scaffold.py     - mjlab_bridge    - publisher.py
```

## 1. The 61D / 14D Hot-Swap Contract (`contract.py`)

Every policy in the MicroDuck ecosystem — official or community, feedforward (`model_api: 1`) or recurrent LSTM (`model_api: 2`) — obeys the exact same tensor interface at **50 Hz** (`dt = 0.005 s`, `decimation = 4`):

| Slice | Dim | Quantity | Notes |
|---|---|---|---|
| `[0:3]` | 3 | `base_ang_vel` | Body-frame IMU gyro (rad/s) |
| `[3:6]` | 3 | `projected_gravity` | Unit gravity in body frame (upright ≈ `[0, 0, -1]`) |
| `[6:20]` | 14 | `joint_pos_rel` | `q_enc - DEFAULT_POSE` (rad), read *through* backlash |
| `[20:34]` | 14 | `joint_vel` | `dq_enc` (rad/s) |
| `[34:48]` | 14 | `last_action` | Previous 14D policy output |
| `[48:51]` | 3 | `twist_cmd` | `[vx (m/s), vy (m/s), vyaw (rad/s)]` |
| `[51:55]` | 4 | `head_pose_cmd` | `[neck_pitch, head_pitch, head_yaw, head_roll]` deltas |
| `[55:61]` | 6 | `body_pose_cmd` | `[x, y, z, roll, pitch, yaw]` deltas |

**Action output (14D)**: `motor_target = DEFAULT_POSE + action * action_scale` (unfiltered, default `action_scale = 1.0`).

## 2. Physics Fidelity (`physics/`)

- **`BamM6Controller` (`physics/bam.py`)**: Exact CPU MuJoCo port of Rhoban's BAM M6 XL330 model:
  - Firmware P-loop (`kp_fw = 200.0`) → PWM duty cycle → optional current clamp (`1.75 A` XL330 stall limit or `1.0 A` impact guard) → back-EMF DC motor torque.
  - Battery voltage `vin` (`6.5–8.2 V`) with dynamic sag `V_eff = max(6.0, vin - gain * sum|tau|)`.
  - Load-dependent Coulomb + Stribeck + quadratic gearbox friction scaled per episode by `friction_scale`.
  - `DelayBuffer` introducing 3–6 physics steps (15–30 ms) of bus transport lag.
  - Automatic detection of `passive_<joint>_backlash` hinges on `*_backlash.xml` models for true encoder-through-backlash feedback.
  - Optional Numba `@njit` fused kernel with transparent pure-NumPy fallback.
- **`DomainRandomizer` (`physics/domain_rand.py`)**: Snapshots pristine compile-time `body_mass`, `body_inertia`, `body_ipos`, `geom_friction`, and `dof_armature` once on init and restores before every episode so perturbations never accumulate.
- **`VL53L5CXSensor` (`physics/tof.py`)**: 8×8 raycast depth sensor mounted on the head body (45° FOV, 0.12–4.0 m, 15 Hz cached updates, self-body excluded, configurable Gaussian noise and edge dropout).

## 3. Declarative Rewards & Skills (`rewards/`, `skills/`)

- **`@register_reward`** tags every term as `"reward"` (`>= 0`, `weight >= 0`), `"penalty"` (`>= 0`, `weight <= 0`), or `"potential"` (signed Δprogress).
- **`PenaltySignGuard`** validates weights statically when constructing `SkillSpec` AND at runtime on every step.
- **`SkillSpec`** defines a complete behavior as data (model variant, command profile, spawn modes, reward weights, termination rules, Schema-2 manifest fields, and upstream `mjlab` task ID).

## 4. Hierarchical Navigation (`envs/obstacle_nav_env.py`)

Following NVIDIA's Nov 24, 2026 cookbook, `MicroDuckObstacleNavEnv` freezes any 61D→14D walking ONNX policy (e.g., official `velstand.onnx`) at 50 Hz and trains a lightweight 10 Hz high-level policy mapping `[8×8 ToF (64), goal_rel_xy (2), heading_err (1), cur_twist (3), prev_cmd (3)]` → safe `(vx, vy, vyaw)` velocity commands.

## 5. Verification, Export & Publishing (`deployment/`)

1. **`export_sb3_to_onnx`** wraps `VecNormalize` stats directly into `ExportableMicroDuckActor` before `torch.onnx.export` and asserts `max_abs_diff < 1e-4` against `onnxruntime`.
2. **`validate_onnx_policy`** enforces `[batch, 61] → [batch, 14]`, ≤ 64 MiB size, finite outputs, and p95 latency within the 20 ms real-time tick.
3. **`evaluate_policy`** runs BAM M6 safety gates (stand, walk, reverse, turn, push recovery, 0 ms & 30 ms command latency, 6.2 V low battery, ±1° backlash) in single unbroken rollouts with explicit peak torque & `|a_z|` impact checks.
4. **`render_policy_rollout`** produces `media/preview.mp4` and an annotated 3×3 `contact_sheet.png`.
5. **`package_and_publish`** builds an official Schema-2 `manifest.json` bundle + model card `README.md` ready for Hugging Face Hub and `robotctl`.

## 6. Interactive 3D Studio & Hardware Client (`studio/`, `hardware/`)

- **`margot studio`**: Zero-build FastAPI + WebSocket server streaming 30 Hz poses and serving real MicroDuck STL meshes from `.upstream/microduck_rl` into a Three.js browser viewport with live teleop, policy hot-swap, 8×8 ToF heatmap, and 14-servo BAM torque bars.
- **`RobotdClient`**: Safe JSON-RPC 2.0 client for `/run/robotd.sock` (real duck) or `~/.cache/duck-sim/duck.sock` (`duck-sim`), enforcing hard speed-envelope validation before every command.
