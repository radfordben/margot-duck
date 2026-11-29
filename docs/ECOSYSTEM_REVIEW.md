# Pollen Robotics MicroDuck Ecosystem Review (November 2026)

This document summarizes our comprehensive review of the official Pollen Robotics repositories, official partner cookbooks, and top community repositories on GitHub and X that informed the design of **`margot-duck` v2**.

---

## 1. Official Pollen Robotics Repositories & Hub Assets

### `pollen-robotics/microduck` (Onboard Software & Hardware Runtime)
- **Architecture**: Pure Rust workspace running on the MicroDuck's Rockchip RK3566 Linux SBC.
  - `robotd` owns the 50 Hz control loop, Dynamixel XL330 servo bus, safety clamps, fall→limp reflex, battery cutoff, and live ONNX hot-swapping.
  - `tofd` serves the 8×8 VL53L5CX Time-of-Flight depth sensor at 15 Hz; `mediad` streams head camera video over WebRTC; `padd` reads gamepads; `btd` handles Bluetooth (`duckctl`); `autod` runs onboard autonomy; `updaterd` manages signed releases and policy downloads.
  - All clients talk over one **JSON-RPC 2.0 Unix-socket contract** (`/run/robotd.sock`).
- **Simulated Duck (`scripts/duck-sim`)**: Runs the real unmodified Rust `robotd` + `tofd` + `robotctl` against `duck-body` (CPU MuJoCo + BAM over TCP port 7801), letting you rehearse IPC, policy swaps, and telemetry before touching hardware.
- **Policy Channel & Schema 2 Manifest (`docs/policy-manifest.md`)**:
  - Single-policy Hugging Face Hub repos ship `policy.onnx` (≤ 64 MiB), `manifest.json` (`schema_version: 2`, `model_api: 1|2`, `obs_len: 61`, `action_len: 14`, `robot`, `kind`, `entry_pose: "standing"|"seated"`, `duration_s`/`unwind_s`, `command.encoding: "constant"`), and optional `media/preview.mp4`.
  - Installed directly on the robot with `sudo robotctl policy load <slot> <user>/<repo>` (gaits) or `sudo robotctl policy add <name> <user>/<repo>` (one-shot skills), and undone with `sudo robotctl policy reset`.
  - `robotd` enforces **Impact Guard** (`bus.impact_guard`, 1000 mA servo current limit on V3/V4 ROBOTIS firmware) to protect XL330 gears during falls.

### `pollen-robotics/microduck_rl` (Official Sim2Real RL Training Stack)
- Built on **`mjlab==1.3.0`** (MuJoCo Warp + RSL-RL PPO) + **Rhoban BAM M6 XL330 actuator model** (`FrictionDRBamActuator`, `BacklashEncoderBamActuator`).
- **Why BAM matters**: At 800 g with XL330 servos, actuator dynamics are most of the sim-to-real gap. BAM models voltage control (`kp_fw=200`), back-EMF, battery voltage (6.5–8.2 V) with load-dependent sag (`V_drop = gain * sum|tau|`, floored at 6.0 V), 3–6 step command delay, and load-dependent Coulomb/Stribeck/quadratic gearbox friction.
- **Backlash Twin Models (`-Backlash-`)**: Adds ±1° (2° total) serial gear-play hinges (`passive_<joint>_backlash`) per servo with encoder-through-backlash feedback (`q_enc = q_servo + q_backlash`).
- **Unified `velstand.onnx` (v5 → v9)**: Replaced separate walk + stand policies with a single rough-terrain backlash-trained policy that walks smoothly and stands calmly with steerable trunk roll/pitch at zero command.
- **Cloud GPU training (`--hf-jobs`)**: Submits local checkouts directly to Hugging Face managed GPUs (`l4x1`, `a10g-large`, `a100-large`) with persistent `uv` cache buckets and 60 s checkpoint uploads.
- **Key Playbook Lessons (`microduck_rl/AGENTS.md`)**:
  - Observation normalizer MUST be baked inside the ONNX graph (`actor(normalizer(obs))`).
  - Penalty sign bugs bit four environments; enforce `Episode_Reward/<penalty> <= 0` automatically.
  - Domain randomization must never accumulate across resets.
  - Use slewed targets (no arrival jackpots) and potential-based `Δcos(tilt)` for recovery.

### `pollen-robotics/microduck-challenges`, `microduck-arena`, & `microduck_emotions`
- **Microduck Arena**: Server-side deterministic MuJoCo + BAM leaderboard across 6 events (`sprint-2m`, `got-a-talent`, `hill-climb-1m5`, `roller-sprint-2m`, `tug-of-war`, `sock-heist-6m`). Accepts any 61D→14D `.onnx` ≤ 64 MiB.
- **`microduck_emotions`**: 14 expressive emotional animations + Python voice synthesizer for expressive MicroDuck behaviors.
- **`pollen-robotics/microduck-policies` (HF Hub)**: Official v9 policy distribution (`velstand.onnx`, `alpha_walking.onnx`, `alpha_stand.onnx`, `alpha_sitstand.onnx`, `alpha_ground_pick.onnx`, `ball_kick_left/right.onnx`, `roulade.onnx`, `roller.onnx`, `roller_crouch.onnx`, `manifest.json`).

---

## 2. Official Partner Cookbooks (Oct–Nov 2026)

| Source | Focus | Key Takeaways Adopted in `margot-duck` |
|---|---|---|
| **NVIDIA + HF: Microduck with Isaac Lab 3.0** (Oct 21, 2026) | GPU-parallel locomotion with Newton MJWarp + BAM + Backlash (`presets=backlash`), ONNX export, Arena submission, real-robot `robotctl` deploy | Exact backlash preset alignment, hardware deploy & rollback commands, Isaac Lab 3.0 command bridge |
| **NVIDIA + HF: Microduck Obstacle Avoidance** (Nov 24, 2026) | **Hierarchical control**: keep walking ONNX policy **frozen**, train a separate navigation controller reading the **8×8 VL53L5CX ToF sensor** (15 Hz, 45° FOV, 0.12–4.0 m) to output `(vx, vy, vyaw)` commands | Implemented directly in `physics/tof.py` (`VL53L5CXSensor`) and `envs/obstacle_nav_env.py` (`MicroDuckObstacleNavEnv`) |
| **PyTorch TorchRL MicroDuck Tutorial** | **"Tasks as data, rewards as a registry"**: composable `@register_reward` registry, declarative task configs, per-term diagnostics (`diag/<term>`), clean backend separation | Adopted as the core architecture of `rewards/registry.py` and `skills/base.py` |
| **AMD ROCm AI Developer Hub Notebook** (Nov 6, 2026) | Beginner-to-intermediate walkthrough of 14-D continuous PPO locomotion, reward balancing, and visual inspection | Clear CLI workflows and per-term reward telemetry |

---

## 3. Popular Community Repositories (GitHub & X)

Reviewed via `joeynyc/awesome-microduck` (230+★ curated index) and direct source inspection:

1. **`jonathanhawkins/microduck-lab` (171★)**: Proved CPU-MuJoCo + Numba BAM M6 + SB3 PPO gives rapid minutes-long local prototyping on ordinary Apple Silicon / Linux laptops without CUDA, and pioneered **annotated frame contact sheets** so both humans and AI agents visually inspect rollouts rather than trusting reward curves.
2. **`Vottivott/microduck-playground` (163★)**: Reproducible RL experiment folders (parkour, long jump, chimney climb, backflip) with compact machine-readable evaluation records and explicit hardware-safety warnings on violent landings.
3. **`notwitcheer/microduck-lab`**: Highlighted critical verification pitfalls:
   - **Forced spawns** (`face_down`, `face_up`, `sitting`) are mandatory to prove recovery skills.
   - **Reset-aware scoring**: mid-clip environment resets look like teleports to standing height in naive logs — never confuse a reset with a real recovery!
   - **Direct `robotd` JSON-RPC client** (`duck-intents`) with hard velocity-envelope validation (`vx ±0.4`, `vy ±0.3`, `vyaw ±1.0`).
   - Rough-terrain ground-height ray-scan fixes for pyramid stairs/slopes.
4. **`Lulzx/microduck-backflip`**: Hardware safety gate discipline — checking peak torque, peak vertical landing acceleration `|a_z|`, joint margins, and command-latency tolerance before calling a dynamic maneuver safe.
5. **`Qi-hub-dot/microduck-locomotion-diagnosis`**: Diagnosed upstream issue #46 (walking policies converging to standing still) and showed motion-gated velocity tracking fixes the local optimum (`track_lin_vel_motion_gated` in `rewards/terms.py`).
6. **`reble2421/microduck-acrobatics`**: Demonstrated that command-delay sweeps (0–30 ms) in CPU MuJoCo + BAM catch latency-brittle policies (e.g., head-spin stalling below 5 ms) — built into `deployment/evaluator.py`.
7. **`bsprenger/microduck-rl-torch` (37★)**: Clean `Makefile` workflow, device portability, and parity tests against official shipped policies.
8. **`microai-lab/microduck-studio` (54★)** & **`rokbenko/quackd` (300★)**: Live browser studio UX for teleop, 8×8 ToF visualization, IMU/joint/torque monitoring, and policy hot-swapping — synthesized into our zero-build `margot studio` FastAPI + Three.js server.
9. **Other notable community directions**: `BrouthenKamel/lerobot_microduck` (LeRobot ACT + DAgger from head camera), `noahfarr/microdux` (JAX/MJX port), `tailong-wu/microduck-mjbatch` (C++ threaded CPU batching), `tomomimu12345/microduck-dance` (music-to-dance retargeting).
