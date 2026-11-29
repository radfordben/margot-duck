# Training Guide — From Laptop Prototype to Real MicroDuck

## 1. Local CPU Prototyping Loop (Mac or Linux, no GPU required)

Use local CPU training to iterate rapidly on reward design, custom tricks, and curricula before spending GPU time.

```bash
# Inspect all 10 built-in skills and 25+ reward terms
uv run margot skills --rewards

# Train a standing or trick policy (fast: 100k-500k steps)
uv run margot train stand --steps 150000 --envs 4 --run-name stand-v1
uv run margot train bow   --steps 300000 --envs 4 --run-name bow-v1

# Train a locomotion policy with ±1° gear backlash enabled
uv run margot train walk  --steps 2000000 --envs 8 --backlash --run-name walk-bl-v1

# Resume a previous run cleanly (preserves VecNormalize stats!)
uv run margot train walk --steps 1000000 --resume runs/walk-bl-v1 --run-name walk-bl-v2
```

Every run writes:
- `runs/<name>/run_meta.json` — skill config, hyperparams, machine facts, timing
- `runs/<name>/metrics.jsonl` — per-rollout return, episode length, `trunk_z`, `tilt_deg`, peak torque, and per-term `diag/<term>` breakdown
- `runs/<name>/tb/` — TensorBoard logs (`uv run tensorboard --logdir runs/`)
- `runs/<name>/model.zip` + `vecnormalize.pkl` — SB3 checkpoint + observation normalizer
- `runs/<name>/policy.onnx` — automatically exported with **normalizer baked in** and parity-verified (`< 1e-4`)!

---

## 2. Creating Your Own Skill

1. **Scaffold a new skill**:
   ```bash
   uv run margot new-skill victory_nod --kind episodic --duration 3.5 \
     --description "Celebratory double head nod with a gentle squat"
   ```
2. **Edit the reward term** in `src/margot_duck/skills/custom/victory_nod.py`:
   - Use physical fields from `RewardFeatures` (`trunk_pos`, `trunk_rpy`, `joint_pos`, `foot_contacts`, `foot_heights`, `applied_torque`, `impact_accel_z`, `sim_time`, `slew_progress`).
   - Follow the **Five Reward Laws**:
     1. Penalties return cost `>= 0` and ALWAYS use `weight <= 0` (`PenaltySignGuard` checks this).
     2. Never reward being in a bad/fallen state — use potential deltas (`delta_upright`) for recovery.
     3. Never create arrival jackpots — slew target transitions (`slew_progress`).
     4. Gate walking tracking on actual motion (`track_lin_vel_motion_gated`) to prevent standing-still local optima.
     5. Keep `impact_accel_z` and `torque_l2` active so the policy respects XL330 servo gears.
3. **Verify before training**:
   ```bash
   uv run --group dev pytest tests/test_skill_victory_nod.py -v
   ```
4. **Train, evaluate, render, and look**:
   ```bash
   uv run margot train victory_nod --steps 300000 --envs 4 --run-name victory-v1
   uv run margot eval runs/victory-v1/policy.onnx --suite full --out runs/victory-v1/eval.json
   uv run margot render runs/victory-v1/policy.onnx --out runs/victory-v1/render
   ```
   Open `runs/victory-v1/render/contact_sheet.png` and `media/preview.mp4`. Never trust reward curves alone!

---

## 3. Promoting a Skill to GPU Sim-to-Real (`microduck_rl` & Hugging Face Jobs)

When a prototyped gait or dynamic maneuver looks great locally, retrain it at **4,096 parallel environments** with full rough terrain, backlash, and BAM M6 randomization using Pollen's official `microduck_rl` stack:

```bash
# Print exact HF Jobs, local CUDA, Arena, and Isaac Lab 3.0 commands + generate mjlab stub
uv run margot mjlab walk --flavor l4x1 --arena --isaac \
  --write-stub exports/mjlab_walk_stub.py
```

### Training on Hugging Face Managed GPUs (no local NVIDIA GPU needed)
```bash
uv run hf auth login   # once
cd .upstream/microduck_rl
uv run train Mjlab-VelStand-Rough-Backlash-MicroDuck \
  --env.scene.num-envs 4096 \
  --agent.max-iterations 3000 \
  --hf-jobs --flavor l4x1
```

### Training in NVIDIA Isaac Lab 3.0 (Rough Terrain & 8×8 ToF Obstacle Avoidance)
```bash
# Rough-terrain backlash walker
uv run isaaclab train --rl_library rsl_rl \
  --task IsaacContrib-Velocity-Rough-MicroDuck \
  --num_envs 4096 presets=backlash

# 8x8 VL53L5CX ToF obstacle avoidance over frozen walker
uv run isaaclab train --rl_library rsl_rl \
  --task IsaacContrib-ObstacleAvoidance-Flat-MicroDuck \
  --num_envs 4096 --max_iterations 3000 presets=backlash
```

---

## 4. Competing in Microduck Arena

Any 61D→14D `.onnx` ≤ 64 MiB can be benchmarked locally and submitted to Pollen Robotics' public **Microduck Arena** (`sprint-2m`, `got-a-talent`, `hill-climb-1m5`, `roller-sprint-2m`, `tug-of-war`, `sock-heist-6m`):

```bash
# Open Pollen's official Arena workshop for a challenge
uv run https://pollen-robotics-microduck-arena.hf.space/workshop.py sprint-2m

# Or package your own Schema-2 bundle from margot-duck and push publicly to HF Hub
uv run margot publish runs/sprint-v1/policy.onnx \
  --name my-sprint --kind perpetual --slot walk \
  --description "Fast straight-line sprint trained with BAM + backlash." \
  --repo <your-hf-user>/microduck-my-sprint --public --push
```
