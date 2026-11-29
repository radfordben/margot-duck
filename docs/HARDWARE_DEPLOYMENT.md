# Hardware Deployment Playbook — Day-1 Checklist for Your Real MicroDuck

Your MicroDuck arrives in a few weeks. Follow this playbook to prepare before delivery and deploy your custom policies safely on Day 1 without stripping an XL330 gear.

---

## Phase A: Before the Robot Arrives (Do Today)

1. **Bootstrap & verify official policies locally**:
   ```bash
   ./scripts/setup.sh
   uv run margot eval policies/official/velstand.onnx --suite full
   uv run margot studio
   ```
2. **Rehearse against the real Rust `robotd` daemon using `scripts/duck-sim`**:
   Clone `pollen-robotics/microduck` beside your workspace and launch the real daemon against MuJoCo `duck-body`:
   ```bash
   git clone https://github.com/pollen-robotics/microduck.git
   cd microduck
   DUCK_SIM_RL=../margot-duck/.upstream/microduck_rl scripts/duck-sim
   scripts/duck-sim status
   scripts/duck-sim monitor
   ```
   Test our `margot duck` JSON-RPC client against `~/.cache/duck-sim/duck.sock`:
   ```bash
   uv run margot duck health
   uv run margot duck walk --vx 0.15
   uv run margot duck stop
   ```
3. **Set up Google Colab (L4/A100)** with your Google AI Pro compute units for full 4,096-env `microduck_rl` GPU runs (`uv run margot colab velstand`), and optionally run `uv run hf auth login` if you want to share Schema-2 policy bundles on the Hugging Face Hub.

---

## Phase B: Day-1 Unboxing & Health Check

1. **Power on & connect** (Wi-Fi or Bluetooth via `duckctl`, see `pollen-robotics/microduck/docs/robot/duckctl.md`).
2. **Pair your gamepad** (`docs/robot/pair-a-gamepad.md`).
3. **SSH in and run the three mandatory first commands**:
   ```bash
   ssh microduck@microduck.local
   robotctl version          # confirm installed & running daemon versions agree
   robotctl health           # verify battery, temperatures, 50 Hz loop, IMU fusion
   robotctl monitor          # live 3D ASCII pose, joints, ToF, odometry, policy names
   ```
4. **Enable servo Impact Guard before testing custom dynamic policies** (if supported by your servo firmware V3/V4):
   ```bash
   sudo robotctl configure bus.impact_guard true
   ```
   This caps servo current to 1000 mA and softens post-impact holds so a bad fall won't strip gears.

---

## Phase C: Pre-Flight Safety Checklist (Before Loading ANY Custom Policy)

Never load an untested `.onnx` directly onto hardware. Every custom policy MUST pass:

1. **Baked normalizer & parity check** (`uv run margot export` reports `normalizer_baked=True`, `max_parity_err < 1e-4`).
2. **Full BAM M6 safety gate** (`uv run margot eval policy.onnx --suite full` → `PASS` on stand, walk, push, 0–30 ms latency, 6.2 V low battery, and ±1° backlash, with `peak |a_z| < 90 m/s²` and zero NaNs).
3. **Visual inspection** (`uv run margot render policy.onnx --out renders/preflight` — inspect `contact_sheet.png` and `media/preview.mp4`).
4. **Full GPU sim2real training**: Local CPU prototypes are great for gentle standing/pose/head tricks; for full walking, recovery, or acrobatic policies on real floors, retrain on `pollen-robotics/microduck_rl` (`-Backlash-` rough variant) or Isaac Lab 3.0.

---

## Phase D: Deploying & Instant Rollback

### Option 1: Direct SSH Deploy (fastest local iteration)
Hold the robot gently on its stand (or over a soft mat/carpet) during the first swap:
```bash
# Preview exact commands first
uv run margot duck deploy exports/my-walk/policy.onnx --host microduck.local --slot walk --dry-run

# Validate locally, copy via scp, load live into slot, and run robotctl health
uv run margot duck deploy exports/my-walk/policy.onnx --host microduck.local --slot walk
```

### Option 2: Publish Schema-2 Repo to Hugging Face Hub & Install by Name
```bash
# On your laptop:
uv run margot publish runs/bow-v1/policy.onnx \
  --name polite-bow --kind episodic --duration 4.0 \
  --description "Polite bow from standing." \
  --preview runs/bow-v1/render/media/preview.mp4 \
  --repo <your-hf-user>/microduck-polite-bow --push

# On the MicroDuck:
sudo robotctl policy add polite-bow <your-hf-user>/microduck-polite-bow
# Or for a walking gait slot:
sudo robotctl policy load walk <your-hf-user>/microduck-my-walk
```

### Live Telemetry Recording (for Sim2Real Comparison)
Record 50 Hz JSON telemetry during hardware tests:
```bash
robotctl monitor --json --hz 50 > hw_test_run.jsonl
```

### Instant Factory Rollback (if anything feels twitchy or unstable)
```bash
# Reset one slot back to official Pollen Robotics policy
sudo robotctl policy reset walk

# Reset ALL seven slots back to factory defaults
sudo robotctl policy reset

# Remove a community one-shot skill
sudo robotctl policy remove polite-bow
```
