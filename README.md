# margot-duck 🦆 — MicroDuck RL Training, Evaluation & Deployment Studio

A complete, modern, end-to-end training, verification, interactive 3D studio, and real-hardware deployment workspace for the **[Pollen Robotics MicroDuck](https://pollen-robotics.com/microduck)** (~25 cm, ~800 g open-source bipedal robot, 14 Dynamixel XL330 servos, IMU, VL53L5CX 8×8 ToF, head camera, 50 Hz ONNX control).

Built from a comprehensive review of the official Pollen Robotics repositories (`microduck`, `microduck_rl`, `microduck-challenges`, `microduck-arena`), partner cookbooks (**NVIDIA Isaac Lab 3.0 + Newton + ToF Obstacle Avoidance**, **PyTorch TorchRL**, **AMD ROCm**), and top community projects across GitHub and X (see [docs/ECOSYSTEM_REVIEW.md](docs/ECOSYSTEM_REVIEW.md)).

![Official Pollen Robotics velstand.onnx verified in margot-duck BAM M6 physics](docs/media/velstand_contact_sheet.jpg)
*Annotated BAM M6 rollout contact sheet (`uv run margot render policies/official/velstand.onnx`) showing upright alternating bipedal gait, foot contacts, trunk height, tilt, and XL330 torque telemetry.*

## Why this workspace exists

| Stage | What you run here | Hardware needed |
|---|---|---|
| **1. Prototype & learn locally** | Declarative skill & reward registry, CPU-MuJoCo + exact **BAM M6 XL330** voltage/friction/backlash physics, SB3 PPO with bilateral symmetry, hierarchical **8×8 ToF obstacle avoidance** | Any Mac or Linux laptop (no CUDA GPU required) |
| **2. Verify honestly before hardware** | Baked-normalizer ONNX export (`<1e-4` parity check), **Hardware Safety Gates** (torque, landing `|a_z|`, 0–30 ms command-latency sweep, low-battery sag, ±1° backlash, forced spawns), headless MP4 + **annotated contact sheets** | Local CPU |
| **3. Scale to full sim-to-real** | Ready-to-run **Google Colab** L4/A100 notebook (`notebooks/microduck_colab_train.ipynb`) and CLI bridge (`margot colab` / `margot mjlab`) for official `pollen-robotics/microduck_rl`, **Microduck Arena**, and **NVIDIA Isaac Lab 3.0** | Google Colab (AI Pro L4/A100) or local NVIDIA GPU |
| **4. Watch & teleop live** | `uv run margot studio` — zero-build FastAPI + Three.js 3D studio streaming real MicroDuck STL meshes, policy hot-swapping, 8×8 ToF heatmap, and 14-servo BAM torque telemetry | Browser |
| **5. Deploy on your real MicroDuck** | Official **Schema-2 `manifest.json`** publisher (Hugging Face Hub or local `scp`) + safe `robotd` JSON-RPC client & one-command `robotctl policy load` / `reset` rollback | Your MicroDuck (or `scripts/duck-sim`) |

---

## Quick start (2 minutes)

Requirements: Python 3.12+, [`uv`](https://docs.astral.sh/uv/), `git`.

```bash
git clone https://github.com/radfordben/margot-duck.git
cd margot-duck
./scripts/setup.sh
```

`setup.sh` installs dependencies via `uv`, clones upstream `pollen-robotics/microduck_rl` into `.upstream/microduck_rl` (for the canonical MJCF models, backlash twins, and STL meshes), downloads the latest official Pollen Robotics policy set (including `velstand.onnx` and `manifest.json`) into `policies/official/`, and checks the environment.

### First commands to run

```bash
# 1. Inspect hardware budget, upstream MJCFs, and official policies
uv run margot info

# 2. Run the full contract + BAM physics + official velstand.onnx test suite
uv run --group dev pytest -v -m "not slow"

# 3. Rehearse Pollen's official velstand.onnx against BAM M6 hardware safety gates
uv run margot eval policies/official/velstand.onnx --suite full --out renders/velstand_eval.json

# 4. Render an MP4 video + AI/human-readable diagnostic contact sheet
uv run margot render policies/official/velstand.onnx --out renders/velstand

# 5. Launch the interactive 3D Studio (hot-swap policies, teleop, shove, 8x8 ToF, torques)
uv run margot studio
```

---

## Teaching your MicroDuck new skills

### Built-in skill catalog (`uv run margot skills --rewards`)

10 ready-to-train skills are built on a TorchRL-inspired **composable reward registry** with an automated **`PenaltySignGuard`** (preventing double-negated penalties from turning into reward hacks):

| Skill | Kind | Symmetry | Description |
|---|---|---|---|
| `stand` | `perpetual` (`stand`) | Yes | Quiet two-foot stand + head & trunk roll/pitch/height steering |
| `walk` | `perpetual` (`walk`) | Yes | Omnidirectional `(vx, vy, vyaw)` gait with motion-gated tracking (prevents standing-still local optimum) |
| `velstand` | `perpetual` (`walk`) | Yes | Unified walk + quiet zero-command standing (official v5+ `robotd` pattern) |
| `sprint` | `perpetual` (`walk`) | Yes | High-speed 2 m sprint tuned for Microduck Arena `sprint-2m` |
| `bow` | `episodic` (4.0 s) | Yes | Polite forward bow and smooth return to upright |
| `one_leg` | `perpetual` (unwind 1.5 s) | No | Flamingo one-legged balance |
| `nod_dance` | `episodic` (4.0 s) | No | Rhythmic head-nod and trunk sway dance |
| `sit_stand` | `scripted` (`sitstand`) | Yes | Slewed sit ↔ stand via `twist.vx` posture flag (no-jackpot ramp) |
| `hop` | `episodic` (2.5 s) | Yes | Controlled vertical hop with strict landing `|a_z|` hardware guard |
| `recover` | `perpetual` (`stand`) | Yes | Fall recovery from forced `face_down`/`face_up`/`sitting` spawns using potential-based `delta_upright` |

### Train, export, evaluate, render, and publish a skill

```bash
# Train locally on CPU (add --backlash for ±1° gear-play robustness)
uv run margot train bow --steps 200000 --envs 4 --run-name bow-v1

# Export with obs normalizer baked in + verified PyTorch/ORT parity (<1e-4)
uv run margot export runs/bow-v1

# Evaluate against BAM M6 hardware safety gates
uv run margot eval runs/bow-v1/policy.onnx --suite full --out runs/bow-v1/eval_report.json

# Visually verify via MP4 + captioned contact sheet
uv run margot render runs/bow-v1/policy.onnx --out runs/bow-v1/render

# Package an official Schema-2 bundle (add --push --repo <you>/microduck-bow to upload to HF Hub)
uv run margot publish runs/bow-v1/policy.onnx \
  --name polite-bow --kind episodic --duration 4.0 \
  --description "Bows smoothly from a two-foot stand and returns upright." \
  --preview runs/bow-v1/render/media/preview.mp4 \
  --out exports/polite-bow
# Generate a standalone interactive HTML learning curve & reward breakdown report
uv run margot report runs/bow-v1 --out renders/bow-v1-report.html
```

### Author your own custom skill in 10 seconds

```bash
uv run margot new-skill spin_wave --kind episodic --duration 3.5 --description "Waves head and spins"
```

This creates `src/margot_duck/skills/custom/spin_wave.py` and `tests/test_skill_spin_wave.py`, automatically registered with `margot skills` and `margot train spin_wave`.

---

## Scaling to GPU on Google Colab (Sim2Real)

Local CPU PPO is ideal for rapid reward/skill prototyping. Before deploying dynamic gaits to physical hardware, train at 4,096 parallel environments with rough terrain and ±1° backlash on a **Google Colab L4 or A100 GPU** (included in Google AI Pro's 200 monthly compute units):

- **Open in Google Colab**: [notebooks/microduck_colab_train.ipynb](https://colab.research.google.com/github/radfordben/margot-duck/blob/main/notebooks/microduck_colab_train.ipynb) (mounts Google Drive for automatic checkpoint sync, runs `mjlab` or `margot train`, exports baked-normalizer ONNX, runs BAM M6 safety gates, and renders `contact_sheet.png`).
- **Or print the notebook URL & `google-colab-cli` command from your terminal**:

```bash
uv run margot colab velstand --gpu L4
uv run margot mjlab walk --gpu L4 --arena --isaac --write-stub exports/mjlab_walk_stub.py
```

---

## Deploying safely to your real MicroDuck

When your MicroDuck arrives (or today using Pollen's official `scripts/duck-sim`):

```bash
# Check robot health via robotd JSON-RPC
uv run margot duck health

# Dry-run or execute a validated SSH deploy with automatic rollback instructions
uv run margot duck deploy exports/polite-bow/policy.onnx --host microduck.local --slot walk --dry-run
```

Read the complete Day-1 hardware onboarding and safety checklist in **[docs/HARDWARE_DEPLOYMENT.md](docs/HARDWARE_DEPLOYMENT.md)**.

---

## Documentation

- **[docs/ECOSYSTEM_REVIEW.md](docs/ECOSYSTEM_REVIEW.md)** — Full review of Pollen's official repos, partner cookbooks (Isaac Lab 3.0, TorchRL, AMD ROCm), and popular community projects on GitHub & X.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — 61D/14D contract, BAM M6 + backlash physics, declarative reward/skill registry, VL53L5CX 8×8 ToF hierarchical navigation, and Studio design.
- **[docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md)** — Reward-design laws, avoiding reward hacking, local CPU vs Google Colab L4/A100 workflows, learning reports, and Microduck Arena guide.
- **[docs/HARDWARE_DEPLOYMENT.md](docs/HARDWARE_DEPLOYMENT.md)** — Pre-arrival prep, Day-1 hardware setup, `duck-sim` rehearsal, `robotctl` policy loading, and safety rollback.
- **[AGENTS.md](AGENTS.md)** — Operating rules and verification discipline for AI coding agents working in this repository.

## License

Apache-2.0. Not affiliated with or endorsed by Pollen Robotics or Hugging Face.
Upstream robot MJCF models and meshes fetched by `setup.sh` retain their upstream `pollen-robotics/microduck_rl` license terms (`LICENSE-MODELS.md`).
