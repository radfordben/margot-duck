# Google DeepMind Robotics Stack — Technical Audit & MargotDuck Roadmap

> Source thread audited: `https://x.com/gippp69/status/2136794493215002818` (verified directly against live GitHub API metadata and official Google DeepMind / AI Studio documentation on December 27, 2026).

## 1. Ground-Truth Audit of All 10 Links

Not everything advertised as "open sourced for \$0" in the post is actually open-weight or maintained. Below is the verified state of every link:

| # | Resource | Verified Status (Dec 2026) | License / Access | Relevance to MargotDuck |
|---|---|---|---|---|
| 1 | [Gemini Robotics Models](https://deepmind.google/models/gemini-robotics) | **Proprietary / Gated VLAs** (`Gemini Robotics 2.5`, `On-Device 2`) + public `ER 2` VLM | Waitlist (Trusted Testers) for VLAs; public API for ER 2 | Track waitlist for future arm/humanoid VLA projects; use ER 2 today |
| 2 | [Gemini Robotics ER 2 API Docs](https://ai.google.dev/gemini-api/docs/robotics-overview) | **Active public preview** (`gemini-robotics-er-2-preview`, `gemini-robotics-er-2-streaming-preview`; ER 1.6 deprecated Aug 31, 2026) | Gemini Developer API (Free tier + Paid tier) | **High — immediate fit** for vision-grounded Companion orchestration & automated MP4 rollout grading |
| 3 | [Gemini Robotics SDK (`safari-sdk`)](https://github.com/google-deepmind/gemini-robotics-sdk) | Active (648 stars, pushed Dec 2, 2026) | Apache-2.0 code, but serving/eval/finetune require Trusted Tester access | Reference pattern for C++ episode logging and VLA serving architecture |
| 4 | [MuJoCo](https://github.com/google-deepmind/mujoco) | Active (19,303 stars, pushed Dec 23, 2026) | Apache-2.0 | **Already core to MargotDuck** (native BAM M6 + backlash sim & client-side browser MuJoCo WASM) |
| 5 | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) | Active (4,707 stars, pushed Dec 22, 2026) | Mixed per-robot OSS | Gold-standard MJCF authoring reference & ready robot library for future quadruped/arm/humanoid builds |
| 6 | [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) (+ [`reaf-sim`](https://github.com/google-deepmind/reaf-sim)) | Active (2,439 stars, pushed Dec 23, 2026) | Apache-2.0 | Reference sim-to-real locomotion/manipulation tasks now built on `reaf-sim` + MuJoCo + MJWarp |
| 7 | [MuJoCo Warp (MJWarp)](https://github.com/google-deepmind/mujoco_warp) (part of [`newton`](https://github.com/newton-physics/newton)) | Active (1,751 stars, pushed Dec 23, 2026) | Apache-2.0 | **Already powering MargotDuck's Colab GPU training** via `mjlab` |
| 8 | [`dm_robotics`](https://github.com/google-deepmind/dm_robotics) | **ARCHIVED** (v0.10.0, Py 3.8–3.10 only) | Apache-2.0 (unmaintained) | **Skip as dependency**; read-only reference for QP Cartesian control |
| 9 | [`robotics_transformer` (RT-1)](https://github.com/google-research/robotics_transformer) | **ARCHIVED** (Jan 2024, TensorFlow + Bazel) | Apache-2.0 (unmaintained) | **Skip as dependency**; historical architecture reference only |
| 10 | [Open X-Embodiment](https://github.com/google-deepmind/open_x_embodiment) | Active (2,128 stars, pushed Dec 3, 2026) | Apache-2.0 / RLDS | Adopt RLDS episode schema if logging real hardware trajectories for future VLA fine-tuning |

Also discovered inside the linked documentation:
- [`google-gemini/robotics-samples`](https://github.com/google-gemini/robotics-samples) (Apache-2.0): Official runnable `gemini_robotics_er.ipynb` cookbooks.
- [`google-deepmind/reaf-sim`](https://github.com/google-deepmind/reaf-sim) (Apache-2.0): New native MuJoCo environment authoring layer underneath MuJoCo Playground.
- [`newton-physics/newton`](https://github.com/newton-physics/newton) (6,269 stars, Apache-2.0): DeepMind + NVIDIA open GPU physics umbrella around MuJoCo Warp.

## 2. What MargotDuck Already Has vs. Highest-Value Integrations Next

### Already Implemented in `margot-duck`
- **MuJoCo + BAM M6 + Backlash** (`src/margot_duck/physics/bam.py`) and **browser MuJoCo WASM + ONNX Runtime Web** (`firebase_public/wasm-sim.js`).
- **MuJoCo Warp GPU RL** via `mjlab` Colab scripts (`scripts/colab_skill_train.py`, `scripts/colab_s0_train.py`).
- **Deterministic Hardware Safety Layer** (`src/margot_duck/hardware/safety.py`, `src/margot_duck/hardware/mcp_server.py`) with velocity clamps, ToF cliff guard, shadow ONNX verification, and `robotd` JSON-RPC 2.0 rehearsal.

### Implemented DeepMind Stack Additions
1. **Gemini Robotics ER 2 Visual Director (`src/margot_duck/companion/gemini_er.py`)**:
   - Uses `gemini-robotics-er-2-preview` (and exposes `gemini-robotics-er-2-streaming-preview` for Live API voice and camera streaming) over the Google GenAI Interactions API with `previous_interaction_id` multi-step tool chaining.
   - Maps open-vocabulary spatial points (`[y, x]` normalized `0..1000`) to clamped 4-DOF head look-at poses (`HEAD_CMD_FULL_RANGES`) and bounded approach twist (`clamp_twist` + VL53L5CX cliff guard).
   - Wired into `CompanionAgent`, Hub API (`POST /api/companion/er2/config`, `POST /api/companion/er2/point`), and CLI: `uv run margot companion er2-point <image> --prompt "red ball" --approach`.
2. **Automated Rollout Video QA (`src/margot_duck/deployment/video_judge.py`)**:
   - Evaluates rollout MP4s (`media/preview.mp4`) or contact sheets with `gemini-robotics-er-2-preview` moment finding (`completion_time_seconds`), 5-bracket progress classification (`0-20` through `80-100`), and reward-hacking detection.
   - Conservatively fuses visual verdicts with BAM M6 `eval_report.json` so reward-hacking suspicion or visual `FAIL` always downgrades a passing physics report.
   - CLI: `uv run margot eval-video policies/custom/bow-colab --save`.
3. **RLDS / Open X-Embodiment Episode Logger (`src/margot_duck/data/rlds_logger.py`)**:
   - Records 50 Hz MicroDuck trajectories with standard RLDS step flags (`is_first`, `is_last`, `is_terminal`, `reward`, `discount`), unpacked 61D observation fields, 14D actions, optional RGB images and 8x8 ToF grids, and `dataset_info.json`.
   - Zero mandatory TensorFlow dependency (compressed `.npz` + `.json` storage with optional `export_episode_to_tfrecord()` helper) and strict invariant validation (`validate_rlds_episode()`).
   - CLI: `uv run margot record-rlds policies/custom/velstand-colab --out datasets/rlds --episodes 2 --instruction "walk forward smoothly"`.

## 3. Gemini Robotics ER 2 Operational Notes
- **Restricted API key mandatory**: Unrestricted Gemini API keys return `403 Forbidden`; restrict keys in Google AI Studio.
- **Latency tuning**: Use `thinking_level="low"` or `"medium"` inside live control loops; reserve `"high"` for offline video QA.
- **Pricing**: Free tier available (Google uses data to improve models). Paid tier is \$1.00/1M input and \$5.00/1M output through Dec 31, 2026, increasing to \$2.00/1M input and \$10.00/1M output on Jan 1, 2027.
- **Privacy**: Notify bystanders and blur faces if streaming camera/audio from a physical robot to cloud endpoints.
