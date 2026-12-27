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

### High-Value Additions Worth Building Next
1. **Gemini Robotics ER 2 Visual Director (`src/margot_duck/companion/`)**:
   - Wire `gemini-robotics-er-2-preview` (via `google-genai` Interactions API + `previous_interaction_id`) alongside our existing local YOLO11n detector (`src/margot_duck/companion/vision.py`) and `CompanionAgent`.
   - Use ER 2 for open-vocabulary spatial pointing (`[y, x]` normalized `0..1000` -> head look-at + walk-to target) and multi-step skill orchestration (`do_skill`, `set_emotion`, `set_velocity`), while keeping all commands strictly gated by our deterministic velocity/cliff safety envelope.
   - For real-time voice + camera interaction once hardware arrives, use `gemini-robotics-er-2-streaming-preview` over the Gemini Live API.
2. **Automated Rollout Video QA (`margot eval` / `renders/*.mp4`)**:
   - Feed rendered skill rollout MP4s (`renders/<name>/preview.mp4`) to `gemini-robotics-er-2-preview` using its **moment finding** (`completion_time_seconds`) and **5-bracket progress classification** (`0-20` through `80-100`) to automatically flag visually broken behaviors (e.g., reward hacking, hopping without clearance, or failed recovery) alongside BAM M6 physics gates.
3. **RLDS-Compatible Episode Logging (Future Hardware / Next Robots)**:
   - When recording real MicroDuck camera + joint + command trajectories (or building a follow-on arm/quadruped from **MuJoCo Menagerie** + **`reaf-sim`**), store episodes in RLDS / LeRobot format so data is directly usable for downstream VLA fine-tuning.

## 3. Gemini Robotics ER 2 Operational Notes
- **Restricted API key mandatory**: Unrestricted Gemini API keys return `403 Forbidden`; restrict keys in Google AI Studio.
- **Latency tuning**: Use `thinking_level="low"` or `"medium"` inside live control loops; reserve `"high"` for offline video QA.
- **Pricing**: Free tier available (Google uses data to improve models). Paid tier is \$1.00/1M input and \$5.00/1M output through Dec 31, 2026, increasing to \$2.00/1M input and \$10.00/1M output on Jan 1, 2027.
- **Privacy**: Notify bystanders and blur faces if streaming camera/audio from a physical robot to cloud endpoints.
