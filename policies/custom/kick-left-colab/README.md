---
tags:
  - microduck
  - pollen-robotics
  - reinforcement-learning
  - onnx
license: apache-2.0
---

# MicroDuck Policy: `kick-left-colab`

Exact sagittal symmetry mirror of 98.3M-step Colab T4 ball-kick policy (left foot swings +94 mm forward while right foot plants; 9/9 BAM M6 PASS, 3.81e-6 L/R parity).

## Install on a real MicroDuck

```bash
# Install from Hugging Face Hub
sudo robotctl policy load kick_left <hf-user>/microduck-kick-left-colab

# Monitor live telemetry & safety
robotctl monitor

# Roll back anytime
sudo robotctl policy reset kick_left
```

## Contract

- **Schema version**: `2`
- **Observation dim**: `61` (61D shared hot-swap layout, normalizer baked in)
- **Action dim**: `14` (14 XL330 servos @ 50 Hz)
- **Kind**: `episodic` (`entry_pose: standing`)

## Evaluation (BAM M6 XL330)

- **Verdict**: `PASS`
- **Survival rate**: `1.0`
- **Peak torque**: `0.6405 Nm`
- **Peak impact |a_z|**: `33.03 m/s²`
- **p95 CPU latency**: `0.105 ms`

