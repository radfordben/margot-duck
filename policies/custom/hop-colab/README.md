---
tags:
  - microduck
  - pollen-robotics
  - reinforcement-learning
  - onnx
license: apache-2.0
---

# MicroDuck Policy: `hop-colab`

Colab T4 warm-started bounding hop prototype (SIM-ONLY WARN: 8/9 full BAM M6; 14 two-foot hops to 33.8 mm clearance in 5s, bounds forward at ~0.45 m/s with neck tucked, peak |az| 90.8 m/s^2, fell on latency_0ms).

## Install on a real MicroDuck

```bash
# Install from Hugging Face Hub
sudo robotctl policy add hop-colab <hf-user>/microduck-hop-colab

# Monitor live telemetry & safety
robotctl monitor

# Roll back anytime
sudo robotctl policy remove hop-colab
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
- **Peak impact |a_z|**: `84.37 m/s²`
- **p95 CPU latency**: `0.081 ms`

