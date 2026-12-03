---
tags:
  - microduck
  - pollen-robotics
  - reinforcement-learning
  - onnx
license: apache-2.0
---

# MicroDuck Policy: `hop-colab`

Colab T4 warm-started upright two-foot hop (BAM M6 + +-1 deg backlash, 140 iters / 6.88M steps; 24 hops to 26.3 mm clearance in 5s, upright neck, peak |az| 75.0 m/s^2, BAM M6 PASS; note latency_0ms fell at 1.74s).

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
- **Peak impact |a_z|**: `64.66 m/s²`
- **p95 CPU latency**: `0.107 ms`

