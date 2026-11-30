---
tags:
  - microduck
  - pollen-robotics
  - reinforcement-learning
  - onnx
license: apache-2.0
---

# MicroDuck Policy: `ground-pick-colab`

Colab T4 GPU-trained MicroDuck ground pick (beak scoop) policy (Mjlab-GroundPick-Rough-Backlash-MicroDuck, 2250 iters / 110.6M steps).

## Install on a real MicroDuck

```bash
# Install from Hugging Face Hub
sudo robotctl policy load ground_pick <hf-user>/microduck-ground-pick-colab

# Monitor live telemetry & safety
robotctl monitor

# Roll back anytime
sudo robotctl policy reset ground_pick
```

## Contract

- **Schema version**: `2`
- **Observation dim**: `61` (61D shared hot-swap layout, normalizer baked in)
- **Action dim**: `14` (14 XL330 servos @ 50 Hz)
- **Kind**: `episodic` (`entry_pose: standing`)

## Evaluation (BAM M6 XL330)

- **Verdict**: `PASS`
- **Survival rate**: `1.0`
- **Peak torque**: `0.2408 Nm`
- **Peak impact |a_z|**: `24.44 m/s²`
- **p95 CPU latency**: `0.085 ms`

