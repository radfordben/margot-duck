---
tags:
  - microduck
  - pollen-robotics
  - reinforcement-learning
  - onnx
license: apache-2.0
---

# MicroDuck Policy: `kick-right-colab`

Colab T4 GPU-trained MicroDuck right-foot ball kick policy (Mjlab-BallKick-Flat-Backlash-MicroDuck, 2000 iters / 98.3M steps).

## Install on a real MicroDuck

```bash
# Install from Hugging Face Hub
sudo robotctl policy load kick_right <hf-user>/microduck-kick-right-colab

# Monitor live telemetry & safety
robotctl monitor

# Roll back anytime
sudo robotctl policy reset kick_right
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
- **Peak impact |a_z|**: `33.39 m/s²`
- **p95 CPU latency**: `0.108 ms`

