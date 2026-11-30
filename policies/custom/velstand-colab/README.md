---
tags:
  - microduck
  - pollen-robotics
  - reinforcement-learning
  - onnx
license: apache-2.0
---

# MicroDuck Policy: `velstand-colab`

Colab L4 GPU-trained MicroDuck velstand policy (Mjlab-VelStand-Rough-Backlash-MicroDuck, 1000 iters / 49.15M steps, walk + quiet stand + yaw + fall recovery).

## Install on a real MicroDuck

```bash
# Install from Hugging Face Hub
sudo robotctl policy load walk <hf-user>/microduck-velstand-colab

# Monitor live telemetry & safety
robotctl monitor

# Roll back anytime
sudo robotctl policy reset walk
```

## Contract

- **Schema version**: `2`
- **Observation dim**: `61` (61D shared hot-swap layout, normalizer baked in)
- **Action dim**: `14` (14 XL330 servos @ 50 Hz)
- **Kind**: `perpetual` (`entry_pose: standing`)

## Evaluation (BAM M6 XL330)

- **Verdict**: `PASS`
- **Survival rate**: `1.0`
- **Peak torque**: `0.1689 Nm`
- **Peak impact |a_z|**: `24.23 m/s²`
- **p95 CPU latency**: `0.164 ms`

