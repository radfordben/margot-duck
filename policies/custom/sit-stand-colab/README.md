---
tags:
  - microduck
  - pollen-robotics
  - reinforcement-learning
  - onnx
license: apache-2.0
---

# MicroDuck Policy: `sit-stand-colab`

Colab L4 GPU-trained MicroDuck sit-and-stand policy (Mjlab-SitStand-Rough-Backlash-MicroDuck, 2750 iters / 135.2M steps).

## Install on a real MicroDuck

```bash
# Install from Hugging Face Hub
sudo robotctl policy load sitstand <hf-user>/microduck-sit-stand-colab

# Monitor live telemetry & safety
robotctl monitor

# Roll back anytime
sudo robotctl policy reset sitstand
```

## Contract

- **Schema version**: `2`
- **Observation dim**: `61` (61D shared hot-swap layout, normalizer baked in)
- **Action dim**: `14` (14 XL330 servos @ 50 Hz)
- **Kind**: `perpetual` (`entry_pose: standing`)

## Evaluation (BAM M6 XL330)

- **Verdict**: `PASS`
- **Survival rate**: `1.0`
- **Peak torque**: `0.2318 Nm`
- **Peak impact |a_z|**: `25.43 m/s²`
- **p95 CPU latency**: `0.103 ms`

