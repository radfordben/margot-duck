---
tags:
  - microduck
  - pollen-robotics
  - reinforcement-learning
  - onnx
license: apache-2.0
---

# MicroDuck Policy: `sprint-colab`

Colab T4 warm-started high-speed sprint gait (BAM M6 + +-1 deg backlash, 110 iters / 5.4M steps; +0.474 m/s at cmd_vx=0.50 m/s, 9/9 BAM M6 PASS).

## Install on a real MicroDuck

```bash
# Install from Hugging Face Hub
sudo robotctl policy load walk <hf-user>/microduck-sprint-colab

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
- **Peak torque**: `0.5607 Nm`
- **Peak impact |a_z|**: `45.98 m/s²`
- **p95 CPU latency**: `0.148 ms`

