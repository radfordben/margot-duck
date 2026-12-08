---
tags:
  - microduck
  - pollen-robotics
  - reinforcement-learning
  - onnx
license: apache-2.0
---

# MicroDuck Policy: `sneak-colab`

Colab T4 warm-started low-crouch stealth duck posture & creep (BAM M6 + +-1 deg backlash, 105 iters / 5.16M steps; drops 36 mm to z=0.082m with level head, 0.57 Nm peak torque, 23.7 m/s^2 max |az|, 9/9 BAM M6 PASS).

## Install on a real MicroDuck

```bash
# Install from Hugging Face Hub
sudo robotctl policy load walk <hf-user>/microduck-sneak-colab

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
- **Peak torque**: `0.4925 Nm`
- **Peak impact |a_z|**: `19.47 m/s²`
- **p95 CPU latency**: `0.098 ms`

