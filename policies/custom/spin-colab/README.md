---
tags:
  - microduck
  - pollen-robotics
  - reinforcement-learning
  - onnx
license: apache-2.0
---

# MicroDuck Policy: `spin-colab`

Colab T4 warm-started 360-deg CCW in-place pirouette (BAM M6 + +-1 deg backlash, 105 iters / 5.16M steps; 346 deg in 4.0s at 1.51 rad/s, 7.8 deg max tilt, 9/9 BAM M6 PASS).

## Install on a real MicroDuck

```bash
# Install from Hugging Face Hub
sudo robotctl policy load walk <hf-user>/microduck-spin-colab

# Monitor live telemetry & safety
robotctl monitor

# Roll back anytime
sudo robotctl policy reset walk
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
- **Peak impact |a_z|**: `34.09 m/s²`
- **p95 CPU latency**: `0.109 ms`

