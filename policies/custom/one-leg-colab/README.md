---
tags:
  - microduck
  - pollen-robotics
  - reinforcement-learning
  - onnx
license: apache-2.0
---

# MicroDuck Policy: `one-leg-colab`

Colab T4 warm-started one-leg flamingo balance (BAM M6 + +-1 deg backlash, 140 iters / 6.88M steps; left foot planted 0.2 mm, right foot lifted 21.8 mm mean / 62.8 mm peak, 9/9 BAM M6 PASS).

## Install on a real MicroDuck

```bash
# Install from Hugging Face Hub
sudo robotctl policy add one-leg-colab <hf-user>/microduck-one-leg-colab

# Monitor live telemetry & safety
robotctl monitor

# Roll back anytime
sudo robotctl policy remove one-leg-colab
```

## Contract

- **Schema version**: `2`
- **Observation dim**: `61` (61D shared hot-swap layout, normalizer baked in)
- **Action dim**: `14` (14 XL330 servos @ 50 Hz)
- **Kind**: `episodic` (`entry_pose: standing`)

## Evaluation (BAM M6 XL330)

- **Verdict**: `PASS`
- **Survival rate**: `1.0`
- **Peak torque**: `0.621 Nm`
- **Peak impact |a_z|**: `49.79 m/s²`
- **p95 CPU latency**: `0.14 ms`

