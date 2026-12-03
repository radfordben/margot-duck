---
tags:
  - microduck
  - pollen-robotics
  - reinforcement-learning
  - onnx
license: apache-2.0
---

# MicroDuck Policy: `bow-colab`

Colab T4 warm-started polite forward bow (BAM M6 + +-1 deg backlash, 110 iters / 5.4M steps; neck +0.57 rad, head +0.48 rad, 0.09 Nm hold, 9/9 BAM M6 PASS).

## Install on a real MicroDuck

```bash
# Install from Hugging Face Hub
sudo robotctl policy add bow-colab <hf-user>/microduck-bow-colab

# Monitor live telemetry & safety
robotctl monitor

# Roll back anytime
sudo robotctl policy remove bow-colab
```

## Contract

- **Schema version**: `2`
- **Observation dim**: `61` (61D shared hot-swap layout, normalizer baked in)
- **Action dim**: `14` (14 XL330 servos @ 50 Hz)
- **Kind**: `episodic` (`entry_pose: standing`)

## Evaluation (BAM M6 XL330)

- **Verdict**: `PASS`
- **Survival rate**: `1.0`
- **Peak torque**: `0.2263 Nm`
- **Peak impact |a_z|**: `23.68 m/s²`
- **p95 CPU latency**: `0.129 ms`

