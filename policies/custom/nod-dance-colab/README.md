---
tags:
  - microduck
  - pollen-robotics
  - reinforcement-learning
  - onnx
license: apache-2.0
---

# MicroDuck Policy: `nod-dance-colab`

Colab T4 warm-started rhythmic head-bobbing duck dance (BAM M6 + +-1 deg backlash, 120 iters / 5.9M steps; 12 head-bob cycles in 5s, max tilt 7.2 deg, peak |az| 25.8 m/s^2, 9/9 BAM M6 PASS).

## Install on a real MicroDuck

```bash
# Install from Hugging Face Hub
sudo robotctl policy add nod-dance-colab <hf-user>/microduck-nod-dance-colab

# Monitor live telemetry & safety
robotctl monitor

# Roll back anytime
sudo robotctl policy remove nod-dance-colab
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
- **Peak impact |a_z|**: `25.54 m/s²`
- **p95 CPU latency**: `0.132 ms`

