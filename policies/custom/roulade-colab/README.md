---
tags:
  - microduck
  - pollen-robotics
  - reinforcement-learning
  - onnx
license: apache-2.0
---

# MicroDuck Policy: `roulade-colab`

Colab T4 GPU-trained MicroDuck forward somersault (roulade) policy (Mjlab-Roulade-Flat-MicroDuck, 4000 iters / 196.6M steps).

## Install on a real MicroDuck

```bash
# Install from Hugging Face Hub
sudo robotctl policy load roulade <hf-user>/microduck-roulade-colab

# Monitor live telemetry & safety
robotctl monitor

# Roll back anytime
sudo robotctl policy reset roulade
```

## Contract

- **Schema version**: `2`
- **Observation dim**: `61` (61D shared hot-swap layout, normalizer baked in)
- **Action dim**: `14` (14 XL330 servos @ 50 Hz)
- **Kind**: `episodic` (`entry_pose: standing`)

## Evaluation (BAM M6 XL330)

- **Verdict**: `FAIL`
- **Survival rate**: `0.0`
- **Peak torque**: `0.6405 Nm`
- **Peak impact |a_z|**: `21.06 m/s²`
- **p95 CPU latency**: `0.137 ms`

