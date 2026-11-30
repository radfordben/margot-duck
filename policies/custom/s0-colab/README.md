# Margot S0 (`s0-colab`) — Unified Walking + 21 Emotions

Inspired by Anas Houssaini's `duck-s0` architecture, trained natively for Pollen Robotics MicroDuck (`0.737 kg`, `38%`-mass head, XL330 BAM M6 servos, `±1°` backlash, `16 ms` command delay) via Two-Teacher RL + on-policy DAgger distillation on Google Colab Tesla T4 (`41.78M` total MuJoCo Warp steps, `2.06` compute units).

## Architecture

- **Network**: `119 -> 512 -> 256 -> 128 -> 10` ELU MLP with baked observation normalizer (`910 KB`, `7.15e-7` max ONNX Runtime parity error).
- **Direct head + beak control**: Head (`4` joints) and beak follow the 50 Hz `S0ReferencePlayer` directly; the MLP outputs the `10` leg targets to balance under the moving head and walk.
- **50 Hz reference engine**: `21` emotions x `4` looping takes (`84/84` verified through MuJoCo whole-body IK + dynamic ZMP in `data/s0_references.npz`), `0.50 s` cosine emotion crossfade, `+0.20 s` lookahead, and `0.40 s` standing-to-walking gate.

## CPU MuJoCo BAM M6 + Backlash Verification

- Standing full-body emotions: **`21/21`** (`leg_rmse 0.0699 rad`, `37%` lower than `velstand-colab` `0.1109 rad`)
- Walking while emoting: **`21/21`** (`head_rmse 0.0950 rad`)
- Live 6.0 s transition (`excited -> walk -> angry -> curious`): **PASS** (`max tilt 8.7 deg`, `peak tau 0.411 Nm`, `peak |az| 23.6 m/s^2`)
- Peak hardware loads across all 43 scenarios: `max_tau = 0.551 Nm` (< `0.641 Nm` XL330 cap), `max_|az| = 24.6 m/s^2` (< `90 m/s^2` gate)

## Run locally

```bash
# Launch live 3D Studio (auto-loads s0_student.onnx with 21 emotion buttons + WASD walking)
uv run margot studio --backlash

# Re-run full 21-emotion BAM M6 verification
uv run margot s0 eval policies/custom/s0-colab/s0_student.onnx --backlash

# Render an unbroken 9-emotion + walking tour video and contact sheet
uv run margot s0 render policies/custom/s0-colab/s0_student.onnx --backlash --out renders/s0-tour
```
