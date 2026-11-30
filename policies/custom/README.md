# Custom MicroDuck policies (`v0.1-trick-pack`)

Vetted Schema-2 MicroDuck ONNX policy bundles trained on Google Colab GPUs (`2,048` parallel `mjlab` environments, shared 61D/14D 50 Hz contract, baked observation normalizers).

## Included bundles

| Bundle | Slot | Kind | Training | Verification notes |
|---|---|---|---|---|
| `velstand-colab/` | `walk` | perpetual | `1,000` iters (`49.15M` steps, L4, warm-start) | 9/9 BAM M6 gates passed, `0.32 s` face-down recovery, low-speed yaw deadzone removed |
| `kick-right-colab/` | `kick_right` | episodic (`2.5 s`) | `2,000` iters (`98.30M` steps, T4) | Quick BAM M6 suite passed; tips backward at `0.84 s` under `16 ms` delay + backlash (resumable checkpoint in release `v0.1-trick-pack`) |
| `ground-pick-colab/` | `ground_pick` | episodic (`4.0 s`) | `2,250` iters (`110.59M` steps, T4) | Quick BAM M6 suite passed; matched official `alpha_ground_pick.onnx` (`min_z 0.093 m`, `end_z 0.116 m`) under `16 ms` delay + backlash |
| `sit-stand-colab/` | `sitstand` | perpetual | `2,750` iters (`135.17M` steps, L4) | Quick BAM M6 suite passed; outperformed official `alpha_sitstand.onnx` (`1.0 deg` standing tilt, `22.2 m/s^2` peak impact) |
| `roulade-colab/` | `roulade` | episodic (`3.5 s`) | `4,000` iters (`196.61M` steps, T4) | Completed full `359.8 deg` forward roll and upright landing (`end_z 0.116 m`, `end_tilt 0.8 deg`) under `16 ms` delay + backlash |
| `s0-colab/` | `s0` (119D->10D) | unified walk + 21 emotions | `600` T2 PPO + `250` DAgger rounds (`41.78M` steps, T4) | `21/21` standing + `21/21` walking + live transitions in BAM M6 + backlash (`leg_rmse 0.0699 rad`, `head_rmse 0.0950 rad`, `max |az| 24.6 m/s^2`) |

## Day-1 hardware deployment

First enable servo Impact Guard on the robot:

```bash
ssh microduck@microduck.local
sudo robotctl configure bus.impact_guard true
```

Deploy any bundle from your laptop (dry-run first, then live load):

```bash
uv run margot duck deploy policies/custom/velstand-colab/policy.onnx --host microduck.local --slot walk --dry-run
uv run margot duck deploy policies/custom/velstand-colab/policy.onnx --host microduck.local --slot walk
```

Swap `--slot` for tricks (`sitstand`, `ground_pick`, `roulade`, `kick_right`). Roll back any slot to the official Pollen Robotics default anytime:

```bash
ssh microduck@microduck.local sudo robotctl policy reset walk
```

Resumable PyTorch checkpoints (`model_*.pt`) are attached to GitHub Release `v0.1-trick-pack` rather than stored in git history.
