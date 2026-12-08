# tof-nav-colab

High-level 10 Hz VL53L5CX `8x8` ToF obstacle-avoidance navigator (`73D -> 3D` twist command) steering `velstand-colab` / `s0-colab` around cluttered room obstacles.

- Trained `22.28M` steps on Colab T4 (`ORT parity err = 1.19e-7`).
- Full-physics BAM M6 MuJoCo benchmark (12 randomized 5-obstacle arenas): **`83.3%` success** vs `33.3%` heuristic reflex baseline, `0.0%` falls, `12.48 s` mean time to goal.
