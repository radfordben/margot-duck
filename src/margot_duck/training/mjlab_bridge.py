"""Sim-to-Real GPU & Cloud Bridge: mjlab (MuJoCo Warp), HF Jobs, Isaac Lab 3.0, and Arena.

Local CPU prototyping in `margot-duck` is for rapid iteration on reward design,
curricula, and new skills. When a skill is ready for full hardware sim-to-real
scale (4,096-16,384 parallel GPU envs with rough terrain + backlash + full BAM DR),
this module generates the exact commands and mjlab task configs to run on:
  1. Local NVIDIA CUDA GPU (`pollen-robotics/microduck_rl` via mjlab)
  2. Hugging Face Managed GPUs (`--hf-jobs --flavor l4x1 | a10g-large | a100-large`)
  3. Microduck Arena Challenges (`pollen-robotics/microduck-challenges`)
  4. NVIDIA Isaac Lab 3.0 + Newton (locomotion & VL53L5CX ToF obstacle avoidance)
"""

from __future__ import annotations

from margot_duck.contract import get_microduck_rl_dir
from margot_duck.skills.base import SkillSpec, get_skill


def hf_jobs_train_command(
    skill_name: str,
    *,
    num_envs: int = 4096,
    max_iterations: int = 3000,
    flavor: str = "l4x1",
    use_hf_jobs: bool = True,
    run_name: str | None = None,
) -> str:
    """Return the exact upstream `microduck_rl` GPU/HF-Jobs training command for a skill."""
    spec = get_skill(skill_name)
    rl_dir = get_microduck_rl_dir()
    parts = [
        f"cd {rl_dir} && uv run train {spec.mjlab_task_id}",
        f"--env.scene.num-envs {num_envs}",
        f"--agent.max-iterations {max_iterations}",
    ]
    if run_name:
        parts.append(f"--agent.run-name {run_name}")
    if use_hf_jobs:
        parts.extend(["--hf-jobs", f"--flavor {flavor}"])
    return " \\\n  ".join(parts)


def generate_mjlab_task_stub(skill: str | SkillSpec) -> str:
    """Generate a drop-in mjlab task cfg snippet mirroring a local Margot skill."""
    spec = get_skill(skill) if isinstance(skill, str) else skill
    weights_lines = "\n".join(
        f'    # {k}: {v:+.3f}' for k, v in spec.reward_weights.items()
    )
    return f'''"""Auto-scaffolded mjlab GPU sim-to-real env cfg for skill '{spec.name}'.

Drop into `microduck_rl/src/mjlab_microduck/tasks/microduck_{spec.name}_env_cfg.py`,
register in `tasks/__init__.py`, and train on GPU or Hugging Face Jobs (`--hf-jobs`).
"""

from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
)
from mjlab_microduck.tasks.backlash import make_backlash_variant


def make_microduck_{spec.name}_env_cfg(play: bool = False, rough: bool = False):
    """GPU sim2real port of margot-duck skill `{spec.name}` ({spec.title})."""
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)
    cfg.episode_length_s = {spec.episode_seconds}

    # Reward profile prototyped locally in margot-duck (verify penalty signs <= 0):
{weights_lines}

    return cfg


def make_microduck_{spec.name}_backlash_env_cfg(play: bool = False, rough: bool = False):
    return make_backlash_variant(make_microduck_{spec.name}_env_cfg(play=play, rough=rough))
'''


def arena_commands() -> dict[str, dict[str, str]]:
    """Commands for all 6 official Pollen Robotics Microduck Arena challenges."""
    events = [
        ("sprint-2m", "Mjlab-Sprint2m-MicroDuck", "2 m straight-line speed race"),
        ("got-a-talent", "Mjlab-GotATalent-MicroDuck", "20 s stage performance / troupe"),
        ("hill-climb-1m5", "Mjlab-HillClimb1m5-MicroDuck", "1.5 m uphill climb"),
        ("roller-sprint-2m", "Mjlab-RollerSprint2m-MicroDuck", "2 m roller-skate sprint"),
        ("tug-of-war", "Mjlab-TugOfWar-MicroDuck", "1v1 tug-of-war duel over a pit"),
        ("sock-heist-6m", "Mjlab-SockHeist6m-MicroDuck", "6 m red-light / green-light heist"),
    ]
    out: dict[str, dict[str, str]] = {}
    for slug, task_id, desc in events:
        out[slug] = {
            "task_id": task_id,
            "description": desc,
            "workshop": f"uv run https://pollen-robotics-microduck-arena.hf.space/workshop.py {slug}",
            "score_local": f"uv run --group workshop arena score policy.onnx --event {slug}",
            "publish_enter": (
                f"uv run publish --onnx policy.onnx --repo <hf-user>/microduck-{slug} "
                f"--kind perpetual --no-private --enter --event {slug}"
            ),
        }
    return out


def isaac_lab_commands() -> dict[str, str]:
    """Commands for NVIDIA's official Isaac Lab 3.0 + Newton MicroDuck cookbooks."""
    return {
        "install": (
            "git clone --branch main https://github.com/isaac-sim/IsaacLab.git && "
            "cd IsaacLab && uv sync"
        ),
        "train_walk_rough_backlash": (
            "uv run isaaclab train --rl_library rsl_rl "
            "--task IsaacContrib-Velocity-Rough-MicroDuck --num_envs 4096 presets=backlash"
        ),
        "play_and_export": (
            "uv run isaaclab play --rl_library rsl_rl "
            "--task IsaacContrib-Velocity-Rough-MicroDuck --checkpoint latest "
            "--num_envs 16 --viz newton_gl presets=backlash"
        ),
        "train_tof_obstacle_avoidance": (
            "git clone --branch exp/microduck https://github.com/isaac-sim/IsaacLab.git && "
            "cd IsaacLab && uv sync --frozen && "
            "uv run isaaclab train --task IsaacContrib-ObstacleAvoidance-Flat-MicroDuck "
            "--rl_library rsl_rl --num_envs 4096 --max_iterations 3000 presets=backlash"
        ),
    }
