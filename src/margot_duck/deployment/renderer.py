"""Headless visual verification renderer: MP4 video + captioned diagnostic contact sheet.

"Before claiming anything about a trained policy, render it and look."
Produces:
  1. `media/preview.mp4` — smooth 25 fps rollout video (the exact path auto-discovered by
     MicroDuck Policy Playground and `robotctl policy search`)
  2. `contact_sheet.png` — 3x3 annotated frame grid stamped with timestamp, trunk z,
     tilt angle, commanded vs achieved velocity, foot contacts, and BAM torque so BOTH
     humans and AI coding agents can verify real physical behavior.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

from margot_duck.contract import CTRL_DT, OBS_DIM, ModelVariant
from margot_duck.envs.skill_env import MicroDuckSkillEnv
from margot_duck.physics.bam import BamActuatorConfig
from margot_duck.physics.domain_rand import DRConfig
from margot_duck.skills.base import SpawnMode


def _configure_headless_gl() -> None:
    """Pick an offscreen OpenGL backend on headless Linux before mujoco.Renderer initializes."""
    if sys.platform.startswith("linux") and not os.environ.get("MUJOCO_GL"):
        if not os.environ.get("DISPLAY"):
            os.environ["MUJOCO_GL"] = "egl"


@dataclass(frozen=True)
class RenderResult:
    video_path: Path
    contact_sheet_path: Path
    frames_rendered: int
    survived: bool
    survival_s: float


def _build_contact_sheet(
    frames: list[np.ndarray],
    captions: list[str],
    cols: int = 3,
    rows: int = 3,
) -> Image.Image:
    n_tiles = min(cols * rows, len(frames))
    if n_tiles == 0:
        return Image.new("RGB", (640, 480), color=(24, 24, 28))

    indices = np.linspace(0, len(frames) - 1, n_tiles, dtype=int)
    tile_h, tile_w = frames[0].shape[:2]
    caption_h = 34
    cell_h = tile_h + caption_h
    sheet = Image.new("RGB", (cols * tile_w, rows * cell_h), color=(18, 20, 26))
    draw = ImageDraw.Draw(sheet)

    for slot, idx in enumerate(indices):
        r, c = divmod(slot, cols)
        x0, y0 = c * tile_w, r * cell_h
        tile = Image.fromarray(frames[int(idx)])
        sheet.paste(tile, (x0, y0))
        draw.rectangle([x0, y0 + tile_h, x0 + tile_w, y0 + cell_h], fill=(24, 28, 36))
        draw.text((x0 + 8, y0 + tile_h + 9), captions[int(idx)], fill=(235, 240, 248))

    return sheet


def render_policy_rollout(
    onnx_path: Path,
    out_dir: Path,
    *,
    seconds: float = 4.0,
    twist_cmd: tuple[float, float, float] = (0.25, 0.0, 0.0),
    model_variant: ModelVariant = "walk",
    backlash: bool = False,
    forced_spawn: SpawnMode = "standing",
    width: int = 512,
    height: int = 384,
    fps: int = 25,
    seed: int = 42,
) -> RenderResult:
    """Roll out an ONNX policy in BAM M6 physics and write MP4 + diagnostic contact sheet."""
    _configure_headless_gl()

    out_dir = Path(out_dir)
    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    video_path = media_dir / "preview.mp4"
    sheet_path = out_dir / "contact_sheet.png"

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    in0_name = inputs[0].name
    extra_state: dict[str, np.ndarray] = {}
    for inp in inputs[1:]:
        shape = [1 if (not isinstance(d, int) or d <= 0) else d for d in inp.shape]
        extra_state[inp.name] = np.zeros(shape, dtype=np.float32)

    eff_skill = "recover" if forced_spawn != "standing" else "velstand"
    eff_variant: ModelVariant = (
        "groundcontact" if forced_spawn != "standing" and model_variant == "walk" else model_variant
    )
    env = MicroDuckSkillEnv(
        skill=eff_skill,
        model_variant=eff_variant,
        backlash=backlash,
        use_bam=True,
        bam_cfg=BamActuatorConfig(vin=7.4, delay_min_lag=4, delay_max_lag=4),
        dr_cfg=DRConfig.disabled(),
        forced_spawn=forced_spawn,
        fixed_twist=twist_cmd,
    )
    obs, _ = env.reset(seed=seed, options={"spawn_mode": forced_spawn})
    env.set_command(twist=twist_cmd)

    renderer: mujoco.Renderer | None = None
    try:
        renderer = mujoco.Renderer(env.model, height=height, width=width)
    except Exception:
        # Fallback to software OSMesa if EGL is unavailable on a headless box
        os.environ["MUJOCO_GL"] = "osmesa"
        renderer = mujoco.Renderer(env.model, height=height, width=width)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env._trunk_body_id
    cam.distance = 0.72
    cam.elevation = -18.0
    cam.azimuth = 135.0

    steps = max(1, int(round(seconds / CTRL_DT)))
    render_stride = max(1, int(round((1.0 / CTRL_DT) / fps)))

    frames: list[np.ndarray] = []
    captions: list[str] = []
    survived = True
    survival_s = 0.0

    try:
        for step_idx in range(steps):
            feed = {in0_name: obs.astype(np.float32).reshape(1, OBS_DIM), **extra_state}
            outs = sess.run(None, feed)
            act = np.asarray(outs[0][0], dtype=np.float32)
            if len(outs) > 1 and len(inputs) > 1:
                for inp, out_val in zip(inputs[1:], outs[1:], strict=False):
                    extra_state[inp.name] = np.asarray(out_val, dtype=np.float32)

            obs, _rew, terminated, truncated, info = env.step(act)
            sim_t = float(info["sim_time"])

            if step_idx % render_stride == 0:
                renderer.update_scene(env.data, camera=cam)
                frame = renderer.render()
                frames.append(frame)
                lv = info.get("lin_vel_body", [0.0, 0.0, 0.0])
                fc = info.get("foot_contacts", [False, False])
                c_str = ("L" if fc[0] else "-") + ("R" if fc[1] else "-")
                captions.append(
                    f"t={sim_t:4.2f}s  z={info['trunk_z']:.3f}m  tilt={info['tilt_deg']:4.1f}deg  "
                    f"vx={lv[0]:+.2f}  [{c_str}]  tau={info['peak_torque_nm']:.2f}Nm"
                )

            if forced_spawn == "standing":
                if info.get("fell") or terminated:
                    survived = False
                    break
            elif terminated:
                survived = False
                break
            survival_s = sim_t
            if truncated:
                break
        if forced_spawn != "standing":
            survived = bool(info["tilt_deg"] < 25.0 and info["trunk_z"] > 0.09)
    finally:
        renderer.close()
        env.close()

    if frames:
        imageio.mimsave(str(video_path), frames, fps=fps)
    sheet = _build_contact_sheet(frames, captions, cols=3, rows=3)
    sheet.save(str(sheet_path))

    return RenderResult(
        video_path=video_path,
        contact_sheet_path=sheet_path,
        frames_rendered=len(frames),
        survived=survived,
        survival_s=round(survival_s, 2),
    )
