"""CPU MuJoCo BAM M6 + backlash verification & rendering environment for Margot S0.

Supports TWO policy modes through one unified interface (`S0PolicyRunner`):
  1. Full Margot S0 student ONNX (`119 -> 10` leg targets): head (4 joints) and beak
     follow `S0ReferencePlayer` directly; the MLP outputs the 10 leg targets to balance
     and walk underneath the moving 38%-mass head.
  2. Standard MicroDuck 61D/14D ONNX (`velstand-colab`, `velstand-s0`): injects the active
     emotion's `head_pose(4)` and gate-scaled `body_pose(6)` into `obs[51:61]` so stock
     `robotd` policies can also be benchmarked directly against the 21 emotions.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
import onnxruntime as ort

from margot_duck.contract import CTRL_DT, NUM_JOINTS, OBS_DIM, ModelVariant
from margot_duck.deployment.renderer import _build_contact_sheet, _configure_headless_gl
from margot_duck.envs.skill_env import MicroDuckSkillEnv
from margot_duck.physics.bam import BamActuatorConfig
from margot_duck.physics.domain_rand import DRConfig
from margot_duck.s0.balance import S0ReferenceLibrary
from margot_duck.s0.contract import (
    EMOTION_NAMES,
    S0_LEG_ACTION_DIM,
    S0_OBS_DIM,
    S0RefFrame,
    build_s0_obs,
    combine_leg_and_head_action,
)
from margot_duck.s0.player import S0ReferencePlayer


class S0PolicyRunner:
    """Loads either a 119D->10D S0 ONNX student or a 61D->14D standard ONNX policy."""

    def __init__(self, onnx_path: Path) -> None:
        self.onnx_path = Path(onnx_path)
        self.sess = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        inputs = self.sess.get_inputs()
        outputs = self.sess.get_outputs()
        self.in0_name = inputs[0].name
        self.in_dim = int(inputs[0].shape[-1])
        self.out_dim = int(outputs[0].shape[-1])
        self.is_s0_student = self.in_dim == S0_OBS_DIM and self.out_dim == S0_LEG_ACTION_DIM
        if not self.is_s0_student and not (self.in_dim == OBS_DIM and self.out_dim == NUM_JOINTS):
            raise ValueError(
                f"Unsupported ONNX shape ({self.in_dim} -> {self.out_dim}); "
                f"expected ({S0_OBS_DIM} -> {S0_LEG_ACTION_DIM}) or ({OBS_DIM} -> {NUM_JOINTS})."
            )
        self._extra_state: dict[str, np.ndarray] = {}
        for inp in inputs[1:]:
            shape = [1 if (not isinstance(d, int) or d <= 0) else d for d in inp.shape]
            self._extra_state[inp.name] = np.zeros(shape, dtype=np.float32)

    def reset(self) -> None:
        for k in self._extra_state:
            self._extra_state[k].fill(0.0)

    def act(
        self,
        proprio_48: np.ndarray,
        twist_cmd: np.ndarray,
        ref: S0RefFrame,
    ) -> np.ndarray:
        """Compute full 14D MicroDuck action (deltas relative to DEFAULT_POSE)."""
        if self.is_s0_student:
            obs = build_s0_obs(proprio_48, twist_cmd, ref)
            feed = {self.in0_name: obs.reshape(1, S0_OBS_DIM), **self._extra_state}
            outs = self.sess.run(None, feed)
            leg_act = np.asarray(outs[0][0], dtype=np.float32)
            # Head skips the leg network and follows the reference directly
            return combine_leg_and_head_action(leg_act, ref.q_ref_rel_now[5:9])

        # Standard 61D -> 14D fallback (stock robotd contract)
        obs61 = np.zeros(OBS_DIM, dtype=np.float32)
        obs61[0:48] = np.asarray(proprio_48, dtype=np.float32).reshape(48)
        obs61[48:51] = np.asarray(twist_cmd, dtype=np.float32).reshape(3)
        obs61[51:55] = ref.q_ref_rel_now[5:9]
        obs61[55:61] = ref.body_pose_now * float(ref.gate)
        feed = {self.in0_name: obs61.reshape(1, OBS_DIM), **self._extra_state}
        outs = self.sess.run(None, feed)
        if len(outs) > 1:
            for inp, val in zip(self.sess.get_inputs()[1:], outs[1:], strict=False):
                self._extra_state[inp.name] = np.asarray(val, dtype=np.float32)
        return np.asarray(outs[0][0], dtype=np.float32)


@dataclass(frozen=True)
class EmotionEvalRow:
    emotion: str
    mode: str  # "standing" | "walking" | "transition"
    survived: bool
    survival_s: float
    mean_tilt_deg: float
    max_tilt_deg: float
    leg_track_rmse_rad: float
    head_track_rmse_rad: float
    mean_vx: float
    peak_torque_nm: float
    peak_impact_az: float


@dataclass(frozen=True)
class S0EvalReport:
    policy_path: str
    policy_mode: str  # "s0_119d_student" | "stock_61d_overlay"
    backlash: bool
    standing_pass_count: int
    standing_total: int
    walking_pass_count: int
    walking_total: int
    transition_survived: bool
    mean_leg_rmse_rad: float
    mean_head_rmse_rad: float
    max_torque_nm: float
    max_impact_az: float
    rows: list[EmotionEvalRow]

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_path": self.policy_path,
            "policy_mode": self.policy_mode,
            "backlash": self.backlash,
            "standing_pass_count": self.standing_pass_count,
            "standing_total": self.standing_total,
            "walking_pass_count": self.walking_pass_count,
            "walking_total": self.walking_total,
            "transition_survived": self.transition_survived,
            "mean_leg_rmse_rad": self.mean_leg_rmse_rad,
            "mean_head_rmse_rad": self.mean_head_rmse_rad,
            "max_torque_nm": self.max_torque_nm,
            "max_impact_az": self.max_impact_az,
            "rows": [asdict(r) for r in self.rows],
        }


def _make_bam_env(*, backlash: bool, model_variant: ModelVariant = "walk") -> MicroDuckSkillEnv:
    env = MicroDuckSkillEnv(
        skill="velstand",
        model_variant=model_variant,
        backlash=backlash,
        use_bam=True,
        bam_cfg=BamActuatorConfig(vin=7.4, delay_min_lag=4, delay_max_lag=4),
        dr_cfg=DRConfig.disabled(),
        forced_spawn="standing",
        fixed_twist=(0.0, 0.0, 0.0),
    )
    env._max_steps = 100_000
    return env


def evaluate_s0_policy(
    onnx_path: Path,
    library: S0ReferenceLibrary,
    *,
    backlash: bool = True,
    seconds_per_emotion: float = 2.4,
    emotions: tuple[str, ...] | None = None,
) -> S0EvalReport:
    """Separate CPU MuJoCo BAM M6 + backlash evaluation across all 21 emotions."""
    runner = S0PolicyRunner(onnx_path)
    player = S0ReferencePlayer(library, seed=42)
    env = _make_bam_env(backlash=backlash, model_variant="walk")
    target_emotions = emotions or EMOTION_NAMES
    steps = max(25, int(round(seconds_per_emotion / CTRL_DT)))

    rows: list[EmotionEvalRow] = []

    try:
        # 1. Standing full-body check for every emotion
        for emo in target_emotions:
            obs, _ = env.reset(seed=42, options={"spawn_mode": "standing"})
            runner.reset()
            ref = player.reset(emotion=emo, take_idx=0, step_idx=0, gate=1.0)
            twist = np.array([0.0, 0.0, 0.0], dtype=np.float32)

            tilts, vxs, taus, azs, leg_errs, head_errs = [], [], [], [], [], []
            survived = True
            surv_s = 0.0

            for _ in range(steps):
                act = runner.act(obs[0:48], twist, ref)
                obs, _rew, terminated, _trunc, info = env.step(act)
                q_rel = obs[6:20]
                leg_ref = np.concatenate([ref.q_ref_rel_now[0:5], ref.q_ref_rel_now[9:14]])
                leg_cur = np.concatenate([q_rel[0:5], q_rel[9:14]])
                leg_errs.append(float(np.mean((leg_cur - leg_ref) ** 2)))
                head_errs.append(float(np.mean((q_rel[5:9] - ref.q_ref_rel_now[5:9]) ** 2)))
                tilts.append(float(info["tilt_deg"]))
                vxs.append(float(info["lin_vel_body"][0]))
                taus.append(float(info["peak_torque_nm"]))
                azs.append(float(info["impact_accel_z"]))
                surv_s = float(info["sim_time"])
                ref = player.advance(twist)
                if terminated or info.get("fell", False):
                    survived = False
                    break

            rows.append(
                EmotionEvalRow(
                    emotion=emo,
                    mode="standing",
                    survived=survived,
                    survival_s=round(surv_s, 3),
                    mean_tilt_deg=round(float(np.mean(tilts)), 2),
                    max_tilt_deg=round(float(np.max(tilts)), 2),
                    leg_track_rmse_rad=round(float(np.sqrt(np.mean(leg_errs))), 4),
                    head_track_rmse_rad=round(float(np.sqrt(np.mean(head_errs))), 4),
                    mean_vx=round(float(np.mean(vxs)), 4),
                    peak_torque_nm=round(float(np.max(taus)), 3),
                    peak_impact_az=round(float(np.max(azs)), 2),
                )
            )

        # 2. Walking + emoting check across representative subset (or all selected emotions)
        walk_emotions = target_emotions
        for emo in walk_emotions:
            obs, _ = env.reset(seed=43, options={"spawn_mode": "standing"})
            runner.reset()
            ref = player.reset(emotion=emo, take_idx=0, step_idx=0, gate=0.0)
            twist = np.array([0.22, 0.0, 0.0], dtype=np.float32)

            tilts, vxs, taus, azs, leg_errs, head_errs = [], [], [], [], [], []
            survived = True
            surv_s = 0.0

            for _ in range(steps):
                act = runner.act(obs[0:48], twist, ref)
                obs, _rew, terminated, _trunc, info = env.step(act)
                q_rel = obs[6:20]
                leg_ref = np.concatenate([ref.q_ref_rel_now[0:5], ref.q_ref_rel_now[9:14]])
                leg_cur = np.concatenate([q_rel[0:5], q_rel[9:14]])
                leg_errs.append(float(np.mean((leg_cur - leg_ref) ** 2)))
                head_errs.append(float(np.mean((q_rel[5:9] - ref.q_ref_rel_now[5:9]) ** 2)))
                tilts.append(float(info["tilt_deg"]))
                vxs.append(float(info["lin_vel_body"][0]))
                taus.append(float(info["peak_torque_nm"]))
                azs.append(float(info["impact_accel_z"]))
                surv_s = float(info["sim_time"])
                ref = player.advance(twist)
                if terminated or info.get("fell", False):
                    survived = False
                    break

            rows.append(
                EmotionEvalRow(
                    emotion=emo,
                    mode="walking",
                    survived=survived,
                    survival_s=round(surv_s, 3),
                    mean_tilt_deg=round(float(np.mean(tilts)), 2),
                    max_tilt_deg=round(float(np.max(tilts)), 2),
                    leg_track_rmse_rad=round(float(np.sqrt(np.mean(leg_errs))), 4),
                    head_track_rmse_rad=round(float(np.sqrt(np.mean(head_errs))), 4),
                    mean_vx=round(float(np.mean(vxs)), 4),
                    peak_torque_nm=round(float(np.max(taus)), 3),
                    peak_impact_az=round(float(np.max(azs)), 2),
                )
            )

        # 3. Seamless transition test: standing excited -> walk -> switch angry -> stop -> curious
        obs, _ = env.reset(seed=99, options={"spawn_mode": "standing"})
        runner.reset()
        ref = player.reset(emotion="excited", take_idx=0, step_idx=0, gate=1.0)
        trans_steps = int(round(6.0 / CTRL_DT))
        tilts, vxs, taus, azs, leg_errs, head_errs = [], [], [], [], [], []
        trans_survived = True
        trans_surv_s = 0.0
        for k in range(trans_steps):
            t = k * CTRL_DT
            if abs(t - 2.6) < 0.5 * CTRL_DT:
                player.set_emotion("angry")
            elif abs(t - 4.4) < 0.5 * CTRL_DT:
                player.set_emotion("curious")
            if 1.5 <= t < 3.8:
                twist = np.array([0.22, 0.0, 0.25 if t > 2.6 else 0.0], dtype=np.float32)
            else:
                twist = np.array([0.0, 0.0, 0.0], dtype=np.float32)

            act = runner.act(obs[0:48], twist, ref)
            obs, _rew, terminated, _trunc, info = env.step(act)
            q_rel = obs[6:20]
            leg_ref = np.concatenate([ref.q_ref_rel_now[0:5], ref.q_ref_rel_now[9:14]])
            leg_cur = np.concatenate([q_rel[0:5], q_rel[9:14]])
            leg_errs.append(float(np.mean((leg_cur - leg_ref) ** 2)))
            head_errs.append(float(np.mean((q_rel[5:9] - ref.q_ref_rel_now[5:9]) ** 2)))
            tilts.append(float(info["tilt_deg"]))
            vxs.append(float(info["lin_vel_body"][0]))
            taus.append(float(info["peak_torque_nm"]))
            azs.append(float(info["impact_accel_z"]))
            trans_surv_s = float(info["sim_time"])
            ref = player.advance(twist)
            if terminated or info.get("fell", False):
                trans_survived = False
                break

        rows.append(
            EmotionEvalRow(
                emotion="excited->walk->angry->curious",
                mode="transition",
                survived=trans_survived,
                survival_s=round(trans_surv_s, 3),
                mean_tilt_deg=round(float(np.mean(tilts)), 2),
                max_tilt_deg=round(float(np.max(tilts)), 2),
                leg_track_rmse_rad=round(float(np.sqrt(np.mean(leg_errs))), 4),
                head_track_rmse_rad=round(float(np.sqrt(np.mean(head_errs))), 4),
                mean_vx=round(float(np.mean(vxs)), 4),
                peak_torque_nm=round(float(np.max(taus)), 3),
                peak_impact_az=round(float(np.max(azs)), 2),
            )
        )
    finally:
        env.close()

    standing_rows = [r for r in rows if r.mode == "standing"]
    walking_rows = [r for r in rows if r.mode == "walking"]
    return S0EvalReport(
        policy_path=str(onnx_path),
        policy_mode="s0_119d_student" if runner.is_s0_student else "stock_61d_overlay",
        backlash=backlash,
        standing_pass_count=sum(1 for r in standing_rows if r.survived),
        standing_total=len(standing_rows),
        walking_pass_count=sum(1 for r in walking_rows if r.survived),
        walking_total=len(walking_rows),
        transition_survived=trans_survived,
        mean_leg_rmse_rad=round(float(np.mean([r.leg_track_rmse_rad for r in standing_rows])), 4),
        mean_head_rmse_rad=round(float(np.mean([r.head_track_rmse_rad for r in rows])), 4),
        max_torque_nm=round(float(max(r.peak_torque_nm for r in rows)), 3),
        max_impact_az=round(float(max(r.peak_impact_az for r in rows)), 2),
        rows=rows,
    )


def render_s0_tour(
    onnx_path: Path,
    library: S0ReferenceLibrary,
    out_dir: Path,
    *,
    tour_emotions: tuple[str, ...] = (
        "happy",
        "excited",
        "curious",
        "proud",
        "sad",
        "angry",
        "surprised",
        "playful",
        "victory",
    ),
    seconds_per_slot: float = 1.6,
    backlash: bool = True,
) -> tuple[Path, Path]:
    """Render an unbroken multi-emotion + walk-transition tour MP4 and 3x3 contact sheet."""
    _configure_headless_gl()
    out_dir = Path(out_dir)
    (out_dir / "media").mkdir(parents=True, exist_ok=True)
    video_path = out_dir / "media" / "preview.mp4"
    sheet_path = out_dir / "contact_sheet.png"

    runner = S0PolicyRunner(onnx_path)
    player = S0ReferencePlayer(library, seed=42)
    env = _make_bam_env(backlash=backlash, model_variant="walk")
    obs, _ = env.reset(seed=42, options={"spawn_mode": "standing"})
    ref = player.reset(emotion=tour_emotions[0], take_idx=0, step_idx=0, gate=1.0)

    try:
        renderer = mujoco.Renderer(env.model, height=384, width=512)
    except Exception:
        os.environ["MUJOCO_GL"] = "osmesa"
        renderer = mujoco.Renderer(env.model, height=384, width=512)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env._trunk_body_id
    cam.distance = 0.68
    cam.elevation = -16.0
    cam.azimuth = 135.0

    steps_per_slot = max(25, int(round(seconds_per_slot / CTRL_DT)))
    all_frames: list[np.ndarray] = []
    sheet_frames: list[np.ndarray] = []
    sheet_captions: list[str] = []

    try:
        for slot_idx, emo in enumerate(tour_emotions):
            if slot_idx > 0:
                player.set_emotion(emo, take_idx=0)
            # Demonstrate walking + emoting on slot 2 ("curious") and slot 5 ("angry")
            walking_slot = slot_idx in (2, 5)
            twist = np.array([0.22, 0.0, 0.0] if walking_slot else [0.0, 0.0, 0.0], dtype=np.float32)
            capture_k = int(0.65 * steps_per_slot)

            for k in range(steps_per_slot):
                act = runner.act(obs[0:48], twist, ref)
                obs, _rew, _term, _trunc, info = env.step(act)
                if k % 2 == 0 or k == capture_k:
                    renderer.update_scene(env.data, camera=cam)
                    frame = renderer.render().copy()
                    if k % 2 == 0:
                        all_frames.append(frame)
                    if k == capture_k:
                        mode_tag = "WALK" if walking_slot else "STAND"
                        cap = (
                            f"{emo} ({mode_tag}) g={ref.gate:.1f} bk={ref.beak:.2f} "
                            f"z={info['trunk_z']:.3f}m tilt={info['tilt_deg']:.1f}deg"
                        )
                        sheet_frames.append(frame)
                        sheet_captions.append(cap)
                ref = player.advance(twist)

        imageio.mimsave(str(video_path), all_frames, fps=25)
        sheet = _build_contact_sheet(sheet_frames, sheet_captions, cols=3, rows=3)
        sheet.save(sheet_path)
    finally:
        renderer.close()
        env.close()

    return video_path, sheet_path
