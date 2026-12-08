"""Simulation-thread MuJoCo Studio plugin for MargotDuck BAM M6 + 11 ONNX skills.

Loads the real MicroDuck MJCF model (with optional ±1 deg backlash passive hinges),
runs exact 200 Hz BAM M6 XL330 actuator dynamics, and executes any of our trained
61D->14D custom ONNX skill bundles or the unified 119D->10D S0 21-emotion student
at 50 Hz inside MuJoCo Studio's live hot-reloading sidecar.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import messages as user_messages
import mujoco
import numpy as np
from mujoco.studio import messages, plugin

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from margot_duck.contract import (  # noqa: E402
    ACTION_DIM,
    DECIMATION,
    DEFAULT_POSE,
    NOMINAL_STAND_Z,
    OBS_DIM,
    PHYSICS_DT,
    SEATED_POSE,
    euler_rpy_to_quat,
    quat_rotate_inverse,
    resolve_model_xml,
)
from margot_duck.physics.bam import BamActuatorConfig, BamM6Controller  # noqa: E402
from margot_duck.s0 import (  # noqa: E402
    EMOTION_SPECS,
    S0PolicyRunner,
    S0ReferencePlayer,
    load_reference_library,
)

CUSTOM_POLICIES_DIR = REPO_ROOT / "policies" / "custom"
S0_REFS_PATH = REPO_ROOT / "data" / "s0_references.npz"
_GRAVITY_WORLD = np.array([0.0, 0.0, -1.0], dtype=np.float32)
EMOTION_NAMES: tuple[str, ...] = tuple(spec.name for spec in EMOTION_SPECS)

# Ordered list so the most expressive skills appear first in the UI.
PREFERRED_SKILL_ORDER = (
    "s0-colab",
    "spin-colab",
    "waddle-dance-colab",
    "sneak-colab",
    "kick-left-colab",
    "kick-right-colab",
    "bow-colab",
    "nod-dance-colab",
    "hop-colab",
    "sprint-colab",
    "one-leg-colab",
    "velstand-colab",
    "sit-stand-colab",
    "ground-pick-colab",
    "roulade-colab",
)


def _discover_custom_skills() -> dict[str, pathlib.Path]:
    found: dict[str, pathlib.Path] = {}
    if not CUSTOM_POLICIES_DIR.exists():
        return found
    for d in sorted(CUSTOM_POLICIES_DIR.iterdir()):
        if not d.is_dir() or d.name == "checkpoints":
            continue
        s0_onnx = d / "s0_student.onnx"
        std_onnx = d / "policy.onnx"
        if s0_onnx.exists():
            found[d.name] = s0_onnx
        elif std_onnx.exists():
            found[d.name] = std_onnx
    ordered: dict[str, pathlib.Path] = {}
    for name in PREFERRED_SKILL_ORDER:
        if name in found:
            ordered[name] = found[name]
    for name, path in found.items():
        if name not in ordered:
            ordered[name] = path
    return ordered


class MargotSimPlugin(plugin.SimPlugin):
    """Runs MicroDuck BAM M6 physics + live 50 Hz ONNX skill hot-swapping."""

    active_skill: str = "s0-colab"
    emotion: str = "neutral"
    backlash: bool = True
    vin: float = 7.4
    vx: float = 0.0
    vy: float = 0.0
    vyaw: float = 0.0
    pending_spawn: str = "standing"
    status_note: str = "Ready"

    _skills: dict[str, pathlib.Path] | None = None
    _bam: BamM6Controller | None = None
    _runner: S0PolicyRunner | None = None
    _s0_player: S0ReferencePlayer | None = None
    _substep_count: int = 0
    _last_action: np.ndarray | None = None
    _motor_target: np.ndarray | None = None
    _s0_gate: float = 1.0
    _action_scale: float = 1.0
    _telemetry_decim: int = 0

    def _ensure_catalog(self) -> dict[str, pathlib.Path]:
        if self._skills is None:
            self._skills = _discover_custom_skills()
        if self._s0_player is None and S0_REFS_PATH.exists():
            try:
                lib = load_reference_library(S0_REFS_PATH)
                self._s0_player = S0ReferencePlayer(lib, initial_emotion=self.emotion, seed=42)
            except Exception:
                self._s0_player = None
        return self._skills

    def _load_skill_runner(self, skill_name: str) -> None:
        skills = self._ensure_catalog()
        if skill_name not in skills:
            if not skills:
                self.status_note = "No custom ONNX policies found"
                return
            skill_name = next(iter(skills))
        path = skills[skill_name]
        self._runner = S0PolicyRunner(path)
        self._action_scale = 1.0
        manifest_path = path.parent / "manifest.json"
        if manifest_path.exists():
            try:
                mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
                self._action_scale = float(mdata.get("action_scale", 1.0))
            except Exception:
                self._action_scale = 1.0
        self.active_skill = skill_name
        self._last_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._motor_target = DEFAULT_POSE.astype(np.float64).copy()
        if self._runner.is_s0_student and self._s0_player is not None:
            self._s0_player.set_emotion(self.emotion)
        self.status_note = f"Loaded {skill_name}"

    def _build_spec(self) -> tuple[mujoco.MjSpec, pathlib.Path]:
        variant = "walk_backlash" if self.backlash else "walk"
        xml_path = resolve_model_xml(variant)
        spec = mujoco.MjSpec.from_file(str(xml_path))
        spec.modelname = "margot_microduck_bam_m6"
        spec.option.timestep = PHYSICS_DT

        # Studio visual polish for Filament WebGL / PBR rendering
        spec.visual.headlight.diffuse = [0.65, 0.65, 0.65]
        spec.visual.headlight.ambient = [0.32, 0.32, 0.32]
        spec.visual.headlight.specular = [0.15, 0.15, 0.15]
        spec.visual.global_.azimuth = 135
        spec.visual.global_.elevation = -18

        has_floor = any(
            g.type == mujoco.mjtGeom.mjGEOM_PLANE or g.name == "floor" for g in spec.geoms
        )
        if not has_floor:
            spec.add_texture(
                type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                rgb1=[0.18, 0.28, 0.42],
                rgb2=[0.04, 0.06, 0.10],
                width=512,
                height=3072,
            )
            spec.add_texture(
                name="studio_checker",
                type=mujoco.mjtTexture.mjTEXTURE_2D,
                builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                mark=mujoco.mjtMark.mjMARK_EDGE,
                rgb1=[0.20, 0.24, 0.30],
                rgb2=[0.14, 0.17, 0.22],
                markrgb=[0.45, 0.50, 0.58],
                width=300,
                height=300,
            )
            mat = spec.add_material(
                name="studio_floor_mat",
                texrepeat=[8, 8],
                texuniform=True,
                reflectance=0.14,
            )
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "studio_checker"

            world = spec.worldbody
            world.add_light(
                pos=[1.2, -1.2, 2.6],
                dir=[-0.4, 0.4, -1.0],
                type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            )
            floor = world.add_geom(
                name="floor",
                type=mujoco.mjtGeom.mjGEOM_PLANE,
                size=[0.0, 0.0, 0.05],
                material="studio_floor_mat",
            )
            floor.friction = [1.0, 0.005, 0.0001]
            floor.condim = 3

        return spec, xml_path

    def _apply_spawn(self, model: mujoco.MjModel, data: mujoco.MjData, mode: str) -> None:
        mujoco.mj_resetData(model, data)
        data.qpos[:] = 0.0
        data.qvel[:] = 0.0

        assert self._bam is not None
        if self._bam.has_backlash:
            for qid in self._bam.backlash_qpos_ids:
                if qid >= 0:
                    data.qpos[qid] = 0.0

        if mode == "sitting":
            data.qpos[0:3] = (0.0, 0.0, 0.072)
            data.qpos[3:7] = euler_rpy_to_quat(0.0, 0.0, 0.0)
            data.qpos[self._bam.qpos_ids] = SEATED_POSE
        elif mode == "face_down":
            data.qpos[0:3] = (0.0, 0.0, 0.075)
            data.qpos[3:7] = euler_rpy_to_quat(0.0, math.radians(85.0), 0.0)
            data.qpos[self._bam.qpos_ids] = DEFAULT_POSE
        elif mode == "face_up":
            data.qpos[0:3] = (0.0, 0.0, 0.075)
            data.qpos[3:7] = euler_rpy_to_quat(0.0, math.radians(-85.0), 0.0)
            data.qpos[self._bam.qpos_ids] = DEFAULT_POSE
        else:
            data.qpos[0:3] = (0.0, 0.0, NOMINAL_STAND_Z)
            data.qpos[3:7] = euler_rpy_to_quat(0.0, 0.0, 0.0)
            data.qpos[self._bam.qpos_ids] = DEFAULT_POSE

        mujoco.mj_forward(model, data)
        target = data.qpos[self._bam.qpos_ids].astype(np.float64).copy()
        self._bam.reset(initial_target=target, vin=self.vin)
        self._motor_target = target
        self._last_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._substep_count = 0
        if self._runner is not None:
            self._runner.reset()
        if self._s0_player is not None:
            self._s0_player.reset(emotion=self.emotion, gate=1.0)

        # Let ground spawns settle briefly into real floor contact
        if mode in ("face_down", "face_up", "sitting"):
            for _ in range(25):
                self._bam.apply_substep(target)
                mujoco.mj_step(model, data)

    def _compute_obs_61d(self, data: mujoco.MjData) -> np.ndarray:
        assert self._bam is not None
        assert self._last_action is not None
        trunk_quat = data.qpos[3:7]
        ang_vel = data.qvel[3:6].astype(np.float32)
        proj_grav = quat_rotate_inverse(trunk_quat, _GRAVITY_WORLD)
        q_enc = self._bam.read_encoder_pos().astype(np.float32)
        dq_enc = self._bam.read_encoder_vel().astype(np.float32)
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0:3] = ang_vel
        obs[3:6] = proj_grav
        obs[6:20] = q_enc - DEFAULT_POSE
        obs[20:34] = dq_enc
        obs[34:48] = self._last_action
        obs[48:51] = (self.vx, self.vy, self.vyaw)
        # Slots 51..60 (head_pose_cmd 4 + body_pose_cmd 6) stay zero-padded
        return obs

    def _publish_telemetry(self, data: mujoco.MjData) -> None:
        skills = self._ensure_catalog()
        trunk_quat = data.qpos[3:7]
        proj_grav = quat_rotate_inverse(trunk_quat, _GRAVITY_WORLD)
        upright_cos = float(np.clip(-proj_grav[2], -1.0, 1.0))
        tilt_deg = math.degrees(math.acos(upright_cos))
        lin_vel_b = quat_rotate_inverse(trunk_quat, data.qvel[0:3].astype(np.float32))
        peak_tau = (
            float(np.max(np.abs(self._bam.applied_torque)))
            if self._bam is not None
            else 0.0
        )
        vin_eff = float(self._bam.vin_eff) if self._bam is not None else self.vin
        is_s0 = bool(self._runner is not None and self._runner.is_s0_student)
        self.handle.send_to_viewer(
            user_messages.MargotTelemetry(
                active_skill=self.active_skill,
                is_s0=is_s0,
                emotion=self.emotion,
                s0_gate=float(self._s0_gate),
                backlash=self.backlash,
                vin=self.vin,
                vin_eff=vin_eff,
                sim_time=float(data.time),
                trunk_z=float(data.qpos[2]),
                tilt_deg=tilt_deg,
                vx=float(lin_vel_b[0]),
                peak_torque_nm=peak_tau,
                available_skills=tuple(skills.keys()),
                available_emotions=EMOTION_NAMES,
                status_note=self.status_note,
            )
        )

    @messages.handler
    def on_load_model(self, event: messages.LoadModelEvent) -> bool:
        if event.path:
            return False
        spec, xml_path = self._build_spec()
        self.handle.set_model(spec, watch=[str(xml_path)])
        return True

    @messages.handler
    def on_post_model(self, event: messages.PostModelEvent) -> None:
        self._bam = BamM6Controller(
            event.model,
            event.data,
            cfg=BamActuatorConfig(vin=self.vin, delay_min_lag=4, delay_max_lag=4),
        )
        if self._runner is None:
            self._load_skill_runner(self.active_skill)
        self._apply_spawn(event.model, event.data, self.pending_spawn)
        self.pending_spawn = "standing"
        self._publish_telemetry(event.data)

    @messages.handler
    def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
        if self in event.plugins:
            self.handle.reload()

    @messages.handler
    def on_reset(self, event: messages.ResetEvent) -> None:
        del event
        if self._bam is not None and self.handle.model is not None and self.handle.data is not None:
            self._apply_spawn(self.handle.model, self.handle.data, "standing")

    @messages.handler
    def on_skill_command(self, event: user_messages.SkillCommand) -> None:
        self._load_skill_runner(event.skill_name)
        if self.handle.data is not None:
            self._publish_telemetry(self.handle.data)

    @messages.handler
    def on_teleop_config(self, snapshot: user_messages.TeleopConfig) -> None:
        self.vx = float(np.clip(snapshot.vx, -0.45, 0.45))
        self.vy = float(np.clip(snapshot.vy, -0.35, 0.35))
        self.vyaw = float(np.clip(snapshot.vyaw, -1.20, 1.20))
        self.vin = float(np.clip(snapshot.vin, 6.2, 8.4))
        if self._bam is not None:
            self._bam.vin = self.vin

        if snapshot.emotion != self.emotion:
            self.emotion = snapshot.emotion
            if self._s0_player is not None and self.emotion in EMOTION_NAMES:
                self._s0_player.set_emotion(self.emotion)
            if self._runner is None or not self._runner.is_s0_student:
                if "s0-colab" in self._ensure_catalog():
                    self._load_skill_runner("s0-colab")

        if snapshot.backlash != self.backlash:
            self.backlash = snapshot.backlash
            self.pending_spawn = "standing"
            self.handle.reload()
            return

        if self.handle.data is not None:
            self._publish_telemetry(self.handle.data)

    @messages.handler
    def on_sim_action(self, event: user_messages.SimActionEvent) -> None:
        model = self.handle.model
        data = self.handle.data
        if model is None or data is None or self._bam is None:
            return
        if event.kind == "reset_standing":
            self._apply_spawn(model, data, "standing")
            self.status_note = "Spawned standing"
        elif event.kind == "reset_sitting":
            self._apply_spawn(model, data, "sitting")
            self.status_note = "Spawned sitting"
        elif event.kind == "reset_face_down":
            self._apply_spawn(model, data, "face_down")
            self.status_note = "Spawned face down"
        elif event.kind == "reset_face_up":
            self._apply_spawn(model, data, "face_up")
            self.status_note = "Spawned face up"
        elif event.kind == "shove_side":
            data.qvel[1] += 0.22
            self.status_note = "Applied lateral shove (+0.22 m/s)"
        elif event.kind == "shove_hard":
            data.qvel[0] += 0.25
            data.qvel[1] += 0.25
            self.status_note = "Applied hard shove"
        self._publish_telemetry(data)

    @messages.handler
    def on_pre_step(self, event: messages.PreStepEvent) -> None:
        if self._bam is None:
            return
        if self._motor_target is None:
            self._motor_target = DEFAULT_POSE.astype(np.float64).copy()
        if self._last_action is None:
            self._last_action = np.zeros(ACTION_DIM, dtype=np.float32)

        # 50 Hz ONNX policy update every DECIMATION (4) physics substeps
        if self._substep_count % DECIMATION == 0 and self._runner is not None:
            obs = self._compute_obs_61d(event.data)
            twist = np.array([self.vx, self.vy, self.vyaw], dtype=np.float32)
            if self._runner.is_s0_student and self._s0_player is not None:
                s0_frame = self._s0_player.current_frame()
                act = self._runner.act(obs[0:48], twist, s0_frame)
                s0_next = self._s0_player.advance(twist)
                self._s0_gate = float(s0_next.gate)
            else:
                feed = {
                    self._runner.in0_name: obs.reshape(1, OBS_DIM),
                    **self._runner._extra_state,
                }
                outs = self._runner.sess.run(None, feed)
                act = np.asarray(outs[0][0], dtype=np.float32)
                if len(outs) > 1 and len(self._runner._extra_state) > 0:
                    for inp, out_val in zip(
                        self._runner.sess.get_inputs()[1:], outs[1:], strict=False
                    ):
                        self._runner._extra_state[inp.name] = np.asarray(out_val, dtype=np.float32)
            act = np.clip(act, -3.0, 3.0)
            self._last_action[:] = act
            self._motor_target[:] = (
                DEFAULT_POSE.astype(np.float64) + act.astype(np.float64) * self._action_scale
            )

        self._bam.apply_substep(self._motor_target)
        self._substep_count += 1

    @messages.handler
    def on_post_step(self, event: messages.PostStepEvent) -> None:
        self._telemetry_decim += 1
        if self._telemetry_decim >= DECIMATION:
            self._telemetry_decim = 0
            self._publish_telemetry(event.data)
