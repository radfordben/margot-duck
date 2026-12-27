"""RLDS / Open X-Embodiment compatible episode logger for Pollen Robotics MicroDuck.

Records 50 Hz MicroDuck trajectories from either MuJoCo BAM M6 rollouts or live `robotd`
hardware telemetry using the standard RLDS step schema:
  - Step flags: `is_first`, `is_last`, `is_terminal`, `reward`, `discount`
  - Structured observation unpacked from the canonical 61D contract (`contract.py`):
    `state_61d`, `base_ang_vel`, `projected_gravity`, `joint_pos`, `joint_pos_rel`,
    `joint_vel`, `last_action`, `twist_cmd`, `head_pose_cmd`, `body_pose_cmd`,
    plus optional `image_rgb` (H, W, 3 uint8) and `tof_8x8` (8, 8 float32)
  - 14D `action` vector (`DEFAULT_POSE + action * action_scale`)
  - Per-step `language_instruction` and `timestamp_s`

Storage format:
  - Zero mandatory TensorFlow dependency: writes compressed `episodes/episode_XXXX.npz` +
    `episodes/episode_XXXX.json` + dataset-level `dataset_info.json`.
  - Optional `export_episode_to_tfrecord()` converts any `.npz` episode to an RLDS TFRecord
    when TensorFlow is installed.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from margot_duck.contract import (
    ACTION_DIM,
    CTRL_DT,
    CTRL_HZ,
    DEFAULT_POSE,
    OBS_DIM,
    ROBOT_MODEL,
    ModelVariant,
)

RLDS_SCHEMA_VERSION = "rlds-oxe-v1"
EpisodeSource = Literal["mujoco_bam_m6", "robotd_hardware", "duck_sim"]


@dataclass(frozen=True)
class RLDSStep:
    """Single 50 Hz step in Open X-Embodiment / RLDS schema."""

    obs_61d: np.ndarray
    action_14d: np.ndarray
    reward: float = 0.0
    discount: float = 1.0
    is_first: bool = False
    is_last: bool = False
    is_terminal: bool = False
    language_instruction: str = ""
    timestamp_s: float = 0.0
    image_rgb: np.ndarray | None = None
    tof_8x8: np.ndarray | None = None


@dataclass(frozen=True)
class RLDSEpisodeMetadata:
    """Episode-level provenance matching Open X-Embodiment conventions."""

    episode_id: str
    schema: str
    embodiment: str
    robot_model: str
    control_hz: int
    num_steps: int
    language_instruction: str
    policy_name: str
    source: EpisodeSource
    has_image_rgb: bool
    has_tof_8x8: bool
    total_reward: float
    terminated: bool
    created_at_unix: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def unpack_obs_61d(obs: np.ndarray) -> dict[str, np.ndarray]:
    """Unpack a 61D (or [T, 61]) MicroDuck actor observation into named RLDS observation tensors."""
    arr = np.asarray(obs, dtype=np.float32)
    if arr.shape[-1] != OBS_DIM:
        raise ValueError(f"Expected last dimension {OBS_DIM}, got shape {arr.shape}")
    joint_pos_rel = arr[..., 6:20]
    return {
        "state_61d": arr,
        "base_ang_vel": arr[..., 0:3],
        "projected_gravity": arr[..., 3:6],
        "joint_pos_rel": joint_pos_rel,
        "joint_pos": joint_pos_rel + DEFAULT_POSE,
        "joint_vel": arr[..., 20:34],
        "last_action": arr[..., 34:48],
        "twist_cmd": arr[..., 48:51],
        "head_pose_cmd": arr[..., 51:55],
        "body_pose_cmd": arr[..., 55:61],
    }


class RLDSEpisodeRecorder:
    """Incremental writer for RLDS / Open X-Embodiment MicroDuck episode datasets."""

    def __init__(
        self,
        out_dir: Path,
        *,
        dataset_name: str = "margot_microduck_rlds",
    ) -> None:
        self.out_dir = Path(out_dir)
        self.episodes_dir = self.out_dir / "episodes"
        self.dataset_name = dataset_name
        self.episodes_dir.mkdir(parents=True, exist_ok=True)

        self._active_episode_id: str | None = None
        self._active_instruction: str = ""
        self._active_policy_name: str = ""
        self._active_source: EpisodeSource = "mujoco_bam_m6"
        self._steps: list[RLDSStep] = []

    def _next_episode_index(self) -> int:
        existing = sorted(self.episodes_dir.glob("episode_*.npz"))
        if not existing:
            return 0
        max_idx = -1
        for path in existing:
            stem = path.stem.removeprefix("episode_")
            try:
                max_idx = max(max_idx, int(stem))
            except ValueError:
                continue
        return max_idx + 1

    def start_episode(
        self,
        language_instruction: str,
        *,
        policy_name: str = "",
        source: EpisodeSource = "mujoco_bam_m6",
        episode_id: str | None = None,
    ) -> str:
        if self._active_episode_id is not None:
            raise RuntimeError(
                f"Episode '{self._active_episode_id}' is still open; call finish_episode() first."
            )
        eid = episode_id or f"episode_{self._next_episode_index():04d}"
        self._active_episode_id = eid
        self._active_instruction = str(language_instruction).strip()
        self._active_policy_name = str(policy_name).strip()
        self._active_source = source
        self._steps = []
        return eid

    def add_step(
        self,
        obs_61d: np.ndarray,
        action_14d: np.ndarray,
        *,
        reward: float = 0.0,
        discount: float = 1.0,
        is_terminal: bool = False,
        timestamp_s: float | None = None,
        language_instruction: str | None = None,
        image_rgb: np.ndarray | None = None,
        tof_8x8: np.ndarray | None = None,
    ) -> None:
        if self._active_episode_id is None:
            raise RuntimeError("No active episode; call start_episode() before add_step().")

        obs = np.asarray(obs_61d, dtype=np.float32).reshape(-1)
        act = np.asarray(action_14d, dtype=np.float32).reshape(-1)
        if obs.shape != (OBS_DIM,):
            raise ValueError(f"Expected 61D observation, got shape {obs.shape}")
        if act.shape != (ACTION_DIM,):
            raise ValueError(f"Expected 14D action, got shape {act.shape}")

        img_arr: np.ndarray | None = None
        if image_rgb is not None:
            img_arr = np.asarray(image_rgb, dtype=np.uint8)
            if img_arr.ndim != 3 or img_arr.shape[2] != 3:
                raise ValueError(f"Expected image_rgb shape (H, W, 3), got {img_arr.shape}")

        tof_arr: np.ndarray | None = None
        if tof_8x8 is not None:
            tof_arr = np.asarray(tof_8x8, dtype=np.float32)
            if tof_arr.shape != (8, 8):
                raise ValueError(f"Expected tof_8x8 shape (8, 8), got {tof_arr.shape}")

        ts = float(timestamp_s) if timestamp_s is not None else round(len(self._steps) * CTRL_DT, 6)
        self._steps.append(
            RLDSStep(
                obs_61d=obs,
                action_14d=act,
                reward=float(reward),
                discount=float(discount),
                is_first=len(self._steps) == 0,
                is_last=False,
                is_terminal=bool(is_terminal),
                language_instruction=(
                    self._active_instruction if language_instruction is None else str(language_instruction)
                ),
                timestamp_s=ts,
                image_rgb=img_arr,
                tof_8x8=tof_arr,
            )
        )

    def finish_episode(self, *, is_terminal: bool = False) -> Path:
        if self._active_episode_id is None:
            raise RuntimeError("No active episode to finish.")
        if not self._steps:
            eid = self._active_episode_id
            self._active_episode_id = None
            raise ValueError(f"Cannot finish empty RLDS episode '{eid}'.")

        eid = self._active_episode_id
        num_steps = len(self._steps)

        obs_stack = np.stack([s.obs_61d for s in self._steps], axis=0).astype(np.float32)
        act_stack = np.stack([s.action_14d for s in self._steps], axis=0).astype(np.float32)
        rewards = np.array([s.reward for s in self._steps], dtype=np.float32)
        discounts = np.array([s.discount for s in self._steps], dtype=np.float32)
        is_first = np.zeros(num_steps, dtype=bool)
        is_first[0] = True
        is_last = np.zeros(num_steps, dtype=bool)
        is_last[-1] = True
        is_term = np.zeros(num_steps, dtype=bool)
        final_terminal = bool(is_terminal or self._steps[-1].is_terminal)
        is_term[-1] = final_terminal
        if final_terminal:
            discounts[-1] = 0.0

        timestamps = np.array([s.timestamp_s for s in self._steps], dtype=np.float64)
        instructions = np.array([s.language_instruction for s in self._steps], dtype=np.str_)

        unpacked = unpack_obs_61d(obs_stack)
        arrays: dict[str, np.ndarray] = {
            "action": act_stack,
            "reward": rewards,
            "discount": discounts,
            "is_first": is_first,
            "is_last": is_last,
            "is_terminal": is_term,
            "timestamp_s": timestamps,
            "language_instruction": instructions,
        }
        for key, val in unpacked.items():
            arrays[f"observation/{key}"] = val

        has_rgb = all(s.image_rgb is not None for s in self._steps)
        if has_rgb:
            arrays["observation/image_rgb"] = np.stack(
                [s.image_rgb for s in self._steps if s.image_rgb is not None], axis=0
            ).astype(np.uint8)

        has_tof = all(s.tof_8x8 is not None for s in self._steps)
        if has_tof:
            arrays["observation/tof_8x8"] = np.stack(
                [s.tof_8x8 for s in self._steps if s.tof_8x8 is not None], axis=0
            ).astype(np.float32)

        npz_path = self.episodes_dir / f"{eid}.npz"
        meta_path = self.episodes_dir / f"{eid}.json"
        np.savez_compressed(npz_path, **arrays)

        meta = RLDSEpisodeMetadata(
            episode_id=eid,
            schema=RLDS_SCHEMA_VERSION,
            embodiment="pollen_microduck",
            robot_model=ROBOT_MODEL,
            control_hz=CTRL_HZ,
            num_steps=num_steps,
            language_instruction=self._active_instruction,
            policy_name=self._active_policy_name,
            source=self._active_source,
            has_image_rgb=has_rgb,
            has_tof_8x8=has_tof,
            total_reward=round(float(np.sum(rewards)), 4),
            terminated=final_terminal,
            created_at_unix=round(time.time(), 3),
        )
        meta_path.write_text(json.dumps(meta.to_dict(), indent=2) + "\n", encoding="utf-8")

        self._active_episode_id = None
        self._steps = []
        self._update_dataset_info()
        return npz_path

    def _update_dataset_info(self) -> None:
        metas: list[dict[str, Any]] = []
        for mf in sorted(self.episodes_dir.glob("*.json")):
            try:
                metas.append(json.loads(mf.read_text(encoding="utf-8")))
            except Exception:
                continue

        total_steps = sum(int(m.get("num_steps", 0)) for m in metas)
        info = {
            "name": self.dataset_name,
            "schema": RLDS_SCHEMA_VERSION,
            "embodiment": "pollen_microduck",
            "robot_model": ROBOT_MODEL,
            "control_hz": CTRL_HZ,
            "num_episodes": len(metas),
            "total_steps": total_steps,
            "features": {
                "observation": {
                    "state_61d": {"shape": [OBS_DIM], "dtype": "float32"},
                    "base_ang_vel": {"shape": [3], "dtype": "float32"},
                    "projected_gravity": {"shape": [3], "dtype": "float32"},
                    "joint_pos": {"shape": [ACTION_DIM], "dtype": "float32"},
                    "joint_pos_rel": {"shape": [ACTION_DIM], "dtype": "float32"},
                    "joint_vel": {"shape": [ACTION_DIM], "dtype": "float32"},
                    "last_action": {"shape": [ACTION_DIM], "dtype": "float32"},
                    "twist_cmd": {"shape": [3], "dtype": "float32"},
                    "head_pose_cmd": {"shape": [4], "dtype": "float32"},
                    "body_pose_cmd": {"shape": [6], "dtype": "float32"},
                    "image_rgb": {"shape": ["H", "W", 3], "dtype": "uint8", "optional": True},
                    "tof_8x8": {"shape": [8, 8], "dtype": "float32", "optional": True},
                },
                "action": {"shape": [ACTION_DIM], "dtype": "float32"},
                "reward": {"shape": [], "dtype": "float32"},
                "discount": {"shape": [], "dtype": "float32"},
                "is_first": {"shape": [], "dtype": "bool"},
                "is_last": {"shape": [], "dtype": "bool"},
                "is_terminal": {"shape": [], "dtype": "bool"},
                "language_instruction": {"shape": [], "dtype": "string"},
                "timestamp_s": {"shape": [], "dtype": "float64"},
            },
            "episodes": [m.get("episode_id") for m in metas],
        }
        (self.out_dir / "dataset_info.json").write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf-8"
        )


def load_rlds_episode(episode_path: Path) -> dict[str, Any]:
    """Load a saved `.npz` RLDS episode and its companion `.json` metadata."""
    ep_path = Path(episode_path)
    if ep_path.suffix != ".npz":
        ep_path = ep_path.with_suffix(".npz")
    if not ep_path.exists():
        raise FileNotFoundError(f"RLDS episode not found: {ep_path}")

    meta_path = ep_path.with_suffix(".json")
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    with np.load(ep_path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    return {"metadata": metadata, "steps": arrays}


def validate_rlds_episode(episode_path: Path) -> list[str]:
    """Verify Open X-Embodiment / RLDS invariants and 61D/14D contract alignment.

    Returns an empty list when all invariants pass, or a list of violation descriptions.
    """
    issues: list[str] = []
    loaded = load_rlds_episode(episode_path)
    steps = loaded["steps"]
    meta = loaded["metadata"]

    required_keys = (
        "observation/state_61d",
        "observation/base_ang_vel",
        "observation/projected_gravity",
        "observation/joint_pos",
        "observation/joint_pos_rel",
        "observation/joint_vel",
        "observation/last_action",
        "observation/twist_cmd",
        "observation/head_pose_cmd",
        "observation/body_pose_cmd",
        "action",
        "reward",
        "discount",
        "is_first",
        "is_last",
        "is_terminal",
        "timestamp_s",
        "language_instruction",
    )
    for key in required_keys:
        if key not in steps:
            issues.append(f"Missing required RLDS key: {key}")
    if issues:
        return issues

    obs = steps["observation/state_61d"]
    act = steps["action"]
    if obs.ndim != 2 or obs.shape[1] != OBS_DIM:
        issues.append(f"observation/state_61d must have shape (T, {OBS_DIM}), got {obs.shape}")
        return issues
    t_steps = int(obs.shape[0])
    if t_steps < 1:
        issues.append("Episode must contain at least 1 step")
        return issues
    if act.shape != (t_steps, ACTION_DIM):
        issues.append(f"action must have shape ({t_steps}, {ACTION_DIM}), got {act.shape}")

    if not np.all(np.isfinite(obs)):
        issues.append("Non-finite values found in observation/state_61d")
    if not np.all(np.isfinite(act)):
        issues.append("Non-finite values found in action")

    is_first = np.asarray(steps["is_first"], dtype=bool)
    is_last = np.asarray(steps["is_last"], dtype=bool)
    is_terminal = np.asarray(steps["is_terminal"], dtype=bool)
    discounts = np.asarray(steps["discount"], dtype=np.float32)

    if is_first.shape != (t_steps,) or not bool(is_first[0]) or bool(np.any(is_first[1:])):
        issues.append("is_first must be True strictly at step 0")
    if is_last.shape != (t_steps,) or not bool(is_last[-1]) or bool(np.any(is_last[:-1])):
        issues.append("is_last must be True strictly at the final step")
    if is_terminal.shape != (t_steps,) or bool(np.any(is_terminal[:-1])):
        issues.append("is_terminal may only be True on the final step")
    if bool(is_terminal[-1]) and abs(float(discounts[-1])) > 1e-6:
        issues.append("Terminal final step must have discount == 0.0")

    expected_joint_pos = steps["observation/joint_pos_rel"] + DEFAULT_POSE
    if not np.allclose(steps["observation/joint_pos"], expected_joint_pos, atol=1e-5):
        issues.append("observation/joint_pos disagrees with DEFAULT_POSE + joint_pos_rel")

    ts = np.asarray(steps["timestamp_s"], dtype=np.float64)
    if t_steps > 1 and np.any(np.diff(ts) < 0.0):
        issues.append("timestamp_s must be monotonically non-decreasing")

    if meta:
        if meta.get("schema") != RLDS_SCHEMA_VERSION:
            issues.append(f"Unexpected schema '{meta.get('schema')}', expected '{RLDS_SCHEMA_VERSION}'")
        if int(meta.get("num_steps", -1)) != t_steps:
            issues.append(f"Metadata num_steps={meta.get('num_steps')} disagrees with arrays T={t_steps}")

    return issues


def export_episode_to_tfrecord(episode_npz: Path, out_tfrecord: Path) -> Path:
    """Convert a `.npz` RLDS episode to a TensorFlow TFRecord if `tensorflow` is installed."""
    try:
        import tensorflow as tf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "TFRecord export requires `tensorflow` (optional dependency). "
            "Install it in a separate training environment or consume `.npz` episodes directly."
        ) from exc

    loaded = load_rlds_episode(episode_npz)
    steps = loaded["steps"]
    t_steps = int(steps["action"].shape[0])

    out_path = Path(out_tfrecord)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tf.io.TFRecordWriter(str(out_path)) as writer:
        for i in range(t_steps):
            feat: dict[str, Any] = {
                "observation/state_61d": tf.train.Feature(
                    float_list=tf.train.FloatList(value=steps["observation/state_61d"][i].tolist())
                ),
                "action": tf.train.Feature(
                    float_list=tf.train.FloatList(value=steps["action"][i].tolist())
                ),
                "reward": tf.train.Feature(
                    float_list=tf.train.FloatList(value=[float(steps["reward"][i])])
                ),
                "discount": tf.train.Feature(
                    float_list=tf.train.FloatList(value=[float(steps["discount"][i])])
                ),
                "is_first": tf.train.Feature(
                    int64_list=tf.train.Int64List(value=[int(bool(steps["is_first"][i]))])
                ),
                "is_last": tf.train.Feature(
                    int64_list=tf.train.Int64List(value=[int(bool(steps["is_last"][i]))])
                ),
                "is_terminal": tf.train.Feature(
                    int64_list=tf.train.Int64List(value=[int(bool(steps["is_terminal"][i]))])
                ),
                "language_instruction": tf.train.Feature(
                    bytes_list=tf.train.BytesList(
                        value=[str(steps["language_instruction"][i]).encode("utf-8")]
                    )
                ),
            }
            if "observation/image_rgb" in steps:
                feat["observation/image_rgb"] = tf.train.Feature(
                    bytes_list=tf.train.BytesList(value=[steps["observation/image_rgb"][i].tobytes()])
                )
            example = tf.train.Example(features=tf.train.Features(feature=feat))
            writer.write(example.SerializeToString())
    return out_path


def _resolve_onnx_path(policy_or_bundle: Path) -> tuple[Path, str]:
    path = Path(policy_or_bundle)
    if path.is_dir():
        cand = path / "policy.onnx"
        if not cand.exists():
            raise FileNotFoundError(f"No policy.onnx found in bundle directory: {path}")
        return cand, path.name
    if not path.exists():
        raise FileNotFoundError(f"Policy ONNX file not found: {path}")
    return path, path.parent.name if path.name == "policy.onnx" else path.stem


def record_policy_rlds(
    policy_or_bundle: Path,
    out_dir: Path,
    *,
    episodes: int = 1,
    duration_s: float = 3.0,
    instruction: str = "walk forward smoothly",
    twist_cmd: tuple[float, float, float] = (0.20, 0.0, 0.0),
    model_variant: ModelVariant = "walk",
    backlash: bool = True,
    render_rgb: bool = False,
    rgb_size: tuple[int, int] = (160, 120),
    record_tof: bool = True,
    seed: int = 42,
) -> list[Path]:
    """Record 50 Hz MuJoCo BAM M6 rollouts of an ONNX policy into an RLDS dataset directory."""
    import mujoco
    import onnxruntime as ort

    from margot_duck.envs.skill_env import MicroDuckSkillEnv
    from margot_duck.physics.bam import BamActuatorConfig
    from margot_duck.physics.domain_rand import DRConfig
    from margot_duck.physics.tof import ToFConfig, VL53L5CXSensor

    onnx_path, policy_name = _resolve_onnx_path(policy_or_bundle)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    in0_name = inputs[0].name

    if render_rgb and sys.platform.startswith("linux") and not os.environ.get("MUJOCO_GL"):
        if not os.environ.get("DISPLAY"):
            os.environ["MUJOCO_GL"] = "egl"

    recorder = RLDSEpisodeRecorder(out_dir)
    saved_paths: list[Path] = []
    max_steps = max(1, int(round(duration_s / CTRL_DT)))

    env = MicroDuckSkillEnv(
        skill="velstand",
        model_variant=model_variant,
        backlash=backlash,
        use_bam=True,
        bam_cfg=BamActuatorConfig(vin=7.4, delay_min_lag=4, delay_max_lag=4),
        dr_cfg=DRConfig.disabled(),
        fixed_twist=twist_cmd,
    )
    tof_sensor = (
        VL53L5CXSensor(env.model, cfg=ToFConfig(noise_std_m=0.0, edge_dropout_prob=0.0))
        if record_tof
        else None
    )

    renderer: mujoco.Renderer | None = None
    cam: mujoco.MjvCamera | None = None
    if render_rgb:
        w, h = int(rgb_size[0]), int(rgb_size[1])
        try:
            renderer = mujoco.Renderer(env.model, height=h, width=w)
        except Exception:
            os.environ["MUJOCO_GL"] = "osmesa"
            renderer = mujoco.Renderer(env.model, height=h, width=w)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = env._trunk_body_id
        cam.distance = 0.72
        cam.elevation = -18.0
        cam.azimuth = 135.0

    try:
        for ep_idx in range(max(1, int(episodes))):
            obs, _ = env.reset(seed=seed + ep_idx)
            env.set_command(twist=twist_cmd)
            if tof_sensor is not None:
                tof_sensor.reset()

            extra_state: dict[str, np.ndarray] = {}
            for inp in inputs[1:]:
                shape = [1 if (not isinstance(d, int) or d <= 0) else d for d in inp.shape]
                extra_state[inp.name] = np.zeros(shape, dtype=np.float32)

            recorder.start_episode(
                instruction,
                policy_name=policy_name,
                source="mujoco_bam_m6",
            )
            terminated_flag = False

            for step_idx in range(max_steps):
                cur_obs = np.asarray(obs, dtype=np.float32).copy()
                img: np.ndarray | None = None
                if renderer is not None and cam is not None:
                    renderer.update_scene(env.data, camera=cam)
                    img = renderer.render().copy()

                tof_grid: np.ndarray | None = None
                if tof_sensor is not None:
                    tof_grid = np.asarray(
                        tof_sensor.read(env.data, sim_time=step_idx * CTRL_DT, force=True),
                        dtype=np.float32,
                    )

                feed = {in0_name: cur_obs.reshape(1, OBS_DIM), **extra_state}
                outs = sess.run(None, feed)
                act = np.asarray(outs[0][0], dtype=np.float32)
                if len(outs) > 1 and len(inputs) > 1:
                    for inp, out_val in zip(inputs[1:], outs[1:], strict=False):
                        extra_state[inp.name] = np.asarray(out_val, dtype=np.float32)

                next_obs, reward, terminated, truncated, _info = env.step(act)
                terminated_flag = bool(terminated)
                recorder.add_step(
                    cur_obs,
                    act,
                    reward=float(reward),
                    discount=0.0 if terminated_flag else 1.0,
                    is_terminal=terminated_flag,
                    timestamp_s=round(step_idx * CTRL_DT, 6),
                    image_rgb=img,
                    tof_8x8=tof_grid,
                )
                obs = next_obs
                if terminated or truncated:
                    break

            saved_paths.append(recorder.finish_episode(is_terminal=terminated_flag))
    finally:
        if renderer is not None:
            renderer.close()
        env.close()

    return saved_paths
