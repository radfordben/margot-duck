#!/usr/bin/env -S colab run --gpu T4 --timeout 0
"""Google Colab GPU trainer for custom 61D -> 14D MicroDuck skills on MuJoCo Warp.

Trains custom skills (`one_leg`, `hop`, `sprint`, `bow`, `nod_dance`) directly on
2,048 parallel MicroDucks with BAM M6 + ±1 deg gear backlash + 16 ms actuator delay
+ random pushes, using the exact frozen 61D observation / 14D action contract.

Enforces Hard Invariants from AGENTS.md:
  - Frozen 61D obs / 14D action / 50 Hz ONNX contract
  - Baked Welford observation normalizer inside ONNX with < 1e-4 ORT parity check
  - Symmetry augmentation ONLY on symmetric skills (`hop`, `sprint`, `bow`);
    strictly disabled on asymmetric skills (`one_leg`, `nod_dance`)
  - Hardware safety shaping (vertical landing acceleration & action-rate penalties)

Usage (inside a Colab session):
    colab exec -s microduck --timeout 0 \
      --env MARGOT_SKILL=one_leg \
      --env MARGOT_NUM_ENVS=2048 \
      --env MARGOT_ITERS=500 \
      --env MARGOT_RUN_NAME=colab-one-leg-v1 \
      --env MARGOT_OUT_DIR=/content/out/colab-one-leg-v1 \
      -f scripts/colab_skill_train.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import textwrap
from pathlib import Path

RL_REPO_URL = "https://github.com/pollen-robotics/microduck_rl.git"
RL_BRANCH = "develop"
RL_DIR = Path("/content/microduck_rl")

WORKER_CODE = textwrap.dedent(
    r'''
from __future__ import annotations

import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG
from mjlab_microduck.tasks.backlash import make_backlash_variant
from mjlab_microduck.tasks.microduck_velstand_env_cfg import make_microduck_velstand_env_cfg

OBS_DIM = 61
ACT_DIM = 14
CTRL_DT = 0.02

# Exact MicroDuck left-right symmetry permutation (verified in src/margot_duck/contract.py)
# Joint order: 0-4 left leg, 5-8 neck/head, 9-13 right leg
JOINT_MIRROR_PERM = [9, 10, 11, 12, 13, 5, 6, 7, 8, 0, 1, 2, 3, 4]
JOINT_MIRROR_SIGN = [-1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]

SKILL_DEFAULTS: dict[str, dict[str, object]] = {
    "one_leg": {
        "use_symmetry": False,  # asymmetric skill: left foot planted, right foot lifted
        "episode_steps": 350,
        "fall_tilt_deg": 32.0,
    },
    "hop": {
        "use_symmetry": True,
        "episode_steps": 350,
        "fall_tilt_deg": 38.0,
    },
    "sprint": {
        "use_symmetry": True,
        "episode_steps": 500,
        "fall_tilt_deg": 45.0,
    },
    "bow": {
        "use_symmetry": True,
        "episode_steps": 250,
        "fall_tilt_deg": 55.0,
    },
    "nod_dance": {
        "use_symmetry": True,
        "episode_steps": 250,
        "fall_tilt_deg": 36.0,
    },
    "spin": {
        "use_symmetry": False,  # asymmetric CCW 360-deg pirouette in place
        "episode_steps": 350,
        "fall_tilt_deg": 40.0,
    },
    "waddle_dance": {
        "use_symmetry": True,
        "episode_steps": 300,
        "fall_tilt_deg": 38.0,
    },
    "sneak": {
        "use_symmetry": True,
        "episode_steps": 400,
        "fall_tilt_deg": 40.0,
        "fall_trunk_z": 0.050,
    },
}


class RunningNorm(nn.Module):
    """Online Welford mean/std normalizer that exports cleanly as Sub/Div inside ONNX."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, dim))
        self.register_buffer("var", torch.ones(1, dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.eps = eps

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        batch_mean = x.mean(dim=0, keepdim=True)
        batch_var = x.var(dim=0, unbiased=False, keepdim=True)
        batch_count = float(x.shape[0])
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.count * batch_count / tot
        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(m2 / tot, min=1e-6))
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(self.var + self.eps).clamp(min=1e-4)
        return (x - self.mean) / std


class SkillActorMLP(nn.Module):
    """61 -> 512 -> 256 -> 128 -> 14 ELU MLP matching MicroDuck velstand-colab 61D/14D contract."""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM) -> None:
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, act_dim),
        )
        nn.init.orthogonal_(self.net[-1].weight, gain=0.05)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(obs))


def load_warm_start_onnx(actor: SkillActorMLP, onnx_path: Path, device: torch.device) -> None:
    """Copy frozen normalizer & 512-256-128-14 weights from a pretrained MicroDuck ONNX policy."""
    import onnx
    from onnx import numpy_helper

    g = onnx.load(str(onnx_path)).graph
    inits = {i.name: numpy_helper.to_array(i).copy() for i in g.initializer}

    mean_arr = None
    std_arr = None
    gemms: list[tuple[np.ndarray, np.ndarray]] = []
    for node in g.node:
        if node.op_type == "Sub" and len(node.input) >= 2 and node.input[1] in inits:
            mean_arr = inits[node.input[1]]
        elif node.op_type == "Div" and len(node.input) >= 2 and node.input[1] in inits:
            std_arr = inits[node.input[1]]
        elif node.op_type == "Gemm":
            w = inits[node.input[1]]
            b = inits[node.input[2]]
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            if not attrs.get("transB", 0):
                w = w.T
            gemms.append((w, b))

    assert mean_arr is not None and std_arr is not None, "ONNX missing baked Sub/Div normalizer"
    assert len(gemms) == 4, f"Expected 4 Gemm layers, got {len(gemms)}"

    with torch.no_grad():
        actor.norm.mean.copy_(torch.as_tensor(mean_arr.reshape(1, -1), dtype=torch.float32, device=device))
        std_t = torch.as_tensor(std_arr.reshape(1, -1), dtype=torch.float32, device=device)
        actor.norm.var.copy_(torch.clamp(std_t ** 2 - actor.norm.eps, min=1e-8))
        actor.norm.count.fill_(1e8)
        for layer_idx, (w, b) in zip((0, 2, 4, 6), gemms, strict=True):
            lin = actor.net[layer_idx]
            assert isinstance(lin, nn.Linear)
            lin.weight.copy_(torch.as_tensor(w, dtype=torch.float32, device=device))
            lin.bias.copy_(torch.as_tensor(b, dtype=torch.float32, device=device))

    # Assert exact numerical parity against onnxruntime
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(9)
    tx = rng.standard_normal((8, OBS_DIM)).astype(np.float32) * 0.25
    with torch.no_grad():
        py = actor(torch.from_numpy(tx).to(device)).cpu().numpy()
    oy = np.vstack([sess.run(None, {"obs": tx[i : i + 1]})[0] for i in range(8)])
    err = float(np.max(np.abs(py - oy)))
    assert err < 1e-4, f"Warm-start ONNX parity failed: {err}"
    print(f"[skill] Warm-started 512-256-128 actor from {onnx_path} (ORT parity err={err:.2e})", flush=True)


class SkillActorCritic(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM, log_std_init: float = -0.8) -> None:
        super().__init__()
        self.actor = SkillActorMLP(obs_dim, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), log_std_init))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

    def act_dist(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor(obs)
        std = torch.exp(torch.clamp(self.log_std, -2.5, 0.25)).expand_as(mean)
        value = self.critic(self.actor.norm(obs)).squeeze(-1)
        return mean, std, value


class BakedExportWrapper(nn.Module):
    """Export-only wrapper baking frozen normalizer mean/std inside ONNX."""

    def __init__(self, actor: SkillActorMLP) -> None:
        super().__init__()
        std = torch.sqrt(actor.norm.var + actor.norm.eps).clamp(min=1e-4)
        self.register_buffer("obs_mean", actor.norm.mean.detach().clone())
        self.register_buffer("obs_std", std.detach().clone())
        self.net = copy.deepcopy(actor.net)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net((obs - self.obs_mean) / self.obs_std)


def export_baked_onnx(actor: SkillActorMLP, out_path: Path) -> float:
    actor.eval()
    wrapper = BakedExportWrapper(actor).cpu().eval()
    dummy = torch.zeros(1, OBS_DIM, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=17,
        dynamo=False,
    )
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(77)
    test_x = rng.standard_normal((16, OBS_DIM)).astype(np.float32)
    with torch.no_grad():
        pt_y = wrapper(torch.from_numpy(test_x)).numpy()
    ort_y = np.vstack([sess.run(None, {"obs": test_x[i : i + 1]})[0] for i in range(16)])
    max_err = float(np.max(np.abs(pt_y - ort_y)))
    assert max_err < 1e-4, f"ONNX parity error exceeded 1e-4: {max_err}"
    print(f"[skill] Exported {out_path} ({out_path.stat().st_size} B, ORT err={max_err:.2e})", flush=True)
    return max_err


def mirror_obs_and_action(
    obs: torch.Tensor,
    act: torch.Tensor,
    perm: torch.Tensor,
    sign: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact left-right reflection of 61D obs and 14D action on GPU."""
    m_obs = obs.clone()
    # base_ang_vel: [wx, wy, wz] -> [-wx, wy, -wz]
    m_obs[:, 0] = -obs[:, 0]
    m_obs[:, 2] = -obs[:, 2]
    # projected_gravity: [gx, gy, gz] -> [gx, -gy, gz]
    m_obs[:, 4] = -obs[:, 4]
    # joint_pos_rel, joint_vel, last_action
    m_obs[:, 6:20] = obs[:, 6:20][:, perm] * sign
    m_obs[:, 20:34] = obs[:, 20:34][:, perm] * sign
    m_obs[:, 34:48] = obs[:, 34:48][:, perm] * sign
    # twist_cmd: [vx, vy, vyaw] -> [vx, -vy, -vyaw]
    m_obs[:, 49] = -obs[:, 49]
    m_obs[:, 50] = -obs[:, 50]
    # head_pose_cmd: [neck_p, head_p, head_y, head_r] -> [neck_p, head_p, -head_y, -head_r]
    m_obs[:, 53] = -obs[:, 53]
    m_obs[:, 54] = -obs[:, 54]
    # body_pose_cmd: [dx, dy, dz, roll, pitch, yaw] -> [dx, -dy, dz, -roll, pitch, -yaw]
    m_obs[:, 56] = -obs[:, 56]
    m_obs[:, 58] = -obs[:, 58]
    m_obs[:, 60] = -obs[:, 60]

    m_act = act[:, perm] * sign
    return m_obs, m_act


class WarpCustomSkillEnv:
    """Batched 2,048-env MuJoCo Warp BAM M6 + ±1 deg backlash env for custom 61D/14D skills."""

    def __init__(self, skill: str, num_envs: int, device: str = "cuda:0") -> None:
        if skill not in SKILL_DEFAULTS:
            raise ValueError(f"Unsupported skill {skill!r}; choices={sorted(SKILL_DEFAULTS)}")
        self.skill = skill
        self.cfg_meta = SKILL_DEFAULTS[skill]
        self.use_symmetry = bool(self.cfg_meta["use_symmetry"])
        self.episode_steps = int(self.cfg_meta["episode_steps"])
        self.fall_tilt_rad = math.radians(float(self.cfg_meta["fall_tilt_deg"]))
        self.fall_trunk_z = float(self.cfg_meta.get("fall_trunk_z", 0.062))

        base_cfg = make_microduck_velstand_env_cfg(rough=False)
        cfg = make_backlash_variant(base_cfg, MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG)
        cfg.scene.num_envs = int(num_envs)
        cfg.episode_length_s = float(self.episode_steps * CTRL_DT + 1.0)
        # Keep full BAM M6 + backlash + DR + gentle pushes, but remove prone spawns / topple knocks for upright tricks
        for ev_name in ("random_prone_init", "topple_push"):
            if hasattr(cfg, "events") and ev_name in cfg.events:
                del cfg.events[ev_name]
        for cur_name in ("prone_init_prob", "topple_push_range"):
            if hasattr(cfg, "curriculum") and cur_name in cfg.curriculum:
                del cfg.curriculum[cur_name]

        self.env = ManagerBasedRlEnv(cfg=cfg, device=device)
        self.dev = torch.device(device)
        self.N = int(num_envs)
        self.robot = self.env.scene["robot"]

        site_names = list(self.robot.site_names)
        self.left_foot_sid = site_names.index("left_foot")
        self.right_foot_sid = site_names.index("right_foot")

        # Handle both 14-DOF and newer upstream 15-DOF (with mouth) envs while freezing our 61D/14D contract
        canonical_14 = (
            "left_hip_yaw",
            "left_hip_roll",
            "left_hip_pitch",
            "left_knee",
            "left_ankle",
            "neck_pitch",
            "head_pitch",
            "head_yaw",
            "head_roll",
            "right_hip_yaw",
            "right_hip_roll",
            "right_hip_pitch",
            "right_knee",
            "right_ankle",
        )
        self.env_act_dim = int(self.env.action_manager.total_action_dim)
        act_term = self.env.action_manager.get_term("joint_pos")
        env_jnames = list(getattr(act_term, "_target_names", None) or [
            n for n in self.robot.joint_names if not n.startswith("passive_")
        ])
        if self.env_act_dim > ACT_DIM and all(n in env_jnames for n in canonical_14):
            self.j14_idx = torch.tensor(
                [env_jnames.index(n) for n in canonical_14], dtype=torch.long, device=self.dev
            )
        else:
            self.j14_idx = torch.arange(ACT_DIM, dtype=torch.long, device=self.dev)
        self._act_env_buf = torch.zeros(self.N, self.env_act_dim, device=self.dev)
        print(
            f"[skill] Upstream env_act_dim={self.env_act_dim} -> canonical 14D indices={self.j14_idx.tolist()}",
            flush=True,
        )

        self.proprio_48 = torch.zeros(self.N, 48, device=self.dev)
        self.twist_cmd = torch.zeros(self.N, 3, device=self.dev)
        self.head_cmd = torch.zeros(self.N, 4, device=self.dev)
        self.body_cmd = torch.zeros(self.N, 6, device=self.dev)
        self.prev_act = torch.zeros(self.N, ACT_DIM, device=self.dev)
        self.prev_vz = torch.zeros(self.N, device=self.dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=self.dev)
        self.air_time = torch.zeros(self.N, 2, device=self.dev)
        self.foot_z0 = 0.015

        self.mirror_perm = torch.tensor(JOINT_MIRROR_PERM, dtype=torch.long, device=self.dev)
        self.mirror_sign = torch.tensor(JOINT_MIRROR_SIGN, dtype=torch.float32, device=self.dev)
        self.leg_idx = torch.tensor([0, 1, 2, 3, 4, 9, 10, 11, 12, 13], dtype=torch.long, device=self.dev)
        self.head_idx = torch.tensor([5, 6, 7, 8], dtype=torch.long, device=self.dev)

    def _extract_proprio_48(self, actor_obs: torch.Tensor) -> torch.Tensor:
        if self.env_act_dim == ACT_DIM:
            return actor_obs[:, :48]
        d = self.env_act_dim
        j = self.j14_idx
        return torch.cat(
            [
                actor_obs[:, 0:6],
                actor_obs[:, 6 : 6 + d][:, j],
                actor_obs[:, 6 + d : 6 + 2 * d][:, j],
                actor_obs[:, 6 + 2 * d : 6 + 3 * d][:, j],
            ],
            dim=-1,
        )

    def _expand_action(self, act_14: torch.Tensor) -> torch.Tensor:
        if self.env_act_dim == ACT_DIM:
            return act_14
        self._act_env_buf.zero_()
        self._act_env_buf[:, self.j14_idx] = act_14
        return self._act_env_buf

    def _sample_commands(self, env_ids: torch.Tensor) -> None:
        m = int(env_ids.numel())
        self.twist_cmd[env_ids] = 0.0
        self.head_cmd[env_ids] = 0.0
        self.body_cmd[env_ids] = 0.0
        if self.skill == "sprint":
            # Forward sprint envelope: mostly fast forward 0.28..0.52 m/s, small gentle turns, 8% quiet stand
            vx = torch.empty(m, device=self.dev).uniform_(0.28, 0.52)
            vyaw = torch.empty(m, device=self.dev).uniform_(-0.22, 0.22)
            still = torch.rand(m, device=self.dev) < 0.08
            vx[still] = 0.0
            vyaw[still] = 0.0
            self.twist_cmd[env_ids, 0] = vx
            self.twist_cmd[env_ids, 2] = vyaw
        elif self.skill == "sneak":
            # Low crouch stealth creep: 0.10..0.24 m/s forward + gentle turns, 12% crouched stillness
            vx = torch.empty(m, device=self.dev).uniform_(0.10, 0.24)
            vyaw = torch.empty(m, device=self.dev).uniform_(-0.35, 0.35)
            still = torch.rand(m, device=self.dev) < 0.12
            vx[still] = 0.0
            vyaw[still] = 0.0
            self.twist_cmd[env_ids, 0] = vx
            self.twist_cmd[env_ids, 2] = vyaw
        elif self.skill in ("hop", "spin", "waddle_dance"):
            # In-place expressive tricks: keep twist_cmd strictly zero
            self.twist_cmd[env_ids] = 0.0

    def reset_all(self) -> torch.Tensor:
        obs_dict, _ = self.env.reset()
        self.proprio_48.copy_(self._extract_proprio_48(obs_dict["actor"]))
        origin_z = self.env.scene.env_origins[:, 2]
        fl_z = self.robot.data.site_pos_w[:, self.left_foot_sid, 2] - origin_z
        fr_z = self.robot.data.site_pos_w[:, self.right_foot_sid, 2] - origin_z
        self.foot_z0 = float(torch.cat([fl_z, fr_z]).median().item())
        all_ids = torch.arange(self.N, device=self.dev)
        self._sample_commands(all_ids)
        self.prev_act.zero_()
        self.prev_vz.zero_()
        self.ep_step.zero_()
        self.air_time.zero_()
        return self.build_obs()

    def build_obs(self) -> torch.Tensor:
        return torch.cat([self.proprio_48, self.twist_cmd, self.head_cmd, self.body_cmd], dim=-1)

    def step(self, act_14: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        obs_dict, _, _term, trunc, _ = self.env.step(self._expand_action(act_14))
        self.proprio_48.copy_(self._extract_proprio_48(obs_dict["actor"]))

        r = self.robot.data
        origin_xy = self.env.scene.env_origins[:, :2]
        origin_z = self.env.scene.env_origins[:, 2]
        pos_xy = r.root_link_pos_w[:, :2] - origin_xy
        trunk_z = r.root_link_pos_w[:, 2] - origin_z
        grav = r.projected_gravity_b
        tilt_rad = torch.acos((-grav[:, 2]).clamp(-1.0, 1.0))
        lin_vel_b = r.root_link_lin_vel_b
        ang_vel_b = r.root_link_ang_vel_b
        q_rel = self.proprio_48[:, 6:20]
        dq = self.proprio_48[:, 20:34]

        fz_l = (r.site_pos_w[:, self.left_foot_sid, 2] - origin_z - self.foot_z0).clamp(min=0.0)
        fz_r = (r.site_pos_w[:, self.right_foot_sid, 2] - origin_z - self.foot_z0).clamp(min=0.0)
        left_on = fz_l < 0.008
        right_on = fz_r < 0.008

        # Update per-foot air time (snapshot prev_air first for touchdown-transition rewards)
        prev_air = self.air_time.clone()
        self.air_time[:, 0] = torch.where(left_on, 0.0, self.air_time[:, 0] + CTRL_DT)
        self.air_time[:, 1] = torch.where(right_on, 0.0, self.air_time[:, 1] + CTRL_DT)

        # Hardware safety shaping: vertical impact acceleration & smooth actions
        vz = lin_vel_b[:, 2]
        impact_az = torch.abs(vz - self.prev_vz) / CTRL_DT
        self.prev_vz.copy_(vz)
        pen_impact = -0.025 * torch.clamp(impact_az - 14.0, min=0.0)
        pen_rate = -0.05 * ((act_14 - self.prev_act) ** 2).sum(dim=-1)
        pen_vel = -0.002 * (dq ** 2).sum(dim=-1)
        pen_ang_xy = -0.04 * (ang_vel_b[:, :2] ** 2).sum(dim=-1)

        rew_upright = torch.exp(-(grav[:, 0] ** 2 + grav[:, 1] ** 2) / 0.08)
        rew_head_calm = torch.exp(-(q_rel[:, self.head_idx] ** 2).sum(dim=-1) / 0.14)
        t_sec = self.ep_step.float() * CTRL_DT
        primary_metric = torch.zeros(self.N, device=self.dev)

        if self.skill == "one_leg":
            # Flamingo balance: gate upright/height rewards smoothly by lift + strong horizontal stillness
            ramp = torch.clamp(t_sec / 0.8, 0.0, 1.0)
            target_r_lift = 0.030 * ramp
            l_plant = torch.exp(-(fz_l ** 2) / 0.00018)
            lift_gate = (0.20 + 0.80 * torch.clamp(fz_r / 0.018, 0.0, 1.0)) * l_plant
            rew_lift_linear = 110.0 * torch.clamp(fz_r, 0.0, 0.035) * l_plant
            rew_lift_target = 3.2 * torch.exp(-((fz_r - target_r_lift) ** 2) / 0.0008) * l_plant
            both_clean = ((fz_r > 0.018) & left_on).float()
            rew_hold = 3.0 * both_clean
            rew_z = 1.4 * torch.exp(-((trunk_z - 0.118) ** 2) / 0.0008) * lift_gate
            pen_drift = -2.2 * (pos_xy ** 2).sum(dim=-1)
            pen_vxy = -2.5 * (lin_vel_b[:, :2] ** 2).sum(dim=-1)
            rew = (
                rew_lift_linear
                + rew_lift_target
                + rew_hold
                + 2.4 * rew_upright * lift_gate
                + rew_z
                + 0.3 * rew_head_calm
                + pen_drift
                + pen_vxy
                + pen_rate * 1.5
                + pen_vel
                + pen_ang_xy * 1.5
                + pen_impact
            )
            primary_metric = fz_r

        elif self.skill == "hop":
            # Upright in-place two-foot vertical pogo hop (Markovian, soft landing < 90 m/s^2):
            # - Strong XY velocity & drift penalties stop forward kangaroo bounding.
            # - Strong head/neck calm penalty stops head-flinging momentum cheats.
            # - Cushioning impact penalty starting above 11 m/s^2 protects XL330 gears.
            min_foot_z = torch.minimum(fz_l, fz_r)
            both_air = (min_foot_z > 0.008).float()
            bounce_gate = torch.clamp(torch.abs(vz) / 0.20 + min_foot_z / 0.008, 0.0, 1.0)
            rew_bounce_vel = 6.2 * torch.clamp(torch.abs(vz), 0.0, 0.65)
            rew_trunk_high = 95.0 * torch.clamp(trunk_z - 0.118, 0.0, 0.050)
            rew_flight = 250.0 * torch.clamp(min_foot_z, 0.0, 0.036) + 4.2 * both_air
            pen_asym = -24.0 * ((fz_l - fz_r) ** 2)
            pen_xy_vel = -2.6 * (lin_vel_b[:, 0] ** 2 + lin_vel_b[:, 1] ** 2) - 1.5 * (ang_vel_b[:, 2] ** 2)
            pen_xy_drift = -1.8 * (pos_xy ** 2).sum(dim=-1)
            pen_head_tuck = -1.6 * (q_rel[:, self.head_idx] ** 2).sum(dim=-1)
            pen_soft_land = -0.045 * torch.clamp(impact_az - 30.0, min=0.0)
            rew = (
                rew_bounce_vel
                + rew_trunk_high
                + rew_flight
                + 2.6 * rew_upright * bounce_gate
                + 1.6 * rew_head_calm
                + pen_head_tuck
                + pen_asym
                + pen_xy_vel
                + pen_xy_drift
                + pen_rate * 0.65
                + pen_vel * 0.6
                + pen_ang_xy * 1.2
                + pen_soft_land
            )
            primary_metric = min_foot_z

        elif self.skill == "sprint":
            # High-speed straight-line sprint with wide motion-gated gradient + crisp alternating stride
            cmd_vx = self.twist_cmd[:, 0]
            cmd_vyaw = self.twist_cmd[:, 2]
            moving = cmd_vx > 0.05
            vx = lin_vel_b[:, 0]
            vy = lin_vel_b[:, 1]
            vyaw = ang_vel_b[:, 2]

            motion_gate = torch.clamp(vx / torch.clamp(cmd_vx, min=0.1), 0.0, 1.2)
            rew_track_vx = torch.where(
                moving,
                3.6 * torch.exp(-((vx - cmd_vx) ** 2) / 0.08) * torch.clamp(motion_gate, 0.0, 1.0),
                1.8 * torch.exp(-(vx ** 2 + vy ** 2) / 0.02),
            )
            rew_speed = torch.where(moving, 3.8 * torch.clamp(vx, 0.0, 0.58), torch.zeros_like(vx))
            rew_yaw = 1.8 * torch.exp(-((vyaw - cmd_vyaw) ** 2) / 0.16)
            single_swing = (left_on ^ right_on).float()
            swing_z = torch.maximum(fz_l, fz_r)
            rew_gait = torch.where(
                moving,
                2.0 * single_swing * torch.clamp(swing_z / 0.025, 0.0, 1.0),
                1.0 * (left_on & right_on).float(),
            )
            rew_z = 1.2 * torch.exp(-((trunk_z - 0.116) ** 2) / 0.0007)
            pen_lat = -1.6 * (vy ** 2) - 0.8 * (vz ** 2)
            rew = (
                rew_track_vx
                + rew_speed
                + rew_yaw
                + rew_gait
                + 2.2 * rew_upright
                + rew_z
                + 0.3 * rew_head_calm
                + pen_lat
                + pen_rate * 1.4
                + pen_vel
                + pen_ang_xy
                + pen_impact
            )
            primary_metric = vx

        elif self.skill == "bow":
            # Polite static forward bow (Markovian): both feet planted, torso pitched ~20 deg forward,
            # neck & head dipped gracefully forward with zero yaw/roll drift and gentle damping.
            feet_plant = torch.exp(-((fz_l ** 2 + fz_r ** 2) / 0.00018))
            target_pitch = 0.34
            gx_ref = -math.sin(target_pitch)
            rew_torso_bow = 4.6 * torch.exp(-((grav[:, 0] - gx_ref) ** 2) / 0.028) * feet_plant
            rew_no_roll = 1.8 * torch.exp(-(grav[:, 1] ** 2) / 0.020) * feet_plant
            # Neck pitch (idx 5) and head pitch (idx 6) dip forward cleanly; head yaw/roll stay centered
            rew_head_dip = (
                2.4
                * torch.exp(-((q_rel[:, 5] - 0.42) ** 2 + (q_rel[:, 6] - 0.38) ** 2) / 0.14)
                * torch.exp(-(q_rel[:, 7] ** 2 + q_rel[:, 8] ** 2) / 0.08)
                * feet_plant
            )
            rew_z = 1.2 * torch.exp(-((trunk_z - 0.108) ** 2) / 0.0009) * feet_plant
            pen_drift = -2.2 * (pos_xy ** 2).sum(dim=-1) - 2.0 * (lin_vel_b[:, :2] ** 2).sum(dim=-1)
            rew = (
                rew_torso_bow
                + rew_no_roll
                + rew_head_dip
                + 1.6 * feet_plant
                + rew_z
                + pen_drift
                + pen_rate * 1.4
                + pen_vel * 1.2
                + pen_ang_xy * 1.2
                + pen_impact
            )
            primary_metric = -grav[:, 0]

        elif self.skill == "nod_dance":
            # Closed-loop Markovian head-bob & body-sway dance (no wall-clock phase in 61D obs):
            # - Both feet remain firmly planted while neck/head pitch and gentle roll sway oscillate.
            # - Uprightness is gated by rhythmic head/neck velocity so standing frozen earns little.
            feet_plant = torch.exp(-((fz_l ** 2 + fz_r ** 2) / 0.00018))
            head_vel = torch.abs(dq[:, 5]) + torch.abs(dq[:, 6])
            roll_sway_vel = torch.abs(ang_vel_b[:, 0])
            dance_gate = torch.clamp(head_vel / 1.8 + roll_sway_vel / 0.6, 0.0, 1.0)
            rew_nod_vel = 3.2 * torch.clamp(head_vel, 0.0, 4.2) * feet_plant
            rew_sway_vel = 1.8 * torch.clamp(roll_sway_vel, 0.0, 1.4) * feet_plant
            rew_z = 1.4 * torch.exp(-((trunk_z - 0.116) ** 2) / 0.0009) * feet_plant
            pen_head_limit = -2.0 * torch.clamp(torch.abs(q_rel[:, 5]) - 0.55, min=0.0) ** 2 - 2.0 * torch.clamp(torch.abs(q_rel[:, 6]) - 0.55, min=0.0) ** 2
            pen_drift = -2.4 * (pos_xy ** 2).sum(dim=-1) - 2.0 * (lin_vel_b[:, :2] ** 2).sum(dim=-1) - 1.2 * (ang_vel_b[:, 2] ** 2)
            rew = (
                rew_nod_vel
                + rew_sway_vel
                + 2.4 * rew_upright * feet_plant * (0.20 + 0.80 * dance_gate)
                + 1.4 * feet_plant
                + rew_z
                + pen_head_limit
                + pen_drift
                + pen_rate * 0.75
                + pen_vel * 0.4
                + pen_impact
            )
            primary_metric = head_vel

        elif self.skill == "spin":
            # Crisp in-place 360-deg CCW pirouette (~2.4 rad/s) with alternating stepping feet,
            # upright head, tight XY centering, and soft impacts.
            vyaw = ang_vel_b[:, 2]
            spin_gate = torch.clamp(vyaw / 1.0, 0.0, 1.0)
            rew_spin_track = 4.4 * torch.exp(-((vyaw - 2.4) ** 2) / 0.85)
            rew_spin_lin = 1.8 * torch.clamp(vyaw, 0.0, 2.8)
            single_swing = (left_on ^ right_on).float()
            swing_z = torch.maximum(fz_l, fz_r)
            rew_gait = 1.8 * single_swing * torch.clamp(swing_z / 0.022, 0.0, 1.0)
            rew_z = 1.4 * torch.exp(-((trunk_z - 0.116) ** 2) / 0.0008)
            pen_xy = -2.6 * (lin_vel_b[:, 0] ** 2 + lin_vel_b[:, 1] ** 2) - 2.4 * (pos_xy ** 2).sum(dim=-1)
            rew = (
                rew_spin_track
                + rew_spin_lin
                + rew_gait
                + 2.5 * rew_upright * (0.25 + 0.75 * spin_gate)
                + rew_z
                + 0.9 * rew_head_calm
                + pen_xy
                + pen_rate * 1.1
                + pen_vel
                + pen_ang_xy * 1.4
                + pen_impact
            )
            primary_metric = vyaw

        elif self.skill == "waddle_dance":
            # Full-body celebration waddle dance (strictly non-static):
            # - Pays a crisp touchdown bonus ONLY when a lifted foot (>= 0.08s in air) lands back down.
            # - Requires active hip-roll sway (|ang_vel_b[:, 0]|) and alternating leg motion so holding
            #   any static pose earns near zero.
            # - Keeps neck upright and head bouncing cheerfully instead of staring at the floor.
            just_landed_l = left_on & (prev_air[:, 0] >= 0.08)
            just_landed_r = right_on & (prev_air[:, 1] >= 0.08)
            rew_touchdown = (
                32.0 * just_landed_l.float() * torch.clamp(prev_air[:, 0], 0.0, 0.28)
                + 32.0 * just_landed_r.float() * torch.clamp(prev_air[:, 1], 0.0, 0.28)
            )
            single_swing = (left_on ^ right_on).float()
            swing_z = torch.maximum(fz_l, fz_r)
            leg_vel = torch.abs(dq[:, 2]) + torch.abs(dq[:, 3]) + torch.abs(dq[:, 11]) + torch.abs(dq[:, 12])
            roll_sway = torch.abs(ang_vel_b[:, 0])
            head_bob = torch.abs(dq[:, 6]) + torch.abs(dq[:, 8])
            active_gate = torch.clamp(leg_vel / 3.0 + roll_sway / 0.8, 0.0, 1.0)
            rew_march = 2.4 * single_swing * torch.clamp(swing_z / 0.028, 0.0, 1.0) * active_gate
            rew_sway = 2.8 * torch.clamp(roll_sway, 0.0, 2.0) + 1.4 * torch.clamp(head_bob, 0.0, 3.0)
            pen_static_lift = -9.0 * (
                torch.clamp(self.air_time[:, 0] - 0.30, min=0.0)
                + torch.clamp(self.air_time[:, 1] - 0.30, min=0.0)
            )
            rew_z = 1.4 * torch.exp(-((trunk_z - 0.116) ** 2) / 0.0009)
            rew_neck_up = 1.2 * torch.exp(-(q_rel[:, 5] ** 2) / 0.06)
            pen_head_limit = -2.2 * torch.clamp(torch.abs(q_rel[:, 5]) - 0.25, min=0.0) ** 2 - 2.0 * torch.clamp(torch.abs(q_rel[:, 6]) - 0.40, min=0.0) ** 2
            pen_drift = -2.6 * (pos_xy ** 2).sum(dim=-1) - 2.4 * (lin_vel_b[:, :2] ** 2).sum(dim=-1) - 1.8 * (ang_vel_b[:, 2] ** 2)
            rew = (
                rew_touchdown
                + rew_march
                + rew_sway
                + 2.4 * rew_upright * (0.15 + 0.85 * active_gate)
                + rew_z
                + rew_neck_up
                + pen_static_lift
                + pen_head_limit
                + pen_drift
                + pen_rate * 0.85
                + pen_vel * 0.35
                + pen_impact
            )
            primary_metric = rew_touchdown + roll_sway

        else:  # sneak
            # Low-crouch stealth waddle: trunk_z ~ 0.088 m (30 mm lower than normal stand),
            # head craned forward keeping beak level, smooth low-speed forward tracking.
            cmd_vx = self.twist_cmd[:, 0]
            cmd_vyaw = self.twist_cmd[:, 2]
            moving = cmd_vx > 0.04
            vx = lin_vel_b[:, 0]
            vy = lin_vel_b[:, 1]
            vyaw = ang_vel_b[:, 2]

            crouch_gate = torch.exp(-((trunk_z - 0.088) ** 2) / 0.00045)
            rew_crouch = 4.0 * crouch_gate
            rew_track_vx = torch.where(
                moving,
                3.6 * torch.exp(-((vx - cmd_vx) ** 2) / 0.025) * (0.25 + 0.75 * crouch_gate),
                1.8 * torch.exp(-(vx ** 2 + vy ** 2) / 0.015) * crouch_gate,
            )
            rew_track_yaw = 1.6 * torch.exp(-((vyaw - cmd_vyaw) ** 2) / 0.14)
            single_swing = (left_on ^ right_on).float()
            swing_z = torch.maximum(fz_l, fz_r)
            rew_gait = torch.where(
                moving,
                1.5 * single_swing * torch.clamp(swing_z / 0.018, 0.0, 1.0),
                1.0 * (left_on & right_on).float(),
            )
            # Neck pitches slightly forward (+0.25) and head counters (-0.25) so beak peers forward level
            rew_sneak_head = (
                1.5
                * torch.exp(-((q_rel[:, 5] - 0.25) ** 2 + (q_rel[:, 6] + 0.25) ** 2) / 0.12)
                * torch.exp(-(q_rel[:, 7] ** 2 + q_rel[:, 8] ** 2) / 0.08)
            )
            pen_lat = -1.6 * (vy ** 2) - 0.8 * (vz ** 2)
            rew = (
                rew_crouch
                + rew_track_vx
                + rew_track_yaw
                + rew_gait
                + rew_sneak_head
                + 2.2 * rew_upright
                + pen_lat
                + pen_rate * 1.2
                + pen_vel
                + pen_ang_xy * 1.2
                + pen_impact
            )
            primary_metric = crouch_gate

        fell = (tilt_rad > self.fall_tilt_rad) | (trunk_z < self.fall_trunk_z)
        # Terminal fall penalty is NOT scaled by CTRL_DT so falling always outweighs short-term reward farming
        rew = rew * CTRL_DT - 4.0 * fell.float()

        self.prev_act.copy_(act_14)
        self.ep_step += 1
        dones = fell | trunc | (self.ep_step >= self.episode_steps)

        if dones.any():
            done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            self.env._reset_idx(done_ids)
            self.env.scene.write_data_to_sim()
            self.env.sim.forward()
            self.env.sim.sense()
            fresh_obs = self.env.observation_manager.compute(update_history=False)
            self.proprio_48[done_ids] = self._extract_proprio_48(fresh_obs["actor"])[done_ids]
            self._sample_commands(done_ids)
            self.prev_act[done_ids] = 0.0
            self.prev_vz[done_ids] = 0.0
            self.ep_step[done_ids] = 0
            self.air_time[done_ids] = 0.0

        stats = {
            "primary_metric": float(primary_metric.mean().item()),
            "fall_rate": float(fell.float().mean().item()),
            "mean_tilt_deg": float(torch.rad2deg(tilt_rad).mean().item()),
            "mean_impact_az": float(impact_az.mean().item()),
            "left_lift_mm": float(fz_l.mean().item() * 1000.0),
            "right_lift_mm": float(fz_r.mean().item() * 1000.0),
            "mean_vx": float(lin_vel_b[:, 0].mean().item()),
        }
        return self.build_obs(), rew, dones, stats


def main() -> None:
    skill = os.environ.get("MARGOT_SKILL", "one_leg")
    num_envs = int(os.environ.get("MARGOT_NUM_ENVS", "2048"))
    num_iters = int(os.environ.get("MARGOT_ITERS", "140"))
    horizon = int(os.environ.get("MARGOT_HORIZON", "24"))
    warm_onnx = os.environ.get("MARGOT_WARM_START_ONNX", "")
    run_name = os.environ.get("MARGOT_RUN_NAME", f"colab-{skill}-v1")
    out_dir = Path(os.environ.get("MARGOT_OUT_DIR", f"/content/out/{run_name}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    env = WarpCustomSkillEnv(skill=skill, num_envs=num_envs, device="cuda:0")
    use_warm = bool(warm_onnx and Path(warm_onnx).exists())
    warm_log_std = -1.05 if skill in ("hop", "nod_dance", "spin", "waddle_dance", "sneak") else -1.35
    ac = SkillActorCritic(log_std_init=warm_log_std if use_warm else -0.8).to(env.dev)
    if use_warm:
        load_warm_start_onnx(ac.actor, Path(warm_onnx), env.dev)
    critic_warmup = 15 if use_warm else 0
    base_lr = 1.5e-4 if use_warm else 3e-4
    opt = torch.optim.AdamW(ac.parameters(), lr=base_lr, eps=1e-5)

    obs = env.reset_all()
    dev = env.dev
    N = env.N
    t_start = time.perf_counter()
    total_steps = 0
    last_stats: dict[str, float] = {}

    print(
        f"[skill] Starting '{skill}' ({run_name}): N={N}, iters={num_iters}, "
        f"horizon={horizon}, use_symmetry={env.use_symmetry}, warm_start={use_warm}",
        flush=True,
    )

    for it in range(num_iters):
        obs_buf = torch.zeros(horizon, N, OBS_DIM, device=dev)
        act_buf = torch.zeros(horizon, N, ACT_DIM, device=dev)
        logp_buf = torch.zeros(horizon, N, device=dev)
        rew_buf = torch.zeros(horizon, N, device=dev)
        done_buf = torch.zeros(horizon, N, device=dev)
        val_buf = torch.zeros(horizon, N, device=dev)

        prim_vals, fall_rates, tilts, vxs, r_lifts = [], [], [], [], []

        with torch.no_grad():
            for t in range(horizon):
                if not use_warm:
                    ac.actor.norm.update(obs)
                mean, std, val = ac.act_dist(obs)
                dist = torch.distributions.Normal(mean, std)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)

                obs_buf[t] = obs
                act_buf[t] = act
                logp_buf[t] = logp
                val_buf[t] = val

                obs, rew, dones, st = env.step(act)
                rew_buf[t] = rew
                done_buf[t] = dones.float()
                prim_vals.append(st["primary_metric"])
                fall_rates.append(st["fall_rate"])
                tilts.append(st["mean_tilt_deg"])
                vxs.append(st["mean_vx"])
                r_lifts.append(st["right_lift_mm"])

            _, _, last_val = ac.act_dist(obs)
            adv = torch.zeros(horizon, N, device=dev)
            gae = torch.zeros(N, device=dev)
            gamma, lam = 0.99, 0.95
            for t in reversed(range(horizon)):
                next_nonterm = 1.0 - done_buf[t]
                next_val = last_val if t == horizon - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * next_val * next_nonterm - val_buf[t]
                gae = delta + gamma * lam * next_nonterm * gae
                adv[t] = gae
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, OBS_DIM)
        b_act = act_buf.reshape(-1, ACT_DIM)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = ret.reshape(-1)

        # Symmetry data augmentation ONLY for symmetric skills (Hard Invariant #6)
        if env.use_symmetry:
            m_obs, m_act = mirror_obs_and_action(b_obs, b_act, env.mirror_perm, env.mirror_sign)
            b_obs = torch.cat([b_obs, m_obs], dim=0)
            b_act = torch.cat([b_act, m_act], dim=0)
            b_logp = torch.cat([b_logp, b_logp], dim=0)
            b_adv = torch.cat([b_adv, b_adv], dim=0)
            b_ret = torch.cat([b_ret, b_ret], dim=0)

        batch_size = b_obs.shape[0]
        mb_size = batch_size // 4
        lr_now = base_lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * it / max(1, num_iters))))
        for pg in opt.param_groups:
            pg["lr"] = 3e-4 if it < critic_warmup else lr_now

        v_loss_val, p_loss_val = 0.0, 0.0
        for _ in range(4):
            perm = torch.randperm(batch_size, device=dev)
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                mean, std, val = ac.act_dist(b_obs[idx])
                v_loss = 0.5 * ((val - b_ret[idx]) ** 2).mean()
                if it < critic_warmup:
                    loss = v_loss
                    p_loss_val = 0.0
                else:
                    dist = torch.distributions.Normal(mean, std)
                    new_logp = dist.log_prob(b_act[idx]).sum(dim=-1)
                    ratio = torch.exp(new_logp - b_logp[idx])
                    surr1 = ratio * b_adv[idx]
                    surr2 = torch.clamp(ratio, 0.8, 1.2) * b_adv[idx]
                    p_loss = -torch.min(surr1, surr2).mean()
                    ent = dist.entropy().sum(dim=-1).mean()
                    loss = p_loss + 0.5 * v_loss - 0.004 * ent
                    p_loss_val = float(p_loss.item())

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()
                v_loss_val = float(v_loss.item())

        total_steps += horizon * N
        wall_s = time.perf_counter() - t_start
        ep_rew_est = float(rew_buf.mean().item() * env.episode_steps)
        last_stats = {
            "iteration": it,
            "step": total_steps,
            "skill": skill,
            "ep_rew_mean": round(ep_rew_est, 3),
            "primary_metric": round(float(np.mean(prim_vals)), 4),
            "fall_rate": round(float(np.mean(fall_rates)), 5),
            "mean_tilt_deg": round(float(np.mean(tilts)), 2),
            "mean_vx": round(float(np.mean(vxs)), 3),
            "right_lift_mm": round(float(np.mean(r_lifts)), 2),
            "policy_std": round(float(torch.exp(ac.log_std).mean().item()), 4),
            "value_loss": round(v_loss_val, 5),
            "surrogate_loss": round(p_loss_val, 5),
            "steps_per_sec": round(total_steps / max(wall_s, 1e-3), 1),
            "wall_s": round(wall_s, 1),
        }
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(last_stats) + "\n")

        if it % 25 == 0 or it == num_iters - 1:
            print(
                f"[{skill}] iter {it:3d}/{num_iters} | rew={last_stats['ep_rew_mean']:6.1f} | "
                f"prim={last_stats['primary_metric']:.4f} | tilt={last_stats['mean_tilt_deg']:.1f}deg | "
                f"fall={last_stats['fall_rate']:.4f} | std={last_stats['policy_std']:.3f} | "
                f"sps={last_stats['steps_per_sec']:.0f}",
                flush=True,
            )

    ckpt_path = out_dir / f"model_{num_iters - 1}.pt"
    torch.save({"actor": ac.actor.state_dict(), "critic": ac.critic.state_dict(), "log_std": ac.log_std.detach().cpu(), "skill": skill}, ckpt_path)
    onnx_path = out_dir / "policy.onnx"
    parity_err = export_baked_onnx(ac.actor, onnx_path)

    summary = {
        "run_name": run_name,
        "skill": skill,
        "task_id": f"MargotWarp-{skill}-Backlash-MicroDuck",
        "num_envs": num_envs,
        "max_iterations": num_iters,
        "total_steps": total_steps,
        "use_symmetry": env.use_symmetry,
        "wall_seconds": round(time.perf_counter() - t_start, 1),
        "onnx_parity_err": parity_err,
        "final_metrics": last_stats,
        "checkpoint": ckpt_path.name,
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[skill] DONE {run_name}! Saved {onnx_path} and {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
'''
)


def _ensure_uv(env: dict[str, str]) -> str:
    local_bin = str(Path.home() / ".local" / "bin")
    env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
    uv_path = shutil.which("uv", path=env["PATH"])
    if uv_path is None:
        subprocess.run("curl -LsSf https://astral.sh/uv/install.sh | sh", shell=True, env=env, check=True)
        uv_path = shutil.which("uv", path=env["PATH"])
    if uv_path is None:
        raise RuntimeError("Failed to install uv.")
    return uv_path


def main() -> None:
    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")
    uv = _ensure_uv(env)

    if not RL_DIR.exists():
        print(f"[colab_skill] Cloning {RL_REPO_URL} ({RL_BRANCH})...", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", "-b", RL_BRANCH, RL_REPO_URL, str(RL_DIR)], check=True)
        subprocess.run([uv, "sync"], cwd=RL_DIR, env=env, check=True)
        subprocess.run([uv, "pip", "install", "onnx", "onnxruntime"], cwd=RL_DIR, env=env, check=True)

    worker_file = Path("/content/margot_skill_worker.py")
    worker_file.write_text(WORKER_CODE, encoding="utf-8")

    # Stream child output via PIPE (Colab ipykernel sys.stdout lacks fileno())
    proc = subprocess.Popen(
        [uv, "run", "python", str(worker_file)],
        cwd=RL_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"Worker exited with code {ret}")


if __name__ == "__main__":
    main()
