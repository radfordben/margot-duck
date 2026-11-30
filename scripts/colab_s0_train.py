#!/usr/bin/env -S colab run --gpu L4 --timeout 0
"""Google Colab GPU trainer for Margot S0 (Anas Houssaini duck-s0 architecture on MicroDuck).

Runs two GPU stages natively on MuJoCo Warp (2,048 parallel MicroDucks with BAM M6 +
±1° backlash + 16 ms delay + random pushes):
  Stage 1 — Teacher 2 (Standing Full-Body Emotions + <=0.30 s Foot Lifts PPO, 119 -> 10)
  Stage 2 — On-Policy DAgger Student Distillation (119 -> 512 -> 256 -> 128 -> 10)
            mixing Teacher 1 (velstand-colab walking) and Teacher 2 (standing emotions)
            through the 0.4 s standing/walking gate while head + beak follow the 50 Hz
            reference player directly.

Outputs written to MARGOT_OUT_DIR (default /content/out/colab-s0-v1):
  - s0_student.onnx        (119 -> 10 with baked normalizer, <1e-4 ORT parity asserted)
  - teacher2_emote.onnx    (119 -> 10 standing-emotion teacher, baked normalizer)
  - s0_student.pt / teacher2_emote.pt
  - metrics.jsonl          (compatible with `uv run margot report`)
  - run_summary.json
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

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import numpy_helper

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG
from mjlab_microduck.tasks.backlash import make_backlash_variant
from mjlab_microduck.tasks.microduck_velstand_env_cfg import make_microduck_velstand_env_cfg

S0_OBS_DIM = 119
S0_LEG_DIM = 10
NUM_EMOTIONS = 21
CTRL_DT = 0.02
LOOKAHEAD_STEPS = 10  # 0.20 s
CROSSFADE_STEPS = 25  # 0.50 s
GATE_RAMP_S = 0.40
LEG_IDX = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
HEAD_IDX = [5, 6, 7, 8]


class OnnxMLP(nn.Module):
    """Batched CUDA replica of a baked-normalizer MicroDuck ONNX policy."""

    def __init__(self, path: Path, device: torch.device) -> None:
        super().__init__()
        g = onnx.load(str(path)).graph
        init = {
            i.name: torch.as_tensor(numpy_helper.to_array(i).copy(), dtype=torch.float32, device=device)
            for i in g.initializer
        }
        self.ops: list[tuple[str, list[torch.Tensor | None], dict]] = []
        for n in g.node:
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            self.ops.append((n.op_type, [init.get(i) for i in n.input], attrs))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for op, ins, at in self.ops:
            if op == "Sub":
                x = x - ins[1]
            elif op == "Div":
                x = x / ins[1]
            elif op == "Gemm":
                w = ins[1].T if at.get("transB", 0) else ins[1]
                b = ins[2] if len(ins) > 2 and ins[2] is not None else 0.0
                x = x @ w + b
            elif op == "Elu":
                x = F.elu(x)
            else:
                raise ValueError(f"Unsupported ONNX op: {op}")
        return x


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
        std = torch.sqrt(self.var + self.eps).clamp(min=1e-3)
        return torch.clamp((x - self.mean) / std, -10.0, 10.0)


class S0ActorMLP(nn.Module):
    """Exact Anas duck-s0 119 -> 512 -> 256 -> 128 -> 10 ELU MLP with baked normalizer."""

    def __init__(self, obs_dim: int = S0_OBS_DIM, act_dim: int = S0_LEG_DIM) -> None:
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
        # Small final layer init so initial actions stay close to DEFAULT_POSE (PR #2 lesson)
        nn.init.orthogonal_(self.net[-1].weight, gain=0.05)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(obs))


class S0ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = S0_OBS_DIM, act_dim: int = S0_LEG_DIM, log_std_init: float = -0.8) -> None:
        super().__init__()
        self.actor = S0ActorMLP(obs_dim, act_dim)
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
        std = torch.exp(torch.clamp(self.log_std, -2.5, 0.2)).expand_as(mean)
        value = self.critic(self.actor.norm(obs)).squeeze(-1)
        return mean, std, value


import copy

class BakedS0ExportWrapper(nn.Module):
    """Export-only module with static Sub/Div normalizer baked directly into ONNX graph."""

    def __init__(self, actor: S0ActorMLP) -> None:
        super().__init__()
        std = torch.sqrt(actor.norm.var + actor.norm.eps).clamp(min=1e-3)
        self.register_buffer("obs_mean", actor.norm.mean.detach().clone())
        self.register_buffer("obs_std", std.detach().clone())
        self.net = copy.deepcopy(actor.net)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = torch.clamp((obs - self.obs_mean) / self.obs_std, -10.0, 10.0)
        return self.net(x)


def export_s0_onnx(actor: S0ActorMLP, out_path: Path) -> float:
    actor.eval()
    wrapper = BakedS0ExportWrapper(actor).cpu().eval()
    dummy = torch.zeros(1, S0_OBS_DIM, dtype=torch.float32)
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
    rng = np.random.default_rng(123)
    test_x = rng.standard_normal((16, S0_OBS_DIM)).astype(np.float32)
    with torch.no_grad():
        pt_y = wrapper(torch.from_numpy(test_x)).numpy()
    ort_y = np.vstack([sess.run(None, {"obs": test_x[i : i + 1]})[0] for i in range(16)])
    max_err = float(np.max(np.abs(pt_y - ort_y)))
    assert max_err < 1e-4, f"ONNX parity error too large: {max_err}"
    print(f"[s0] Exported {out_path} ({out_path.stat().st_size} B, max ORT parity err={max_err:.2e})", flush=True)
    return max_err


class GpuReferenceBank:
    """Vectorized 21 x 4 verified emotion reference bank on CUDA."""

    def __init__(self, npz_path: Path, device: torch.device) -> None:
        data = np.load(str(npz_path), allow_pickle=False)
        self.takes_per_emotion = int(data["takes_per_emotion"][0])
        self.num_emotions = NUM_EMOTIONS
        total = self.num_emotions * self.takes_per_emotion

        lens: list[int] = []
        q_list, b_list, f_list = [], [], []
        for eid in range(self.num_emotions):
            for tid in range(self.takes_per_emotion):
                p = f"e{eid:02d}_t{tid:02d}"
                q = np.asarray(data[f"{p}_q_ref_rel"], dtype=np.float32)
                b = np.asarray(data[f"{p}_body_pose"], dtype=np.float32)
                f = np.asarray(data[f"{p}_foot_lift"], dtype=np.float32)
                lens.append(q.shape[0])
                q_list.append(q)
                b_list.append(b)
                f_list.append(f)

        t_max = max(lens)
        q_pad = np.zeros((total, t_max, 14), dtype=np.float32)
        b_pad = np.zeros((total, t_max, 6), dtype=np.float32)
        f_pad = np.zeros((total, t_max, 2), dtype=np.float32)
        for i, L in enumerate(lens):
            q_pad[i, :L] = q_list[i]
            b_pad[i, :L] = b_list[i]
            f_pad[i, :L] = f_list[i]

        self.q_ref = torch.as_tensor(q_pad, device=device)  # (84, T_max, 14)
        self.b_ref = torch.as_tensor(b_pad, device=device)  # (84, T_max, 6)
        self.f_ref = torch.as_tensor(f_pad, device=device)  # (84, T_max, 2)
        self.lengths = torch.as_tensor(lens, dtype=torch.long, device=device)  # (84,)
        self.device = device

    def sample_packed(self, flat_idx: torch.Tensor, step_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        L = self.lengths[flat_idx]
        k = step_idx % L
        kf = (step_idx + LOOKAHEAD_STEPS) % L
        q_now = self.q_ref[flat_idx, k]
        b_now = self.b_ref[flat_idx, k]
        f_now = self.f_ref[flat_idx, k]
        q_fut = self.q_ref[flat_idx, kf]
        b_fut = self.b_ref[flat_idx, kf]
        f_fut = self.f_ref[flat_idx, kf]
        ref_now = torch.cat([q_now, b_now, f_now], dim=-1)  # (N, 22)
        ref_fut = torch.cat([q_fut, b_fut, f_fut], dim=-1)  # (N, 22)
        phase = k.to(torch.float32) / L.to(torch.float32)
        return ref_now, ref_fut, phase, q_now


class WarpS0Env:
    """Vectorized 2,048-duck MuJoCo Warp S0 environment with 0.5 s crossfade + 0.4 s walk gate."""

    def __init__(self, num_envs: int, bank: GpuReferenceBank, device: torch.device, seed: int = 42) -> None:
        cfg = make_microduck_velstand_env_cfg(play=False, rough=False)
        cfg = make_backlash_variant(cfg, MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG)
        cfg.scene.num_envs = num_envs
        cfg.seed = seed
        cfg.episode_length_s = 1e5
        for k in ("fallen_too_long", "time_out", "fell_over"):
            cfg.terminations.pop(k, None)
        for k in ("prone_init_prob", "fell_over_disable", "terrain_levels"):
            cfg.curriculum.pop(k, None)
        cfg.events["random_prone_init"].params.update(prone_prob=0.0, crouch_prob=0.0)
        for c in cfg.commands.values():
            c.resampling_time_range = (1e6, 1e6)

        self.env = ManagerBasedRlEnv(cfg=cfg, device=str(device))
        self.env.common_step_counter = 10**9  # full DR + pushes + backlash active
        self.N = num_envs
        self.dev = device
        self.bank = bank
        self.robot = self.env.scene["robot"]
        self.leg_idx = torch.tensor(LEG_IDX, dtype=torch.long, device=device)
        self.head_idx = torch.tensor(HEAD_IDX, dtype=torch.long, device=device)

        # Locate left_foot and right_foot sites for foot-lift tracking
        site_ids, site_names = self.robot.find_sites(["left_foot", "right_foot"])
        if len(site_ids) == 2:
            if "left" in site_names[0]:
                self.left_foot_sid, self.right_foot_sid = int(site_ids[0]), int(site_ids[1])
            else:
                self.left_foot_sid, self.right_foot_sid = int(site_ids[1]), int(site_ids[0])
        else:
            self.left_foot_sid, self.right_foot_sid = 0, 0
        print(f"[s0] Foot sites resolved: {site_names} -> L={self.left_foot_sid}, R={self.right_foot_sid}", flush=True)

        self.emo_id = torch.zeros(self.N, dtype=torch.long, device=device)
        self.take_id = torch.zeros(self.N, dtype=torch.long, device=device)
        self.step_idx = torch.zeros(self.N, dtype=torch.long, device=device)
        self.prev_flat = torch.zeros(self.N, dtype=torch.long, device=device)
        self.prev_step = torch.zeros(self.N, dtype=torch.long, device=device)
        self.fade_rem = torch.zeros(self.N, dtype=torch.long, device=device)

        self.twist = torch.zeros(self.N, 3, dtype=torch.float32, device=device)
        self.gate = torch.ones(self.N, dtype=torch.float32, device=device)
        self.prev_leg_act = torch.zeros(self.N, S0_LEG_DIM, dtype=torch.float32, device=device)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=device)
        self.switch_countdown = torch.zeros(self.N, dtype=torch.long, device=device)
        self.mode_code = torch.zeros(self.N, dtype=torch.long, device=device)  # 0=stand, 1=walk, 2=transition
        self.proprio_48 = torch.zeros(self.N, 48, dtype=torch.float32, device=device)
        self.foot_z0 = torch.tensor(0.008, device=device)
        self._one_hot_eye = torch.eye(NUM_EMOTIONS, device=device)

    def _sample_twist(self, n: int) -> torch.Tensor:
        tw = torch.zeros(n, 3, device=self.dev)
        tw[:, 0] = torch.empty(n, device=self.dev).uniform_(-0.15, 0.30)
        tw[:, 1] = torch.empty(n, device=self.dev).uniform_(-0.10, 0.10)
        tw[:, 2] = torch.empty(n, device=self.dev).uniform_(-0.80, 0.80)
        # Ensure non-trivial velocity so walking environments actually move
        small = tw.norm(dim=-1) < 0.08
        tw[small, 0] = 0.20
        return tw

    def reset_all(self, mode: str = "standing") -> torch.Tensor:
        obs_dict, _ = self.env.reset()
        self.proprio_48.copy_(obs_dict["actor"][:, :48])
        # Measure home foot site height above env origin
        origin_z = self.env.scene.env_origins[:, 2]
        fz = 0.5 * (
            self.robot.data.site_pos_w[:, self.left_foot_sid, 2]
            + self.robot.data.site_pos_w[:, self.right_foot_sid, 2]
            - 2.0 * origin_z
        )
        self.foot_z0 = fz.mean().clamp(0.0, 0.03)
        all_ids = torch.arange(self.N, device=self.dev)
        self._reset_player_state(all_ids, mode=mode)
        return self.build_obs()[0]

    def _reset_player_state(self, env_ids: torch.Tensor, mode: str) -> None:
        n = int(env_ids.numel())
        if n == 0:
            return
        self.emo_id[env_ids] = torch.randint(0, NUM_EMOTIONS, (n,), device=self.dev)
        self.take_id[env_ids] = torch.randint(0, self.bank.takes_per_emotion, (n,), device=self.dev)
        flat = self.emo_id[env_ids] * self.bank.takes_per_emotion + self.take_id[env_ids]
        max_l = self.bank.lengths[flat]
        self.step_idx[env_ids] = (torch.rand(n, device=self.dev) * max_l.float()).long()
        self.fade_rem[env_ids] = 0
        self.prev_leg_act[env_ids] = 0.0
        self.ep_step[env_ids] = 0
        self.switch_countdown[env_ids] = torch.randint(75, 175, (n,), device=self.dev)

        if mode == "standing":
            self.mode_code[env_ids] = 0
            self.twist[env_ids] = 0.0
            self.gate[env_ids] = 1.0
        else:
            # DAgger mix: 40% standing, 40% walking+emoting, 20% live transitions
            u = torch.rand(n, device=self.dev)
            mc = torch.where(u < 0.40, 0, torch.where(u < 0.80, 1, 2))
            self.mode_code[env_ids] = mc
            stand_mask = mc == 0
            walk_mask = mc == 1
            trans_mask = mc == 2
            self.twist[env_ids[stand_mask]] = 0.0
            self.gate[env_ids[stand_mask]] = 1.0
            if walk_mask.any():
                self.twist[env_ids[walk_mask]] = self._sample_twist(int(walk_mask.sum()))
                self.gate[env_ids[walk_mask]] = 0.0
            if trans_mask.any():
                t_ids = env_ids[trans_mask]
                start_walk = torch.rand(int(t_ids.numel()), device=self.dev) < 0.5
                self.twist[t_ids] = 0.0
                if start_walk.any():
                    self.twist[t_ids[start_walk]] = self._sample_twist(int(start_walk.sum()))
                self.gate[t_ids] = torch.where(start_walk, 0.0, 1.0)

    def build_obs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = self.emo_id * self.bank.takes_per_emotion + self.take_id
        ref_now, ref_fut, phase, q_now = self.bank.sample_packed(flat, self.step_idx)

        fading = self.fade_rem > 0
        if fading.any():
            f_ids = torch.nonzero(fading, as_tuple=False).squeeze(-1)
            p_now, p_fut, _, _ = self.bank.sample_packed(self.prev_flat[f_ids], self.prev_step[f_ids])
            u = 1.0 - (self.fade_rem[f_ids].float() / float(CROSSFADE_STEPS))
            alpha = (0.5 * (1.0 - torch.cos(math.pi * u))).unsqueeze(-1)
            ref_now[f_ids] = (1.0 - alpha) * p_now + alpha * ref_now[f_ids]
            ref_fut[f_ids] = (1.0 - alpha) * p_fut + alpha * ref_fut[f_ids]
            q_now = ref_now[:, :14]

        angle = 2.0 * math.pi * phase
        phase_sc = torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1)
        one_hot = self._one_hot_eye[self.emo_id]
        obs119 = torch.cat(
            [
                self.proprio_48,
                self.twist,
                ref_now,
                ref_fut,
                phase_sc,
                one_hot,
                self.gate.unsqueeze(-1),
            ],
            dim=-1,
        )
        return obs119, ref_now, q_now

    def build_teacher1_obs61(self, ref_now: torch.Tensor) -> torch.Tensor:
        """Build exact 61D obs for Teacher 1 (velstand-colab) with active emotional head/body."""
        head_cmd = ref_now[:, 5:9]
        body_cmd = ref_now[:, 14:20] * self.gate.unsqueeze(-1)
        return torch.cat([self.proprio_48, self.twist, head_cmd, body_cmd], dim=-1)

    def step(self, leg_action_10: torch.Tensor, *, mode: str = "standing") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        _, ref_now, _ = self.build_obs()
        head_ref = ref_now[:, 5:9]
        full_act = torch.zeros(self.N, 14, dtype=torch.float32, device=self.dev)
        full_act[:, 0:5] = leg_action_10[:, 0:5]
        full_act[:, 5:9] = head_ref
        full_act[:, 9:14] = leg_action_10[:, 5:10]

        obs_dict, _, _term, trunc, _ = self.env.step(full_act)
        self.proprio_48.copy_(obs_dict["actor"][:, :48])

        # Compute physical state for standing-emotion Teacher 2 reward & fall check
        r = self.robot.data
        origin_z = self.env.scene.env_origins[:, 2]
        trunk_z = r.root_link_pos_w[:, 2] - origin_z
        grav = r.projected_gravity_b
        tilt_rad = torch.acos((-grav[:, 2]).clamp(-1.0, 1.0))
        q_rel = self.proprio_48[:, 6:20]
        dq = self.proprio_48[:, 20:34]
        v_xy = r.root_link_lin_vel_b[:, :2]
        fz_l = (r.site_pos_w[:, self.left_foot_sid, 2] - origin_z - self.foot_z0).clamp(min=0.0)
        fz_r = (r.site_pos_w[:, self.right_foot_sid, 2] - origin_z - self.foot_z0).clamp(min=0.0)

        # Reference targets (body_pose: x,y,z,roll,pitch,yaw; foot_lift: L,R)
        q_leg_ref = ref_now[:, self.leg_idx]
        q_leg_cur = q_rel[:, self.leg_idx]
        leg_err_sq = ((q_leg_cur - q_leg_ref) ** 2).mean(dim=-1)
        z_ref = 0.118 + ref_now[:, 16]
        z_err_sq = (trunk_z - z_ref) ** 2
        # Desired projected gravity xy from emotional roll/pitch (small-angle exact: gx ≈ -sin(pitch), gy ≈ sin(roll))
        roll_ref = ref_now[:, 17]
        pitch_ref = ref_now[:, 18]
        gx_ref = -torch.sin(pitch_ref)
        gy_ref = torch.sin(roll_ref)
        ori_err_sq = (grav[:, 0] - gx_ref) ** 2 + (grav[:, 1] - gy_ref) ** 2
        lift_err_sq = (fz_l - ref_now[:, 20]) ** 2 + (fz_r - ref_now[:, 21]) ** 2

        rew_leg = 3.5 * torch.exp(-leg_err_sq / 0.12)
        rew_z = 1.8 * torch.exp(-z_err_sq / 0.0005)
        rew_ori = 1.5 * torch.exp(-ori_err_sq / 0.04)
        rew_lift = 1.2 * torch.exp(-lift_err_sq / 0.00018)
        rew_still = 0.8 * torch.exp(-(v_xy ** 2).sum(dim=-1) / 0.025)
        pen_rate = -0.04 * ((leg_action_10 - self.prev_leg_act) ** 2).sum(dim=-1)
        pen_vel = -0.002 * (dq[:, self.leg_idx] ** 2).sum(dim=-1)

        fell = (tilt_rad > math.radians(55.0)) | (trunk_z < 0.065)
        rew = (rew_leg + rew_z + rew_ori + rew_lift + rew_still + pen_rate + pen_vel - 3.0 * fell.float()) * CTRL_DT

        self.prev_leg_act.copy_(leg_action_10)
        self.ep_step += 1
        dones = fell | trunc | (self.ep_step >= 500)

        # Advance player state (take loop, 0.5 s crossfade, 0.4 s standing/walking gate)
        flat = self.emo_id * self.bank.takes_per_emotion + self.take_id
        self.step_idx += 1
        wrapped = self.step_idx >= self.bank.lengths[flat]
        self.step_idx[wrapped] = 0
        self.take_id[wrapped] = (self.take_id[wrapped] + 1) % self.bank.takes_per_emotion

        fading = self.fade_rem > 0
        self.prev_step[fading] += 1
        self.fade_rem[fading] -= 1

        # Mid-episode emotion switches (and walk/stand switches in transition envs)
        self.switch_countdown -= 1
        do_switch = (self.switch_countdown <= 0) & (~dones)
        if do_switch.any():
            s_ids = torch.nonzero(do_switch, as_tuple=False).squeeze(-1)
            self.prev_flat[s_ids] = self.emo_id[s_ids] * self.bank.takes_per_emotion + self.take_id[s_ids]
            self.prev_step[s_ids] = self.step_idx[s_ids]
            self.fade_rem[s_ids] = CROSSFADE_STEPS
            self.emo_id[s_ids] = torch.randint(0, NUM_EMOTIONS, (int(s_ids.numel()),), device=self.dev)
            self.take_id[s_ids] = torch.randint(0, self.bank.takes_per_emotion, (int(s_ids.numel()),), device=self.dev)
            self.step_idx[s_ids] = 0
            self.switch_countdown[s_ids] = torch.randint(80, 180, (int(s_ids.numel()),), device=self.dev)

            if mode == "dagger":
                trans_s = s_ids[self.mode_code[s_ids] == 2]
                if trans_s.numel() > 0:
                    currently_moving = self.twist[trans_s].norm(dim=-1) > 0.03
                    self.twist[trans_s[currently_moving]] = 0.0
                    still_ids = trans_s[~currently_moving]
                    if still_ids.numel() > 0:
                        self.twist[still_ids] = self._sample_twist(int(still_ids.numel()))

        # Update 0.4 s standing/walking gate
        moving = self.twist.norm(dim=-1) > 0.03
        target_gate = torch.where(moving, 0.0, 1.0)
        delta = CTRL_DT / GATE_RAMP_S
        self.gate = torch.clamp(target_gate - self.gate, -delta, delta) + self.gate

        if dones.any():
            done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            self.env._reset_idx(done_ids)
            self.env.scene.write_data_to_sim()
            self.env.sim.forward()
            self.env.sim.sense()
            fresh_obs = self.env.observation_manager.compute(update_history=False)
            self.proprio_48[done_ids] = fresh_obs["actor"][done_ids, :48]
            self._reset_player_state(done_ids, mode=mode)

        next_obs, _, _ = self.build_obs()
        stats = {
            "leg_rmse": float(torch.sqrt(leg_err_sq.mean()).item()),
            "z_err_mm": float(torch.sqrt(z_err_sq.mean()).item() * 1000.0),
            "fall_rate": float(fell.float().mean().item()),
            "rew_leg": float(rew_leg.mean().item()),
            "rew_lift": float(rew_lift.mean().item()),
            "rew_ori": float(rew_ori.mean().item()),
        }
        return next_obs, rew, dones, stats


def train_teacher2_ppo(
    env: WarpS0Env,
    ac: S0ActorCritic,
    *,
    num_iters: int,
    horizon: int,
    out_dir: Path,
    metrics_path: Path,
) -> dict[str, float]:
    opt = torch.optim.AdamW(ac.parameters(), lr=3e-4, eps=1e-5)
    obs = env.reset_all(mode="standing")
    dev = env.dev
    N = env.N
    t_start = time.perf_counter()
    total_steps = 0
    last_stats: dict[str, float] = {}

    for it in range(num_iters):
        obs_buf = torch.zeros(horizon, N, S0_OBS_DIM, device=dev)
        act_buf = torch.zeros(horizon, N, S0_LEG_DIM, device=dev)
        logp_buf = torch.zeros(horizon, N, device=dev)
        rew_buf = torch.zeros(horizon, N, device=dev)
        done_buf = torch.zeros(horizon, N, device=dev)
        val_buf = torch.zeros(horizon, N, device=dev)

        leg_rmses, fall_rates, rew_legs, rew_lifts = [], [], [], []

        with torch.no_grad():
            for t in range(horizon):
                ac.actor.norm.update(obs)
                mean, std, val = ac.act_dist(obs)
                dist = torch.distributions.Normal(mean, std)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)

                obs_buf[t] = obs
                act_buf[t] = act
                logp_buf[t] = logp
                val_buf[t] = val

                obs, rew, dones, st = env.step(act, mode="standing")
                rew_buf[t] = rew
                done_buf[t] = dones.float()
                leg_rmses.append(st["leg_rmse"])
                fall_rates.append(st["fall_rate"])
                rew_legs.append(st["rew_leg"])
                rew_lifts.append(st["rew_lift"])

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

        b_obs = obs_buf.reshape(-1, S0_OBS_DIM)
        b_act = act_buf.reshape(-1, S0_LEG_DIM)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = ret.reshape(-1)

        batch_size = b_obs.shape[0]
        mb_size = batch_size // 4
        v_loss_val, p_loss_val = 0.0, 0.0

        # Cosine LR decay
        lr_now = 3e-4 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * it / max(1, num_iters))))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        for _ in range(4):
            perm = torch.randperm(batch_size, device=dev)
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                mean, std, val = ac.act_dist(b_obs[idx])
                dist = torch.distributions.Normal(mean, std)
                new_logp = dist.log_prob(b_act[idx]).sum(dim=-1)
                ratio = torch.exp(new_logp - b_logp[idx])
                surr1 = ratio * b_adv[idx]
                surr2 = torch.clamp(ratio, 0.8, 1.2) * b_adv[idx]
                p_loss = -torch.min(surr1, surr2).mean()
                v_loss = 0.5 * ((val - b_ret[idx]) ** 2).mean()
                ent = dist.entropy().sum(dim=-1).mean()
                loss = p_loss + 0.5 * v_loss - 0.002 * ent

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()
                v_loss_val = float(v_loss.item())
                p_loss_val = float(p_loss.item())

        total_steps += horizon * N
        ep_rew_equiv = float(rew_buf.mean().item() * 500.0)
        std_deg = float(math.degrees(torch.exp(ac.log_std).mean().item()))
        sps = total_steps / max(1e-3, time.perf_counter() - t_start)
        last_stats = {
            "stage": "teacher2_ppo",
            "iteration": it,
            "step": total_steps,
            "timesteps": total_steps,
            "ep_rew_mean": round(ep_rew_equiv, 3),
            "ep_len_mean": round(500.0 * (1.0 - min(0.95, float(np.mean(fall_rates)) * 50.0)), 1),
            "policy_std_deg": round(std_deg, 2),
            "value_loss": round(v_loss_val, 4),
            "surrogate_loss": round(p_loss_val, 4),
            "steps_per_sec": round(sps, 1),
            "terms": {
                "leg_rmse_rad": round(float(np.mean(leg_rmses)), 4),
                "fall_rate": round(float(np.mean(fall_rates)), 5),
                "rew_leg": round(float(np.mean(rew_legs)), 3),
                "rew_lift": round(float(np.mean(rew_lifts)), 3),
            },
        }
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(last_stats) + "\n")

        if (it + 1) % 25 == 0 or it == 0 or it == num_iters - 1:
            print(
                f"[T2 PPO] iter {it+1:4d}/{num_iters} | steps={total_steps:,} ({sps:,.0f}/s) | "
                f"rew={ep_rew_equiv:.2f} | leg_rmse={np.mean(leg_rmses):.4f}rad | "
                f"fall={np.mean(fall_rates)*100:.2f}% | std={std_deg:.1f}deg",
                flush=True,
            )

    torch.save(ac.state_dict(), out_dir / "teacher2_emote.pt")
    export_s0_onnx(ac.actor, out_dir / "teacher2_emote.onnx")
    return last_stats


def distill_dagger_student(
    env: WarpS0Env,
    teacher1_walk: OnnxMLP,
    teacher2_emote: S0ActorMLP,
    student: S0ActorMLP,
    *,
    num_rounds: int,
    horizon: int,
    step_offset: int,
    out_dir: Path,
    metrics_path: Path,
) -> dict[str, float]:
    # Initialize student from Teacher 2 (warm start on 119D normalized inputs & standing emotions)
    student.load_state_dict(teacher2_emote.state_dict())
    teacher1_walk.eval()
    teacher2_emote.eval()
    for p in teacher2_emote.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=1e-5)
    obs = env.reset_all(mode="dagger")
    dev = env.dev
    N = env.N
    t_start = time.perf_counter()
    total_steps = step_offset
    last_stats: dict[str, float] = {}

    for rd in range(num_rounds):
        obs_buf = torch.zeros(horizon, N, S0_OBS_DIM, device=dev)
        tgt_buf = torch.zeros(horizon, N, S0_LEG_DIM, device=dev)
        fall_rates, leg_rmses = [], []

        student.eval()
        with torch.no_grad():
            for t in range(horizon):
                student.norm.update(obs)
                _, ref_now, _ = env.build_obs()
                obs61 = env.build_teacher1_obs61(ref_now)
                t1_full14 = teacher1_walk(obs61)
                t1_leg10 = t1_full14[:, env.leg_idx]
                t2_leg10 = teacher2_emote(obs)
                g = env.gate.unsqueeze(-1)
                target_leg = g * t2_leg10 + (1.0 - g) * t1_leg10

                obs_buf[t] = obs
                tgt_buf[t] = target_leg

                # Pure on-policy DAgger: student drives! (tiny beta=0.15 teacher assist only in first 15 rounds)
                beta = max(0.0, 0.15 * (1.0 - rd / 15.0))
                s_act = student(obs)
                exec_act = target_leg if (beta > 0.0 and torch.rand(1).item() < beta) else s_act
                obs, _rew, _dones, st = env.step(exec_act, mode="dagger")
                fall_rates.append(st["fall_rate"])
                leg_rmses.append(st["leg_rmse"])

        student.train()
        b_obs = obs_buf.reshape(-1, S0_OBS_DIM)
        b_tgt = tgt_buf.reshape(-1, S0_LEG_DIM)
        batch_size = b_obs.shape[0]
        mb_size = batch_size // 8

        lr_now = 3e-4 * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * rd / max(1, num_rounds))))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        bc_loss_val = 0.0
        for _ in range(4):
            perm = torch.randperm(batch_size, device=dev)
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                pred = student(b_obs[idx])
                loss = F.smooth_l1_loss(pred, b_tgt[idx], beta=0.2) + 0.5 * F.mse_loss(pred, b_tgt[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
                bc_loss_val = float(loss.item())

        total_steps += horizon * N
        sps = (total_steps - step_offset) / max(1e-3, time.perf_counter() - t_start)
        last_stats = {
            "stage": "dagger_student",
            "iteration": rd,
            "step": total_steps,
            "timesteps": total_steps,
            "ep_rew_mean": round(-bc_loss_val * 100.0, 3),
            "ep_len_mean": round(500.0 * (1.0 - min(0.95, float(np.mean(fall_rates)) * 50.0)), 1),
            "bc_loss": round(bc_loss_val, 5),
            "steps_per_sec": round(sps, 1),
            "terms": {
                "bc_loss": round(bc_loss_val, 5),
                "fall_rate": round(float(np.mean(fall_rates)), 5),
                "leg_rmse_rad": round(float(np.mean(leg_rmses)), 4),
            },
        }
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(last_stats) + "\n")

        if (rd + 1) % 20 == 0 or rd == 0 or rd == num_rounds - 1:
            print(
                f"[DAgger] round {rd+1:3d}/{num_rounds} | steps={total_steps:,} ({sps:,.0f}/s) | "
                f"bc_loss={bc_loss_val:.5f} | fall={np.mean(fall_rates)*100:.2f}% | "
                f"leg_rmse={np.mean(leg_rmses):.4f}rad",
                flush=True,
            )

    torch.save(student.state_dict(), out_dir / "s0_student.pt")
    export_s0_onnx(student, out_dir / "s0_student.onnx")
    return last_stats


def main() -> None:
    device = torch.device("cuda:0")
    num_envs = int(os.environ.get("MARGOT_NUM_ENVS", "2048"))
    t2_iters = int(os.environ.get("MARGOT_S0_TEACHER2_ITERS", "600"))
    dagger_rounds = int(os.environ.get("MARGOT_S0_DAGGER_ROUNDS", "250"))
    horizon = 24

    refs_path = Path(os.environ.get("MARGOT_S0_REFS", "/content/s0_inputs/s0_references.npz"))
    t1_onnx = Path(os.environ.get("MARGOT_S0_TEACHER1", "/content/s0_inputs/teacher1_velstand.onnx"))
    out_dir = Path(os.environ.get("MARGOT_OUT_DIR", "/content/out/colab-s0-v1"))
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    resume_t2 = os.environ.get("MARGOT_S0_RESUME_T2", "").strip()
    if metrics_path.exists() and not resume_t2:
        metrics_path.unlink()

    t0 = time.perf_counter()
    print(f"[s0] Loading references {refs_path} and Teacher 1 {t1_onnx} on {device}...", flush=True)
    bank = GpuReferenceBank(refs_path, device)
    teacher1 = OnnxMLP(t1_onnx, device)
    # Verify Teacher 1 PyTorch replica parity against ORT
    sess = ort.InferenceSession(str(t1_onnx), providers=["CPUExecutionProvider"])
    probe = np.random.default_rng(7).standard_normal((8, 61)).astype(np.float32)
    pt_out = teacher1(torch.from_numpy(probe).to(device)).cpu().numpy()
    ort_out = np.vstack([sess.run(None, {"obs": probe[i : i + 1]})[0] for i in range(8)])
    t1_err = float(np.max(np.abs(pt_out - ort_out)))
    assert t1_err < 1e-4, f"Teacher 1 parity error: {t1_err}"
    print(f"[s0] Teacher 1 GPU replica verified (max parity err={t1_err:.2e})", flush=True)

    env = WarpS0Env(num_envs=num_envs, bank=bank, device=device, seed=42)
    ac = S0ActorCritic(S0_OBS_DIM, S0_LEG_DIM, log_std_init=-0.8).to(device)

    if resume_t2 and Path(resume_t2).exists():
        print(f"[s0] Resuming Teacher 2 from {resume_t2} (skipping Stage 1 PPO)", flush=True)
        ac.load_state_dict(torch.load(resume_t2, map_location=device))
        ac.to(device)
        t2_stats = {"stage": "teacher2_ppo", "step": t2_iters * horizon * num_envs, "resumed_from": resume_t2}
    else:
        print(f"[s0] === Stage 1: Teacher 2 Standing Emotions PPO ({t2_iters} iters x {num_envs} envs) ===", flush=True)
        t2_stats = train_teacher2_ppo(
            env,
            ac,
            num_iters=t2_iters,
            horizon=horizon,
            out_dir=out_dir,
            metrics_path=metrics_path,
        )

    student = S0ActorMLP(S0_OBS_DIM, S0_LEG_DIM).to(device)
    print(f"[s0] === Stage 2: On-Policy DAgger Student Distillation ({dagger_rounds} rounds x {num_envs} envs) ===", flush=True)
    dag_stats = distill_dagger_student(
        env,
        teacher1,
        ac.actor,
        student,
        num_rounds=dagger_rounds,
        horizon=horizon,
        step_offset=int(t2_stats["step"]),
        out_dir=out_dir,
        metrics_path=metrics_path,
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "task": "Margot-S0-WalkAnd21Emotions-Backlash-MicroDuck",
        "run_name": os.environ.get("MARGOT_RUN_NAME", "colab-s0-v1"),
        "num_envs": num_envs,
        "teacher2_iters": t2_iters,
        "dagger_rounds": dagger_rounds,
        "total_elapsed_s": round(elapsed, 1),
        "teacher2_final": t2_stats,
        "dagger_final": dag_stats,
        "student_onnx_bytes": (out_dir / "s0_student.onnx").stat().st_size,
        "teacher2_onnx_bytes": (out_dir / "teacher2_emote.onnx").stat().st_size,
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[s0] DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
'''
)


def _ensure_uv(env: dict[str, str]) -> str:
    local_bin = str(Path.home() / ".local" / "bin")
    env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
    uv_path = shutil.which("uv", path=env["PATH"])
    if uv_path is None:
        print("[colab_s0] Installing uv...", flush=True)
        subprocess.run("curl -LsSf https://astral.sh/uv/install.sh | sh", shell=True, env=env, check=True)
        uv_path = shutil.which("uv", path=env["PATH"])
    if uv_path is None:
        raise RuntimeError("Failed to install uv.")
    return uv_path


def main() -> None:
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError("No NVIDIA GPU detected on Colab runtime.")
    print(f"[colab_s0] GPU: {res.stdout.strip()}", flush=True)

    env = os.environ.copy()
    uv_bin = _ensure_uv(env)
    if not (RL_DIR / "pyproject.toml").exists():
        subprocess.run(
            ["git", "clone", "--depth=1", "--branch", RL_BRANCH, RL_REPO_URL, str(RL_DIR)],
            check=True,
            env=env,
        )
    else:
        print(f"[colab_s0] Reusing {RL_DIR}", flush=True)

    subprocess.run([uv_bin, "sync"], cwd=RL_DIR, check=True, env=env)
    worker_path = Path("/content/s0_train_worker.py")
    worker_path.write_text(WORKER_CODE, encoding="utf-8")

    # Ensure onnxruntime is available inside the uv env for strict <1e-4 export parity verification
    cmd = [uv_bin, "run", "--with", "onnxruntime", "python", str(worker_path)]
    print(f"[colab_s0] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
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
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"S0 worker exited with status {rc}")


if __name__ == "__main__":
    main()
