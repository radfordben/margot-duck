#!/usr/bin/env -S colab run --gpu T4 --timeout 0
"""Google Colab GPU trainer for MargotDuck's Learned 73D -> 3D VL53L5CX ToF Obstacle Navigator.

Trains a high-level 10 Hz navigation policy directly on 2,048 parallel GPU arenas with
exact VL53L5CX 8x8 ray-box intersections matching `MicroDuckObstacleNavEnv`:
  - Observation (73D):
      [tof_norm(64), goal_rel_body_xy(2) / 3.0, heading_err(1) / pi, cur_twist(3), prev_cmd(3)]
  - Action (3D in [-1, 1]):
      scaled to safe locomotion twist [vx * 0.35, vy * 0.20, vyaw * 0.90]
  - Exports baked-normalizer ONNX (`tof_nav.onnx`) with < 1e-4 ORT parity.

Usage (inside a Colab session):
    colab exec -s microduck-skills --timeout 0 \
      --env MARGOT_NAV_ITERS=320 \
      --env MARGOT_NAV_OUT_DIR=/content/out/colab-tof-nav-v1 \
      -f scripts/colab_tof_nav_train.py
"""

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

OBS_DIM = 73
ACT_DIM = 3
NAV_DT = 0.10  # 10 Hz (5 ticks of 50 Hz low-level walker)
MAX_VX = 0.35
MAX_VY = 0.20
MAX_VYAW = 0.90
MAX_RANGE_M = 4.0
MIN_RANGE_M = 0.12
FOV_DEG = 45.0
SENSOR_Z = 0.246  # Exact measured VL53L5CX site height on standing MicroDuck
ROBOT_RADIUS = 0.095  # Conservative collision radius including feet + duck body


class RunningNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, dim))
        self.register_buffer("var", torch.ones(1, dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.eps = eps

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        b_mean = x.mean(dim=0, keepdim=True)
        b_var = x.var(dim=0, unbiased=False, keepdim=True)
        b_cnt = float(x.shape[0])
        delta = b_mean - self.mean
        tot = self.count + b_cnt
        new_mean = self.mean + delta * (b_cnt / tot)
        m2 = self.var * self.count + b_var * b_cnt + (delta**2) * self.count * b_cnt / tot
        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(m2 / tot, min=1e-6))
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(self.var + self.eps).clamp(min=1e-4)
        return (x - self.mean) / std


class NavActorMLP(nn.Module):
    """Compact 73 -> 256 -> 128 -> 3 ELU+Tanh navigator (< 0.08 ms CPU ONNX latency)."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = RunningNorm(OBS_DIM)
        self.net = nn.Sequential(
            nn.Linear(OBS_DIM, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, ACT_DIM),
            nn.Tanh(),
        )
        nn.init.orthogonal_(self.net[-2].weight, gain=0.1)
        nn.init.zeros_(self.net[-2].bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(obs))


class NavActorCritic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.actor = NavActorMLP()
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), -0.6))
        self.critic = nn.Sequential(
            nn.Linear(OBS_DIM, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

    def act_dist(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor(obs)
        std = torch.exp(torch.clamp(self.log_std, -2.4, 0.1)).expand_as(mean)
        val = self.critic(self.actor.norm(obs)).squeeze(-1)
        return mean, std, val


class BakedNavExport(nn.Module):
    def __init__(self, actor: NavActorMLP) -> None:
        super().__init__()
        std = torch.sqrt(actor.norm.var + actor.norm.eps).clamp(min=1e-4)
        self.register_buffer("obs_mean", actor.norm.mean.detach().clone())
        self.register_buffer("obs_std", std.detach().clone())
        self.net = copy.deepcopy(actor.net)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net((obs - self.obs_mean) / self.obs_std)


def export_nav_onnx(actor: NavActorMLP, out_path: Path) -> float:
    actor.eval()
    wrapper = BakedNavExport(actor).cpu().eval()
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
    tx = rng.standard_normal((32, OBS_DIM)).astype(np.float32) * 0.5
    with torch.no_grad():
        py = wrapper(torch.from_numpy(tx)).numpy()
    oy = np.vstack([sess.run(None, {"obs": tx[i : i + 1]})[0] for i in range(32)])
    err = float(np.max(np.abs(py - oy)))
    assert err < 1e-4, f"ToF nav ONNX parity failed: {err}"
    print(f"[tof_nav] Exported {out_path} ({out_path.stat().st_size} B, ORT err={err:.2e})", flush=True)
    return err


class BatchedToFNavEnv:
    """2,048-env GPU VL53L5CX ray-box obstacle avoidance arena matched to MicroDuckObstacleNavEnv."""

    def __init__(self, num_envs: int = 2048, num_obstacles: int = 6, device: str = "cuda:0") -> None:
        self.N = num_envs
        self.K = num_obstacles
        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        self.max_steps = 200  # 20.0 s at 10 Hz

        # Exact 8x8 VL53L5CX ray directions in head/body frame (+X forward, +Y left, +Z up)
        half = math.tan(math.radians(FOV_DEG * 0.5))
        ys = np.linspace(half, -half, 8)
        zs = np.linspace(half, -half, 8)
        dirs = np.zeros((8, 8, 3), dtype=np.float32)
        for r, z in enumerate(zs):
            for c, y in enumerate(ys):
                v = np.array([1.0, y, z], dtype=np.float32)
                v /= np.linalg.norm(v)
                dirs[r, c] = v
        self.local_dirs = torch.tensor(dirs.reshape(64, 3), device=self.dev)  # (64, 3)

        edge_mask = np.zeros((8, 8), dtype=bool)
        edge_mask[0, :] = True
        edge_mask[-1, :] = True
        edge_mask[:, 0] = True
        edge_mask[:, -1] = True
        self.edge_mask = torch.tensor(edge_mask.reshape(64), device=self.dev)

        # Robot state: pos (N, 2), yaw (N,), vel_b (N, 3) [vx, vy, vyaw]
        self.pos = torch.zeros(self.N, 2, device=self.dev)
        self.yaw = torch.zeros(self.N, device=self.dev)
        self.vel_b = torch.zeros(self.N, 3, device=self.dev)
        self.cur_twist = torch.zeros(self.N, 3, device=self.dev)
        self.prev_act = torch.zeros(self.N, 3, device=self.dev)
        self.goal = torch.zeros(self.N, 2, device=self.dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=self.dev)

        # Obstacles: centers (N, K, 3), half-extents (N, K, 3)
        self.obs_pos = torch.zeros(self.N, self.K, 3, device=self.dev)
        self.obs_half = torch.zeros(self.N, self.K, 3, device=self.dev)
        # Per-env dynamics randomization (walker tracking lag & slight drift)
        self.vel_alpha = torch.full((self.N, 1), 0.55, device=self.dev)
        self.vel_gain = torch.tensor([[0.52, 0.55, 1.28]], device=self.dev).expand(self.N, 3).clone()
        self.yaw_bias = torch.zeros(self.N, device=self.dev)

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        m = int(env_ids.numel())
        if m == 0:
            return
        self.pos[env_ids] = 0.0
        self.yaw[env_ids] = torch.empty(m, device=self.dev).uniform_(-0.25, 0.25)
        self.vel_b[env_ids] = 0.0
        self.cur_twist[env_ids] = 0.0
        self.prev_act[env_ids] = 0.0
        self.ep_step[env_ids] = 0

        # Randomized goal ahead (plus some angled goals so turning around obstacles generalizes)
        gx = torch.empty(m, device=self.dev).uniform_(1.6, 3.2)
        gy = torch.empty(m, device=self.dev).uniform_(-0.85, 0.85)
        self.goal[env_ids, 0] = gx
        self.goal[env_ids, 1] = gy

        # Place obstacles between robot and goal, with obstacle 0 intentionally blocking the direct line
        # in 70% of episodes so the policy MUST learn genuine ToF detours rather than straight-line driving!
        ox = torch.empty(m, self.K, device=self.dev).uniform_(0.50, 2.65)
        oy = torch.empty(m, self.K, device=self.dev).uniform_(-1.15, 1.15)

        blocker = torch.rand(m, device=self.dev) < 0.70
        frac = torch.empty(m, device=self.dev).uniform_(0.30, 0.65)
        ox[:, 0] = torch.where(blocker, gx * frac, ox[:, 0])
        oy[:, 0] = torch.where(
            blocker,
            gy * frac + torch.empty(m, device=self.dev).uniform_(-0.14, 0.14),
            oy[:, 0],
        )

        # Keep obstacles clear of spawn (0,0) and goal
        d_spawn = torch.sqrt(ox**2 + oy**2)
        too_close_spawn = d_spawn < 0.42
        ox = torch.where(too_close_spawn, ox + 0.55, ox)
        d_goal = torch.sqrt((ox - gx[:, None]) ** 2 + (oy - gy[:, None]) ** 2)
        too_close_goal = d_goal < 0.36
        oy = torch.where(too_close_goal, oy + torch.where(oy >= 0, 0.45, -0.45), oy)

        hx = torch.empty(m, self.K, device=self.dev).uniform_(0.08, 0.15)
        hy = torch.empty(m, self.K, device=self.dev).uniform_(0.08, 0.15)
        hz = torch.empty(m, self.K, device=self.dev).uniform_(0.12, 0.22)
        self.obs_pos[env_ids, :, 0] = ox
        self.obs_pos[env_ids, :, 1] = oy
        self.obs_pos[env_ids, :, 2] = hz
        self.obs_half[env_ids, :, 0] = hx
        self.obs_half[env_ids, :, 1] = hy
        self.obs_half[env_ids, :, 2] = hz

        self.vel_alpha[env_ids, 0] = torch.empty(m, device=self.dev).uniform_(0.40, 0.70)
        self.vel_gain[env_ids, 0] = torch.empty(m, device=self.dev).uniform_(0.42, 0.65)
        self.vel_gain[env_ids, 1] = torch.empty(m, device=self.dev).uniform_(0.45, 0.70)
        self.vel_gain[env_ids, 2] = torch.empty(m, device=self.dev).uniform_(1.10, 1.45)
        self.yaw_bias[env_ids] = torch.empty(m, device=self.dev).uniform_(-0.04, 0.04)

    def _raycast_tof(self) -> torch.Tensor:
        """Exact vectorized 8x8 ray-AABB intersection + floor plane intersection."""
        # Rotate local ray directions by robot yaw + small head pitch jitter (+/- 3 deg from gait bob)
        c = torch.cos(self.yaw)
        s = torch.sin(self.yaw)
        lx = self.local_dirs[:, 0][None, :]  # (1, 64)
        ly = self.local_dirs[:, 1][None, :]
        lz = self.local_dirs[:, 2][None, :] + torch.empty(self.N, 1, device=self.dev).uniform_(-0.04, 0.04)

        dx = c[:, None] * lx - s[:, None] * ly  # (N, 64)
        dy = s[:, None] * lx + c[:, None] * ly
        dz = lz.expand(self.N, 64)
        inv_n = torch.rsqrt(dx * dx + dy * dy + dz * dz + 1e-12)
        dx = dx * inv_n
        dy = dy * inv_n
        dz = dz * inv_n

        # Origin: exact measured VL53L5CX head offset forward of trunk center
        ox = self.pos[:, 0] + 0.064 * c
        oy = self.pos[:, 1] + 0.064 * s
        oz = torch.full((self.N,), SENSOR_Z, device=self.dev)

        # Floor hit (z = 0) when dz < -1e-4
        t_floor = torch.where(dz < -1e-4, -oz[:, None] / torch.clamp(dz, max=-1e-4), torch.full_like(dz, MAX_RANGE_M))
        min_t = torch.clamp(t_floor, min=MIN_RANGE_M, max=MAX_RANGE_M)

        # Ray-AABB slab intersection against all K obstacle boxes: shape (N, 64, K)
        bmin_x = (self.obs_pos[:, :, 0] - self.obs_half[:, :, 0])[:, None, :]
        bmax_x = (self.obs_pos[:, :, 0] + self.obs_half[:, :, 0])[:, None, :]
        bmin_y = (self.obs_pos[:, :, 1] - self.obs_half[:, :, 1])[:, None, :]
        bmax_y = (self.obs_pos[:, :, 1] + self.obs_half[:, :, 1])[:, None, :]
        bmin_z = (self.obs_pos[:, :, 2] - self.obs_half[:, :, 2])[:, None, :]
        bmax_z = (self.obs_pos[:, :, 2] + self.obs_half[:, :, 2])[:, None, :]

        inv_dx = 1.0 / torch.where(torch.abs(dx) < 1e-6, torch.full_like(dx, 1e-6), dx)[:, :, None]
        inv_dy = 1.0 / torch.where(torch.abs(dy) < 1e-6, torch.full_like(dy, 1e-6), dy)[:, :, None]
        inv_dz = 1.0 / torch.where(torch.abs(dz) < 1e-6, torch.full_like(dz, 1e-6), dz)[:, :, None]

        tx1 = (bmin_x - ox[:, None, None]) * inv_dx
        tx2 = (bmax_x - ox[:, None, None]) * inv_dx
        ty1 = (bmin_y - oy[:, None, None]) * inv_dy
        ty2 = (bmax_y - oy[:, None, None]) * inv_dy
        tz1 = (bmin_z - oz[:, None, None]) * inv_dz
        tz2 = (bmax_z - oz[:, None, None]) * inv_dz

        tmin = torch.maximum(torch.maximum(torch.minimum(tx1, tx2), torch.minimum(ty1, ty2)), torch.minimum(tz1, tz2))
        tmax = torch.minimum(torch.minimum(torch.maximum(tx1, tx2), torch.maximum(ty1, ty2)), torch.maximum(tz1, tz2))
        hit = (tmax >= torch.maximum(tmin, torch.zeros_like(tmin))) & (tmin > 0.0)
        t_box = torch.where(hit, tmin, torch.full_like(tmin, MAX_RANGE_M)).amin(dim=-1)
        dists = torch.minimum(min_t, t_box)

        # VL53L5CX noise + 5% edge dropout (matches ToFConfig in physics/tof.py)
        valid = dists < MAX_RANGE_M
        dists = torch.where(valid, dists + torch.randn_like(dists) * 0.012, dists)
        drop = self.edge_mask[None, :] & (torch.rand_like(dists) < 0.05)
        dists = torch.where(drop, torch.zeros_like(dists), torch.clamp(dists, MIN_RANGE_M, MAX_RANGE_M))
        return dists

    def build_obs(self) -> tuple[torch.Tensor, torch.Tensor]:
        tof = self._raycast_tof()  # (N, 64)
        tof_norm = tof / MAX_RANGE_M

        delta = self.goal - self.pos
        c = torch.cos(self.yaw)
        s = torch.sin(self.yaw)
        rel_x = c * delta[:, 0] + s * delta[:, 1]
        rel_y = -s * delta[:, 0] + c * delta[:, 1]
        goal_rel_body = torch.stack([rel_x, rel_y], dim=-1)
        heading_err = torch.atan2(rel_y, rel_x)

        obs = torch.cat(
            [
                tof_norm,
                torch.clamp(goal_rel_body / 3.0, -2.0, 2.0),
                (heading_err / math.pi).unsqueeze(-1),
                self.cur_twist,
                self.prev_act,
            ],
            dim=-1,
        )
        return obs, tof

    def step(self, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        act = torch.clamp(act, -1.0, 1.0)
        cmd_twist = torch.stack(
            [act[:, 0] * MAX_VX, act[:, 1] * MAX_VY, act[:, 2] * MAX_VYAW],
            dim=-1,
        )
        self.cur_twist.copy_(cmd_twist)

        prev_dist = torch.norm(self.goal - self.pos, dim=-1)

        # Calibrated low-level walker response (matches measured velstand-colab BAM M6 gains + noise)
        target_vel = cmd_twist * self.vel_gain
        self.vel_b = (1.0 - self.vel_alpha) * self.vel_b + self.vel_alpha * target_vel
        self.vel_b[:, 0] += torch.randn(self.N, device=self.dev) * 0.012
        self.vel_b[:, 1] += torch.randn(self.N, device=self.dev) * 0.010
        self.vel_b[:, 2] += self.yaw_bias + torch.randn(self.N, device=self.dev) * 0.025

        c = torch.cos(self.yaw)
        s = torch.sin(self.yaw)
        vx_w = c * self.vel_b[:, 0] - s * self.vel_b[:, 1]
        vy_w = s * self.vel_b[:, 0] + c * self.vel_b[:, 1]
        self.pos[:, 0] += vx_w * NAV_DT
        self.pos[:, 1] += vy_w * NAV_DT
        self.yaw = torch.atan2(torch.sin(self.yaw + self.vel_b[:, 2] * NAV_DT), torch.cos(self.yaw + self.vel_b[:, 2] * NAV_DT))
        self.ep_step += 1

        # Exact circle-vs-AABB obstacle clearance check
        dx_box = torch.clamp(torch.abs(self.pos[:, None, 0] - self.obs_pos[:, :, 0]) - self.obs_half[:, :, 0], min=0.0)
        dy_box = torch.clamp(torch.abs(self.pos[:, None, 1] - self.obs_pos[:, :, 1]) - self.obs_half[:, :, 1], min=0.0)
        box_dist = torch.sqrt(dx_box**2 + dy_box**2 + 1e-10).amin(dim=-1)
        collided = box_dist < ROBOT_RADIUS

        new_dist = torch.norm(self.goal - self.pos, dim=-1)
        progress = prev_dist - new_dist
        reached = new_dist <= 0.22
        out_of_bounds = (torch.abs(self.pos[:, 1]) > 1.8) | (self.pos[:, 0] < -0.6) | (self.pos[:, 0] > 4.2)

        obs, tof = self.build_obs()
        tof_valid = torch.where(tof > 0.0, tof, torch.full_like(tof, MAX_RANGE_M))
        min_tof = tof_valid.amin(dim=-1)

        cmd_delta = ((act - self.prev_act) ** 2).sum(dim=-1)
        self.prev_act.copy_(act)

        # Potential progress + forward-facing preference + clearance margin + smoothness + terminal terms
        rew = (
            6.5 * progress
            - 0.08 * cmd_delta
            - 0.04 * (act[:, 1] ** 2)  # prefer clean turning + walking forward over constant sideways crabbing
            - 0.8 * torch.clamp(0.28 - box_dist, min=0.0)
            - 0.35 * torch.clamp(0.28 - min_tof, min=0.0)
            - 0.015  # mild time pressure so robot doesn't stall forever
            + 12.0 * reached.float()
            - 6.0 * collided.float()
            - 4.0 * out_of_bounds.float()
        )

        dones = reached | collided | out_of_bounds | (self.ep_step >= self.max_steps)
        stats = {
            "reached_rate": float(reached.float().mean().item()),
            "collision_rate": float(collided.float().mean().item()),
            "mean_dist": float(new_dist.mean().item()),
            "mean_min_tof": float(min_tof.mean().item()),
        }
        if dones.any():
            done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            self.reset_envs(done_ids)
            obs, _ = self.build_obs()
        return obs, rew, dones, stats


def main() -> None:
    num_envs = int(os.environ.get("MARGOT_NAV_ENVS", "2048"))
    num_iters = int(os.environ.get("MARGOT_NAV_ITERS", "320"))
    horizon = 32
    out_dir = Path(os.environ.get("MARGOT_NAV_OUT_DIR", "/content/out/colab-tof-nav-v1"))
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    env = BatchedToFNavEnv(num_envs=num_envs, num_obstacles=6)
    ac = NavActorCritic().to(env.dev)
    opt = torch.optim.AdamW(ac.parameters(), lr=3e-4, eps=1e-5)

    env.reset_envs(torch.arange(env.N, device=env.dev))
    obs, _ = env.build_obs()
    t0 = time.perf_counter()
    total_steps = 0

    ep_reached = 0.0
    ep_collided = 0.0
    ep_count = 0.0

    for it in range(num_iters):
        obs_buf = torch.zeros(horizon, env.N, OBS_DIM, device=env.dev)
        act_buf = torch.zeros(horizon, env.N, ACT_DIM, device=env.dev)
        logp_buf = torch.zeros(horizon, env.N, device=env.dev)
        rew_buf = torch.zeros(horizon, env.N, device=env.dev)
        done_buf = torch.zeros(horizon, env.N, device=env.dev)
        val_buf = torch.zeros(horizon, env.N, device=env.dev)

        for t in range(horizon):
            with torch.no_grad():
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
            total_steps += env.N
            ep_reached += st["reached_rate"] * env.N
            ep_collided += st["collision_rate"] * env.N
            ep_count += float(dones.float().sum().item())

        with torch.no_grad():
            _, _, next_val = ac.act_dist(obs)

        adv = torch.zeros_like(rew_buf)
        gae = torch.zeros(env.N, device=env.dev)
        for t in reversed(range(horizon)):
            nv = next_val if t == horizon - 1 else val_buf[t + 1]
            mask = 1.0 - done_buf[t]
            delta = rew_buf[t] + 0.99 * nv * mask - val_buf[t]
            gae = delta + 0.99 * 0.95 * mask * gae
            adv[t] = gae
        ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, OBS_DIM)
        b_act = act_buf.reshape(-1, ACT_DIM)
        b_logp = logp_buf.reshape(-1)
        b_adv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(-1)

        batch_n = b_obs.shape[0]
        mb = batch_n // 8
        for _ in range(4):
            perm = torch.randperm(batch_n, device=env.dev)
            for s in range(0, batch_n, mb):
                idx = perm[s : s + mb]
                mean, std, val = ac.act_dist(b_obs[idx])
                dist = torch.distributions.Normal(mean, std)
                new_logp = dist.log_prob(b_act[idx]).sum(dim=-1)
                ratio = torch.exp(new_logp - b_logp[idx])
                s1 = ratio * b_adv[idx]
                s2 = torch.clamp(ratio, 0.8, 1.2) * b_adv[idx]
                pi_loss = -torch.min(s1, s2).mean()
                v_loss = 0.5 * ((val - b_ret[idx]) ** 2).mean()
                ent = dist.entropy().sum(dim=-1).mean()
                loss = pi_loss + 0.5 * v_loss - 0.005 * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()

        if (it + 1) % 20 == 0 or it == 0 or it == num_iters - 1:
            elapsed = time.perf_counter() - t0
            sps = total_steps / max(elapsed, 1e-6)
            succ = ep_reached / max(ep_count, 1.0)
            coll = ep_collided / max(ep_count, 1.0)
            row = {
                "iteration": it,
                "step": total_steps,
                "ep_rew_mean": float(rew_buf.sum(dim=0).mean().item()),
                "primary_metric": float(succ),
                "collision_rate": float(coll),
                "policy_std": float(torch.exp(ac.log_std).mean().item()),
                "steps_per_sec": float(sps),
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(
                f"[tof_nav] iter {it + 1:3d}/{num_iters} | steps={total_steps:,} | "
                f"succ={succ:.1%} coll={coll:.1%} rew={row['ep_rew_mean']:.2f} "
                f"std={row['policy_std']:.3f} sps={sps:,.0f}",
                flush=True,
            )
            ep_reached = 0.0
            ep_collided = 0.0
            ep_count = 0.0

    onnx_path = out_dir / "tof_nav.onnx"
    err = export_nav_onnx(ac.actor, onnx_path)
    ckpt_path = out_dir / f"model_{num_iters - 1}.pt"
    torch.save({"actor": ac.actor.state_dict(), "log_std": ac.log_std.detach().cpu()}, ckpt_path)
    summary = {
        "run_name": out_dir.name,
        "task": "Margot-ToF-ObstacleNav-73D",
        "obs_dim": OBS_DIM,
        "action_dim": ACT_DIM,
        "total_steps": total_steps,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "ort_parity_err": err,
        "onnx_bytes": onnx_path.stat().st_size,
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[tof_nav] Done:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
