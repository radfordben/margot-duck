"""Hardware capability detection and optimal thread/env budgeting.

Handles macOS (Apple Silicon + Intel), bare-metal Linux, and cgroup-quotaed
Linux cloud containers accurately so training never oversubscribes cores.
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path

import psutil
import torch


@dataclass(frozen=True)
class MachineFacts:
    os_name: str
    arch: str
    logical_cpus: int
    effective_cpus: int
    ram_gb: float
    has_cuda: bool
    has_mps: bool
    cuda_device_name: str | None
    recommended_device: str
    recommended_envs: int
    recommended_torch_threads: int


def effective_cpu_count() -> int:
    """Return usable CPU budget respecting Linux affinity masks and cgroup v2 quotas."""
    count = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        try:
            count = min(count, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    # Respect cgroup v2 cpu.max ("<quota> <period>") inside containers
    cgroup_max = Path("/sys/fs/cgroup/cpu.max")
    if cgroup_max.exists():
        try:
            parts = cgroup_max.read_text().strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    count = min(count, max(1, quota // period))
        except (OSError, ValueError):
            pass
    return max(1, count)


def detect_machine() -> MachineFacts:
    logical = os.cpu_count() or 1
    effective = effective_cpu_count()
    ram_gb = psutil.virtual_memory().total / (1024**3)
    has_cuda = bool(torch.cuda.is_available())
    has_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    cuda_name = torch.cuda.get_device_name(0) if has_cuda else None

    # For small 61->14 MLPs in SB3 PPO, CPU updates are frequently faster than
    # GPU transfer overhead unless batch sizes are huge; CUDA shines for mjlab.
    if has_cuda:
        device = "cuda"
        rec_envs = min(32, max(8, effective * 2))
        rec_threads = min(4, effective)
    elif has_mps:
        device = "cpu"  # Small MLP PPO on CPU beats MPS transfer overhead; opt-in via --device mps
        rec_envs = min(32, max(4, effective * 2))
        rec_threads = min(4, effective)
    else:
        device = "cpu"
        rec_envs = min(32, max(2, effective * 2))
        rec_threads = min(4, effective)

    return MachineFacts(
        os_name=platform.system(),
        arch=platform.machine(),
        logical_cpus=logical,
        effective_cpus=effective,
        ram_gb=round(ram_gb, 1),
        has_cuda=has_cuda,
        has_mps=has_mps,
        cuda_device_name=cuda_name,
        recommended_device=device,
        recommended_envs=rec_envs,
        recommended_torch_threads=rec_threads,
    )


def configure_torch_threads(num_threads: int | None = None) -> int:
    """Prevent OpenMP/PyTorch thread contention when stepping parallel MuJoCo workers."""
    facts = detect_machine()
    threads = num_threads or facts.recommended_torch_threads
    torch.set_num_threads(max(1, threads))
    return threads
