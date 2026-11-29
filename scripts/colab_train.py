#!/usr/bin/env -S colab run --gpu L4 --timeout 0
"""Remote Google Colab GPU training & ONNX export runner for MicroDuck (mjlab).

Works both as a one-shot `colab run` script and inside a persistent session:

    colab new -s microduck --gpu L4
    colab exec -s microduck --timeout 0 \
      --env MARGOT_TASK=Mjlab-VelStand-Rough-Backlash-MicroDuck \
      --env MARGOT_NUM_ENVS=4096 \
      --env MARGOT_MAX_ITERATIONS=2000 \
      --env MARGOT_RUN_NAME=colab-velstand-v1 \
      -f scripts/colab_train.py
    colab download -s microduck /content/out/policy.onnx runs/colab-velstand-v1/policy.onnx
    colab stop -s microduck
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

RL_REPO_URL = "https://github.com/pollen-robotics/microduck_rl.git"
RL_BRANCH = "develop"
RL_DIR = Path("/content/microduck_rl")
OUT_DIR = Path("/content/out")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a MicroDuck mjlab policy on Google Colab GPU.")
    parser.add_argument(
        "--mode",
        choices=("mjlab", "local"),
        default=os.environ.get("MARGOT_MODE", "mjlab"),
    )
    parser.add_argument(
        "--task",
        default=os.environ.get("MARGOT_TASK", "Mjlab-VelStand-Rough-Backlash-MicroDuck"),
    )
    parser.add_argument(
        "--skill",
        default=os.environ.get("MARGOT_SKILL", "velstand"),
    )
    parser.add_argument(
        "--local-steps",
        type=int,
        default=int(os.environ.get("MARGOT_LOCAL_STEPS", "300000")),
    )
    parser.add_argument(
        "--backlash",
        action="store_true",
        default=os.environ.get("MARGOT_BACKLASH", "") in ("1", "true", "True"),
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=int(os.environ.get("MARGOT_NUM_ENVS", "4096")),
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=int(os.environ.get("MARGOT_MAX_ITERATIONS", "2000")),
    )
    parser.add_argument(
        "--run-name",
        default=os.environ.get("MARGOT_RUN_NAME", "colab-velstand-v1"),
    )
    parser.add_argument(
        "--out-dir",
        default=os.environ.get("MARGOT_OUT_DIR", str(OUT_DIR)),
    )
    parser.add_argument(
        "--init-checkpoint",
        default=os.environ.get("MARGOT_INIT_CHECKPOINT", ""),
    )
    parser.add_argument(
        "--warm-start",
        action="store_true",
        default=os.environ.get("MARGOT_WARM_START", "") in ("1", "true", "True"),
    )
    # Ignore Jupyter/Colab kernel args if invoked via colab exec -f
    args, _ = parser.parse_known_args()
    return args


def _run_checked(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"[colab_train] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _ensure_gpu() -> str:
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError("No NVIDIA GPU detected on this Colab runtime.")
    gpu_desc = res.stdout.strip()
    print(f"[colab_train] GPU: {gpu_desc}", flush=True)
    return gpu_desc


def _ensure_uv(env: dict[str, str]) -> str:
    local_bin = str(Path.home() / ".local" / "bin")
    env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
    uv_path = shutil.which("uv", path=env["PATH"])
    if uv_path is None:
        print("[colab_train] Installing uv...", flush=True)
        subprocess.run(
            "curl -LsSf https://astral.sh/uv/install.sh | sh",
            shell=True,
            env=env,
            check=True,
        )
        uv_path = shutil.which("uv", path=env["PATH"])
    if uv_path is None:
        raise RuntimeError("Failed to install uv.")
    return uv_path


def _parse_rsl_rl_metrics(log_text: str) -> list[dict[str, float | int]]:
    """Parse rsl_rl stdout blocks into structured per-iteration metric records."""
    clean_text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", log_text)
    records: list[dict[str, float | int]] = []
    blocks = re.split(r"(?=Learning iteration\s+\d+/\d+)", clean_text)
    for block in blocks:
        m_iter = re.search(r"Learning iteration\s+(\d+)/(\d+)", block)
        if not m_iter:
            continue
        rec: dict[str, float | int] = {
            "iteration": int(m_iter.group(1)),
            "max_iterations": int(m_iter.group(2)),
        }
        patterns = {
            "steps_per_sec": r"(?:Steps per second|Computation):\s+([\d.]+)",
            "total_timesteps": r"(?:Total steps|Total timesteps):\s+(\d+)",
            "iteration_time_s": r"Iteration time:\s+([\d.]+)s",
            "ep_rew_mean": r"Mean reward:\s+([-\d.]+)",
            "ep_len_mean": r"Mean episode length:\s+([\d.]+)",
            "policy_std": r"(?:Mean action std|Mean action noise std):\s+([\d.]+)",
            "value_loss": r"(?:Mean value loss|Mean value_function loss):\s+([-\d.]+)",
            "surrogate_loss": r"Mean surrogate loss:\s+([-\d.]+)",
            "entropy": r"(?:Mean entropy loss|Mean entropy):\s+([-\d.]+)",
            "expert_bc_loss": r"Mean expert_bc loss:\s+([-\d.]+)",
            "vel_xy_error": r"Metrics/twist/error_vel_xy:\s+([-\d.]+)",
            "air_time_mean": r"Metrics/air_time_mean:\s+([-\d.]+)",
            "slip_vel_mean": r"Metrics/slip_velocity_mean:\s+([-\d.]+)",
        }
        for key, pat in patterns.items():
            m = re.search(pat, block, flags=re.IGNORECASE)
            if m:
                val = float(m.group(1))
                rec[key] = int(val) if key == "total_timesteps" else val
        terms: dict[str, float] = {}
        for m_term in re.finditer(r"Episode_Reward/([A-Za-z0-9_]+):\s+([-\d.]+)", block):
            tval = float(m_term.group(2))
            rec[f"diag/{m_term.group(1)}"] = tval
            terms[m_term.group(1)] = tval
        if terms:
            rec["terms"] = terms
        if "total_timesteps" in rec:
            rec["timesteps"] = rec["total_timesteps"]
            rec["step"] = rec["total_timesteps"]
        if "policy_std" in rec:
            rec["policy_std_deg"] = round(float(rec["policy_std"]) * 57.2957795, 2)
        records.append(rec)
    return records


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    gpu_desc = _ensure_gpu()

    env = os.environ.copy()
    env["UV_HTTP_TIMEOUT"] = "600"
    env["PYTHONUNBUFFERED"] = "1"
    env["WANDB_MODE"] = "disabled"
    if args.warm_start:
        env["MICRODUCK_WARM_START"] = "1"
    uv_bin = _ensure_uv(env)

    if args.mode == "local":
        margot_dir = Path("/content/margot-duck")
        if not margot_dir.exists():
            _run_checked(
                ["git", "clone", "--depth=1", "https://github.com/radfordben/margot-duck.git", str(margot_dir)],
                env=env,
            )
        _run_checked(["bash", "scripts/setup.sh"], cwd=margot_dir, env=env)
        _run_checked([uv_bin, "sync", "--extra", "accel"], cwd=margot_dir, env=env)
        local_cmd = [
            uv_bin,
            "run",
            "margot",
            "train",
            args.skill,
            "--steps",
            str(args.local_steps),
            "--envs",
            "8",
            "--device",
            "cuda",
            "--run-name",
            args.run_name,
        ]
        if args.backlash:
            local_cmd.append("--backlash")
        _run_checked(local_cmd, cwd=margot_dir, env=env)
        run_dir = margot_dir / "runs" / args.run_name
        shutil.copy2(run_dir / "policy.onnx", out_dir / "policy.onnx")
        if (run_dir / "metrics.jsonl").exists():
            shutil.copy2(run_dir / "metrics.jsonl", out_dir / "metrics.jsonl")
        print(f"[colab_train] DONE local run -> {out_dir / 'policy.onnx'}", flush=True)
        return

    if not RL_DIR.exists():
        _run_checked(
            ["git", "clone", "--depth=1", "--branch", RL_BRANCH, RL_REPO_URL, str(RL_DIR)],
            env=env,
        )
    else:
        print(f"[colab_train] Reusing existing {RL_DIR}", flush=True)

    _run_checked([uv_bin, "sync"], cwd=RL_DIR, env=env)

    train_cmd = [
        uv_bin,
        "run",
        "train",
        args.task,
        "--env.scene.num-envs",
        str(args.num_envs),
        "--agent.max-iterations",
        str(args.max_iterations),
        "--agent.logger",
        "tensorboard",
        "--agent.run-name",
        args.run_name,
    ]
    if args.init_checkpoint:
        train_cmd.extend(["--init-checkpoint", args.init_checkpoint])
    print(f"[colab_train] Launching training: {' '.join(train_cmd)}", flush=True)

    log_path = out_dir / "train.log"
    train_t0 = time.time()
    log_chunks: list[str] = []
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            train_cmd,
            cwd=RL_DIR,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log_f.write(line)
            log_chunks.append(line)
            # Echo key progress lines cleanly so remote caller sees live heartbeats
            if any(
                tok in line
                for tok in (
                    "Learning iteration",
                    "Mean reward:",
                    "Mean episode length:",
                    "Mean action std:",
                    "Steps per second:",
                    "Total steps:",
                    "ETA:",
                    "Saving",
                    "Error",
                    "Traceback",
                    "[INFO]",
                    "Loading",
                )
            ):
                sys.stdout.write(line)
                sys.stdout.flush()
        rc = proc.wait()
    if rc != 0:
        tail = "".join(log_chunks[-80:])
        raise RuntimeError(f"Training failed with exit code {rc}.\nLast log lines:\n{tail}")

    train_elapsed_s = time.time() - train_t0
    full_log = "".join(log_chunks)
    metrics = _parse_rsl_rl_metrics(full_log)
    for rec in metrics:
        if "timesteps" not in rec and "iteration" in rec:
            rec["timesteps"] = int(rec["iteration"] + 1) * int(args.num_envs) * 24
        if "policy_std" in rec and "policy_std_deg" not in rec:
            rec["policy_std_deg"] = round(float(rec["policy_std"]) * 57.2957795, 2)
    metrics_path = out_dir / "metrics.jsonl"
    with metrics_path.open("w", encoding="utf-8") as mf:
        for rec in metrics:
            mf.write(json.dumps(rec) + "\n")
    print(f"[colab_train] Parsed {len(metrics)} training iterations -> {metrics_path}", flush=True)

    ckpts = sorted((RL_DIR / "logs" / "rsl_rl").rglob("model_*.pt"), key=lambda p: p.stat().st_mtime)
    if not ckpts:
        raise FileNotFoundError("No model_*.pt checkpoint produced under logs/rsl_rl")
    latest_ckpt = ckpts[-1]
    onnx_path = out_dir / "policy.onnx"
    print(f"[colab_train] Exporting latest checkpoint {latest_ckpt} -> {onnx_path}", flush=True)
    _run_checked(
        [
            uv_bin,
            "run",
            "scripts/export.py",
            args.task,
            "--checkpoint-file",
            str(latest_ckpt),
            "--onnx-file",
            str(onnx_path),
        ],
        cwd=RL_DIR,
        env=env,
    )

    summary = {
        "task": args.task,
        "run_name": args.run_name,
        "gpu": gpu_desc,
        "num_envs": args.num_envs,
        "max_iterations": args.max_iterations,
        "checkpoint": str(latest_ckpt),
        "onnx_path": str(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "train_elapsed_s": round(train_elapsed_s, 1),
        "total_elapsed_s": round(time.time() - t0, 1),
        "iterations_logged": len(metrics),
        "final_metrics": metrics[-1] if metrics else {},
    }
    summary_path = out_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    run_meta = {
        "run_name": args.run_name,
        "skill": args.task,
        "status": "completed",
        "description": f"Colab {gpu_desc} mjlab run ({args.num_envs} envs x {args.max_iterations} iters).",
        "wall_seconds": round(train_elapsed_s, 1),
        "steps_per_sec": summary["final_metrics"].get("steps_per_sec"),
        "use_symmetry": False,
    }
    (out_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")
    (out_dir / "DONE").write_text("ok\n", encoding="utf-8")
    print(f"[colab_train] DONE: {json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
