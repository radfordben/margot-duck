"""Unified CLI for margot-duck (`uv run margot ...`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.table import Table

from margot_duck import __version__
from margot_duck.contract import (
    OFFICIAL_POLICIES_DIR,
    REPO_ROOT,
    get_microduck_rl_dir,
    get_robot_assets_dir,
)
from margot_duck.deployment.evaluator import evaluate_policy
from margot_duck.deployment.export_onnx import export_sb3_to_onnx
from margot_duck.deployment.publisher import package_and_publish
from margot_duck.deployment.renderer import render_policy_rollout
from margot_duck.deployment.report import generate_training_report
from margot_duck.hardware.robotd_client import RobotdClient, deploy_policy_ssh
from margot_duck.machine import detect_machine
from margot_duck.rewards.registry import list_reward_terms
from margot_duck.skills.base import SpawnMode, get_skill, list_skills
from margot_duck.skills.scaffold import scaffold_skill
from margot_duck.training.mjlab_bridge import (
    ColabGpu,
    arena_commands,
    colab_cli_command,
    colab_notebook_url,
    generate_mjlab_task_stub,
    isaac_lab_commands,
    mjlab_train_command,
)
from margot_duck.training.ppo_trainer import TrainConfig, train_skill

app = typer.Typer(
    name="margot",
    help="Pollen Robotics MicroDuck — local-to-sim2real RL training, evaluation, studio & hardware deploy.",
    no_args_is_help=True,
)
duck_app = typer.Typer(help="Control & deploy safely to a real MicroDuck or `duck-sim` via robotd.")
app.add_typer(duck_app, name="duck")
s0_app = typer.Typer(help="Margot S0 unified walking + 21-emotion reference synthesis, eval & tour rendering.")
app.add_typer(s0_app, name="s0")
companion_app = typer.Typer(help="Autonomous Companion brain (Tamagotchi vitals, chat/voice & robotd loop).")
app.add_typer(companion_app, name="companion")

console = Console()


@app.command()
def info() -> None:
    """Show machine hardware budget, upstream MJCF status, and installed policies."""
    facts = detect_machine()
    rl_dir = get_microduck_rl_dir()
    assets_ok = (get_robot_assets_dir() / "robot_walk.xml").exists()
    backlash_ok = (get_robot_assets_dir() / "robot_walk_backlash.xml").exists()
    official_onnx = sorted(OFFICIAL_POLICIES_DIR.glob("*.onnx")) if OFFICIAL_POLICIES_DIR.exists() else []
    runs_dir = REPO_ROOT / "runs"
    local_runs = sorted(runs_dir.glob("*/run_meta.json")) if runs_dir.exists() else []

    t = Table(title=f"margot-duck v{__version__} — Environment Facts", show_header=False)
    t.add_row("Machine", f"{facts.os_name} {facts.arch} · {facts.effective_cpus}/{facts.logical_cpus} CPUs · {facts.ram_gb} GB RAM")
    t.add_row("Accelerators", f"CUDA={facts.has_cuda} ({facts.cuda_device_name or 'none'}) · MPS={facts.has_mps}")
    t.add_row("Recommended local", f"--device {facts.recommended_device} --envs {facts.recommended_envs}")
    t.add_row("Upstream microduck_rl", f"{rl_dir} ({'OK' if assets_ok else 'MISSING — run ./scripts/setup.sh'})")
    t.add_row("Backlash ±1° MJCFs", "OK" if backlash_ok else "missing")
    t.add_row("Official HF policies", f"{len(official_onnx)} ONNX files in {OFFICIAL_POLICIES_DIR}")
    t.add_row("Registered skills", f"{len(list_skills())} skills / {len(list_reward_terms())} reward terms")
    t.add_row("Local training runs", str(len(local_runs)))
    console.print(t)


@app.command()
def skills(show_rewards: bool = typer.Option(False, "--rewards", help="Also list all reward terms")) -> None:
    """List all registered trainable MicroDuck skills."""
    t = Table(title="Registered MicroDuck Skills")
    t.add_column("Skill", style="bold yellow")
    t.add_column("Kind")
    t.add_column("Model")
    t.add_column("Sym")
    t.add_column("Description")
    for s in list_skills():
        t.add_row(s.name, s.manifest_kind, s.model_variant, "yes" if s.use_symmetry else "no", s.description)
    console.print(t)

    if show_rewards:
        rt = Table(title="Registered Reward & Penalty Terms")
        rt.add_column("Name", style="bold cyan")
        rt.add_column("Kind")
        rt.add_column("Description")
        for r in list_reward_terms():
            rt.add_row(r.name, r.kind, r.description)
        console.print(rt)


@app.command("new-skill")
def new_skill(
    name: str = typer.Argument(..., help="Short snake_case skill name (e.g. spin_wave)"),
    description: str = typer.Option("Custom MicroDuck skill", "--description", "-d"),
    kind: Literal["episodic", "perpetual"] = typer.Option("episodic", "--kind"),
    duration: float = typer.Option(4.0, "--duration", help="Duration in seconds for episodic skills"),
) -> None:
    """Scaffold a new custom MicroDuck skill module and unit test."""
    files = scaffold_skill(name, description=description, kind=kind, duration_s=duration)
    for f in files:
        console.print(f"[green]Created[/green] {f}")


@app.command()
def train(
    skill: str = typer.Argument(..., help="Registered skill name (see `margot skills`)"),
    steps: int = typer.Option(200_000, "--steps", "-s", help="Total environment timesteps"),
    envs: int | None = typer.Option(None, "--envs", "-e", help="Parallel MuJoCo workers"),
    run_name: str = typer.Option("", "--run-name", "-n", help="Run folder name under runs/"),
    seed: int = typer.Option(42, "--seed"),
    backlash: bool = typer.Option(False, "--backlash", help="Train with ±1 deg gear backlash"),
    no_bam: bool = typer.Option(False, "--no-bam", help="Use simplified XML PD instead of BAM M6"),
    dr: str | None = typer.Option(None, "--dr", help="Override DR preset: none|light|sim2real"),
    device: str = typer.Option("auto", "--device", help="auto|cpu|mps|cuda"),
    lr: float = typer.Option(3e-4, "--lr"),
    resume: Path | None = typer.Option(None, "--resume", help="Resume from existing run directory"),
    description: str = typer.Option("", "--description", "-d"),
) -> None:
    """Train a MicroDuck skill locally with BAM M6 physics & auto-export ONNX."""
    cfg = TrainConfig(
        skill=skill,
        run_name=run_name,
        total_steps=steps,
        num_envs=envs,
        seed=seed,
        backlash=backlash,
        use_bam=not no_bam,
        dr_preset=dr,
        device=device,
        learning_rate=lr,
        resume_from=resume,
        description=description,
    )
    console.print(f"[bold]Training skill '{skill}'[/bold] for {steps:,} steps (backlash={backlash}, bam={not no_bam})...")
    res = train_skill(cfg)
    console.print(
        f"[green]Done![/green] {res.total_steps:,} steps in {res.wall_seconds:.1f}s "
        f"({res.steps_per_sec:.0f} sps) -> [bold]{res.onnx_path}[/bold]"
    )


@app.command()
def export(
    run_dir: Path = typer.Argument(..., help="Run directory containing model.zip and vecnormalize.pkl"),
    out: Path | None = typer.Option(None, "--out", "-o", help="Output .onnx path"),
    task_id: str = typer.Option("MargotDuck-Custom", "--task-id"),
) -> None:
    """Export an SB3 run to deployable ONNX with the obs normalizer baked in."""
    rep = export_sb3_to_onnx(run_dir, output_path=out, task_id=task_id)
    console.print(
        f"[green]Exported[/green] {rep.onnx_path} ({rep.size_bytes / 1024:.1f} KiB, "
        f"normalizer_baked={rep.normalizer_baked}, max_parity_err={rep.max_abs_parity_err:.2e})"
    )


@app.command("eval")
def eval_cmd(
    onnx_path: Path = typer.Argument(..., help="Path to 61D->14D .onnx policy"),
    suite: Literal["quick", "full"] = typer.Option("quick", "--suite", help="quick or full safety battery"),
    no_backlash: bool = typer.Option(False, "--no-backlash"),
    out: Path | None = typer.Option(None, "--out", "-o", help="Write eval_report.json"),
) -> None:
    """Run BAM M6 hardware-readiness & sim2real safety gates on any ONNX policy."""
    report = evaluate_policy(
        onnx_path, suite=suite, include_backlash=not no_backlash, out_json=out
    )
    color = {"PASS": "green", "WARN": "yellow", "FAIL": "red"}[report.verdict]
    console.print(f"\n[bold {color}]Verdict: {report.verdict}[/bold {color}] — {onnx_path}")

    t = Table(title=f"BAM M6 Safety Evaluation ({suite})")
    t.add_column("Scenario")
    t.add_column("Survived")
    t.add_column("z (m)")
    t.add_column("max tilt")
    t.add_column("mean vx")
    t.add_column("vel RMSE")
    t.add_column("peak tau")
    t.add_column("peak |az|")
    for s in report.scenarios:
        t.add_row(
            s["name"],
            "[green]YES[/green]" if s["survived"] else f"[red]NO ({s['survival_s']}s)[/red]",
            f"{s['mean_trunk_z']:.3f}",
            f"{s['max_tilt_deg']:.1f}°",
            f"{s['mean_vx']:+.2f}",
            f"{s['vel_tracking_rmse']:.3f}",
            f"{s['peak_torque_nm']:.2f} Nm",
            f"{s['peak_impact_az']:.1f}",
        )
    console.print(t)
    if report.safety_gates["notes"]:
        for note in report.safety_gates["notes"]:
            console.print(f"[yellow]! {note}[/yellow]")
    if out:
        console.print(f"Saved report -> {out}")


@app.command()
def render(
    onnx_path: Path = typer.Argument(..., help="Path to .onnx policy"),
    out: Path = typer.Option(Path("renders/latest"), "--out", "-o"),
    seconds: float = typer.Option(4.0, "--seconds"),
    vx: float = typer.Option(0.25, "--vx"),
    vy: float = typer.Option(0.0, "--vy"),
    vyaw: float = typer.Option(0.0, "--vyaw"),
    backlash: bool = typer.Option(False, "--backlash"),
    spawn: SpawnMode = typer.Option("standing", "--spawn"),
) -> None:
    """Render headless MP4 video (`media/preview.mp4`) + captioned contact sheet PNG."""
    res = render_policy_rollout(
        onnx_path,
        out,
        seconds=seconds,
        twist_cmd=(vx, vy, vyaw),
        backlash=backlash,
        forced_spawn=spawn,
    )
    console.print(
        f"[green]Rendered[/green] {res.frames_rendered} frames (survived={res.survived}, {res.survival_s}s)\n"
        f"  Video:         {res.video_path}\n"
        f"  Contact sheet: {res.contact_sheet_path}"
    )


@app.command()
def report(
    run_dirs: list[Path] = typer.Argument(..., help="One or more run folders under runs/"),
    out: Path = typer.Option(Path("renders/training_report.html"), "--out", "-o"),
) -> None:
    """Generate a self-contained interactive HTML learning curve & reward breakdown dashboard."""
    res = generate_training_report(run_dirs, out)
    console.print(
        f"[green]Generated report[/green] -> [bold]{res.html_path}[/bold] "
        f"({len(res.runs_included)} run(s), {res.total_points} rollout points)"
    )


@app.command()
def publish(
    onnx_path: Path = typer.Argument(..., help="Path to validated .onnx policy"),
    name: str = typer.Option(..., "--name", help="Bare skill name (e.g. polite-bow)"),
    kind: Literal["episodic", "perpetual"] = typer.Option("episodic", "--kind"),
    description: str = typer.Option(..., "--description", "-d"),
    bundle_dir: Path = typer.Option(Path("exports/bundle"), "--out", "-o"),
    duration: float | None = typer.Option(None, "--duration"),
    unwind: float | None = typer.Option(None, "--unwind"),
    entry_pose: Literal["standing", "seated"] = typer.Option("standing", "--entry-pose"),
    slot: str | None = typer.Option(None, "--slot"),
    preview: Path | None = typer.Option(None, "--preview"),
    repo: str | None = typer.Option(None, "--repo", help="HF Hub repo id: user/microduck-skill"),
    push: bool = typer.Option(False, "--push", help="Upload packaged bundle to Hugging Face Hub"),
    public: bool = typer.Option(False, "--public", help="Make HF repo public (required for Arena)"),
) -> None:
    """Package a Schema-2 MicroDuck bundle and optionally publish to Hugging Face Hub."""
    res = package_and_publish(
        onnx_path,
        bundle_dir,
        name=name,
        kind=kind,
        description=description,
        duration_s=duration,
        unwind_s=unwind,
        entry_pose=entry_pose,
        slot=slot,
        preview_mp4=preview,
        repo_id=repo,
        push=push,
        private=not public,
    )
    console.print(f"[green]Packaged bundle[/green] -> {res.bundle_dir}")
    console.print(f"  Manifest: {res.manifest_path}")
    console.print(f"  README:   {res.readme_path}")
    if res.hub_url:
        console.print(f"  Hub URL:  [bold]{res.hub_url}[/bold]")


@app.command()
def colab(
    skill: str = typer.Argument("velstand", help="Skill to train on Google Colab GPU"),
    gpu: ColabGpu = typer.Option("L4", "--gpu", help="Colab GPU tier: L4 (best value) | A100 | T4"),
    mode: Literal["mjlab", "local"] = typer.Option(
        "mjlab", "--mode", help="mjlab (4096-env MuJoCo Warp) or local (margot-duck PPO)"
    ),
    envs: int = typer.Option(4096, "--envs", help="Parallel envs for mjlab mode"),
    iterations: int = typer.Option(3000, "--iterations", help="PPO iterations for mjlab mode"),
    local_steps: int = typer.Option(300_000, "--steps", help="Total steps for local mode"),
    run_name: str | None = typer.Option(None, "--run-name", "-n"),
) -> None:
    """Print Open-in-Colab notebook URL and `google-colab-cli` command for a skill."""
    spec = get_skill(skill)
    console.print(f"[bold]Google Colab GPU Training for '{spec.name}' ({spec.mjlab_task_id})[/bold]\n")
    console.print("[cyan]# 1. Browser notebook (Google AI Pro L4/A100 + Drive persistence):[/cyan]")
    console.print(colab_notebook_url())
    console.print("\n[cyan]# 2. Terminal via google-colab-cli (auto-stops VM on exit):[/cyan]")
    console.print(
        colab_cli_command(
            skill,
            gpu=gpu,
            mode=mode,
            num_envs=envs,
            max_iterations=iterations,
            local_steps=local_steps,
            run_name=run_name,
        )
    )


@app.command()
def mjlab(
    skill: str = typer.Argument("walk", help="Skill to promote to GPU sim2real"),
    gpu: ColabGpu = typer.Option("L4", "--gpu", help="Google Colab GPU tier: L4 | A100 | T4"),
    write_stub: Path | None = typer.Option(None, "--write-stub", help="Write mjlab task cfg stub"),
    show_arena: bool = typer.Option(False, "--arena", help="Show Microduck Arena challenge commands"),
    show_isaac: bool = typer.Option(False, "--isaac", help="Show NVIDIA Isaac Lab 3.0 commands"),
) -> None:
    """Print Google Colab, local CUDA, Microduck Arena, and Isaac Lab 3.0 sim2real commands."""
    spec = get_skill(skill)
    console.print(f"[bold]GPU Sim2Real Promotion for '{spec.name}' ({spec.mjlab_task_id})[/bold]\n")
    console.print("[cyan]# Google Colab Notebook (recommended with Google AI Pro L4/A100):[/cyan]")
    console.print(colab_notebook_url())
    console.print(f"\n[cyan]# Google Colab CLI (--gpu {gpu}, auto-stops VM when done):[/cyan]")
    console.print(colab_cli_command(skill, gpu=gpu, mode="mjlab"))
    console.print("\n[cyan]# Local NVIDIA CUDA GPU:[/cyan]")
    console.print(mjlab_train_command(skill))

    if write_stub is not None:
        write_stub.parent.mkdir(parents=True, exist_ok=True)
        write_stub.write_text(generate_mjlab_task_stub(spec))
        console.print(f"\n[green]Wrote mjlab task stub[/green] -> {write_stub}")

    if show_arena:
        console.print("\n[bold]Microduck Arena Challenges:[/bold]")
        for slug, cmds in arena_commands().items():
            console.print(f"  [yellow]{slug}[/yellow] ({cmds['description']}): {cmds['workshop']}")

    if show_isaac:
        console.print("\n[bold]NVIDIA Isaac Lab 3.0 + Newton Cookbooks:[/bold]")
        for k, cmd in isaac_lab_commands().items():
            console.print(f"  [yellow]{k}[/yellow]:\n    {cmd}")


@app.command()
def studio(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port", "-p"),
    policy: Path | None = typer.Option(None, "--policy", help="Initial ONNX policy to load"),
    backlash: bool = typer.Option(False, "--backlash"),
) -> None:
    """Launch the interactive 3D Web Studio (Three.js + BAM M6 + 8x8 ToF telemetry)."""
    from margot_duck.studio.server import run_studio

    console.print(f"[bold green]Starting Margot Duck Studio[/bold green] at http://{host}:{port}")
    run_studio(host=host, port=port, initial_policy=policy, backlash=backlash)


# ---------------------------------------------------------------------------
# `margot duck` subcommands for real hardware & `duck-sim`
# ---------------------------------------------------------------------------


@duck_app.command("health")
def duck_health(socket_path: Path | None = typer.Option(None, "--socket")) -> None:
    """Query robotd health over Unix socket."""
    res = RobotdClient(socket_path).health()
    console.print_json(json.dumps(res))


@duck_app.command("stand")
def duck_stand(socket_path: Path | None = typer.Option(None, "--socket")) -> None:
    """Command the duck into standing/walk mode."""
    console.print(RobotdClient(socket_path).stand())


@duck_app.command("walk")
def duck_walk(
    vx: float = typer.Option(0.15, "--vx"),
    vy: float = typer.Option(0.0, "--vy"),
    vyaw: float = typer.Option(0.0, "--vyaw"),
    socket_path: Path | None = typer.Option(None, "--socket"),
) -> None:
    """Send a safety-enveloped velocity intent to robotd."""
    console.print(RobotdClient(socket_path).set_velocity(vx=vx, vy=vy, vyaw=vyaw))


@duck_app.command("stop")
def duck_stop(socket_path: Path | None = typer.Option(None, "--socket")) -> None:
    """Zero velocity intent immediately."""
    console.print(RobotdClient(socket_path).stop())


@duck_app.command("deploy")
def duck_deploy(
    onnx_path: Path = typer.Argument(..., help="Validated local policy.onnx"),
    host: str = typer.Option(..., "--host", help="Robot hostname or IP (e.g. microduck.local)"),
    slot: str = typer.Option("walk", "--slot", help="Target slot: walk|stand|sitstand|roulade|..."),
    user: str = typer.Option("microduck", "--user"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Validate locally, scp to real MicroDuck, load slot, and verify health."""
    res = deploy_policy_ssh(onnx_path, host=host, slot=slot, user=user, dry_run=dry_run)
    console.print(res.output)
    console.print(f"[cyan]Rollback command:[/cyan] {res.rollback_cmd}")


@duck_app.command("rehearse")
def duck_rehearse(
    host: str = typer.Option("microduck.local", "--host", help="Target MicroDuck hostname"),
    hf_user: str = typer.Option("<hf-user>", "--hf-user", help="Hugging Face username for publish commands"),
    socket_path: Path | None = typer.Option(None, "--socket", help="Optional robotd / duck-sim Unix socket"),
    out: Path | None = typer.Option(None, "--out", help="Write full JSON rehearsal report"),
    live_only: bool = typer.Option(False, "--live-only", help="Fail if no live duck-sim/robotd socket is running"),
) -> None:
    """Validate all custom bundles, rehearse robotd RPC, and emit HF publish + hardware deploy commands."""
    from margot_duck.hardware.rehearsal import rehearse_bundle_catalog

    rep = rehearse_bundle_catalog(
        hf_user=hf_user,
        host=host,
        socket_path=socket_path,
        allow_ephemeral_harness=not live_only,
    )
    sr = rep.socket_rehearsal
    sock_style = "green" if sr.passed else "red"
    console.print(
        f"[bold]Socket rehearsal[/bold] ({sr.mode} @ {sr.socket_path}): "
        f"[{sock_style}]{'PASS' if sr.passed else 'FAIL'}[/{sock_style}] ({len(sr.checks)} checks)"
    )
    table = Table(title="Custom Bundle Hardware & HF Publish Readiness")
    table.add_column("Bundle")
    table.add_column("Contract")
    table.add_column("Verdict")
    table.add_column("p95 (ms)")
    table.add_column("HW Ready")
    table.add_column("HF Ready")
    for b in rep.bundles:
        table.add_row(
            b.name,
            b.contract,
            b.verdict,
            f"{b.p95_ms:.3f}",
            "[green]YES[/green]" if b.ready_for_hardware else "[yellow]NO[/yellow]",
            "[green]YES[/green]" if b.ready_for_hf else "[yellow]NO[/yellow]",
        )
    console.print(table)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep.to_dict(), indent=2) + "\n")
        console.print(f"[cyan]Saved rehearsal report[/cyan] -> {out}")
    if not sr.passed:
        raise typer.Exit(code=1)


@duck_app.command("shadow")
def duck_shadow(
    onnx_path: Path = typer.Argument(..., help="Path to 61D->14D .onnx policy to verify in read-only shadow mode"),
    frames: int = typer.Option(50, "--frames", "-n", help="Number of state frames to run in shadow mode"),
    sim: bool = typer.Option(False, "--sim", help="Use local BAM M6 MuJoCo standing sim instead of live robotd socket"),
    socket_path: Path | None = typer.Option(None, "--socket", help="Optional robotd / duck-sim Unix socket"),
    out: Path | None = typer.Option(None, "--out", "-o", help="Write JSON shadow check report"),
) -> None:
    """Run an ONNX policy in read-only shadow mode without ever sending motor commands."""
    from margot_duck.hardware.shadow import run_shadow_check

    rep = run_shadow_check(onnx_path, frames=frames, socket_path=socket_path, use_sim=sim)
    color = {"SAFE_TO_ENABLE": "green", "WARN": "yellow", "BLOCK": "red"}[rep.verdict]
    console.print(
        f"[bold {color}]Shadow Verdict: {rep.verdict}[/bold {color}] "
        f"(frames={rep.frames_evaluated}, writes_sent={rep.write_commands_sent}, "
        f"gz={rep.mean_gravity_z:+.3f}, max_norm={rep.max_action_norm:.2f}, "
        f"max_delta={rep.max_joint_delta_rad:.2f} rad, p95={rep.p95_latency_ms:.3f} ms)"
    )
    for note in rep.notes:
        console.print(f"[yellow]! {note}[/yellow]")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep.to_dict(), indent=2) + "\n")
    if rep.verdict == "BLOCK":
        raise typer.Exit(code=1)


@duck_app.command("do")
def duck_do(
    skill_name: str = typer.Argument(..., help="Skill name registered on robotd (e.g. spin-colab)"),
    cmd: str | None = typer.Option(None, "--command", help="Optional X,Y,Z per-run command"),
    cmd_min: str | None = typer.Option(None, "--command-min", help="Declared lower bound X,Y,Z"),
    cmd_max: str | None = typer.Option(None, "--command-max", help="Declared upper bound X,Y,Z"),
    socket_path: Path | None = typer.Option(None, "--socket"),
) -> None:
    """Invoke upstream robotd 0.24.2 `robot.do` with strict command-bound refusal."""

    def _parse_xyz(raw: str | None) -> tuple[float, float, float] | None:
        if raw is None:
            return None
        parts = [float(p.strip()) for p in raw.split(",")]
        if len(parts) != 3:
            raise typer.BadParameter(f"Expected 3 comma-separated floats, got {raw!r}")
        return (parts[0], parts[1], parts[2])

    res = RobotdClient(socket_path).do_skill(
        skill_name,
        command=_parse_xyz(cmd),
        command_min=_parse_xyz(cmd_min),
        command_max=_parse_xyz(cmd_max),
    )
    console.print_json(json.dumps(res))


@duck_app.command("policies")
def duck_policies(socket_path: Path | None = typer.Option(None, "--socket")) -> None:
    """List installed slots and skills from robotd (`policy.list`)."""
    console.print_json(json.dumps(RobotdClient(socket_path).policy_list()))


@app.command("mcp")
def mcp_cmd(
    transport: Literal["mock", "sim", "unix", "ssh"] = typer.Option(
        "mock", "--transport", "-t", help="Transport: mock | sim | unix | ssh"
    ),
    host: str | None = typer.Option(None, "--host", help="Robot host for ssh transport (e.g. microduck.local)"),
    socket_path: Path | None = typer.Option(None, "--socket", help="Unix socket path for unix transport"),
    print_config: bool = typer.Option(
        False, "--print-config", help="Print copy-paste MCP JSON config for Claude / Cursor / Gemini CLI and exit"
    ),
) -> None:
    """Run the agent-agnostic MargotDuck MCP server over stdio."""
    from margot_duck.hardware.mcp_server import client_config_snippet, run_mcp_stdio

    if print_config:
        console.print_json(json.dumps(client_config_snippet(transport=transport, host=host or "microduck.local")))
        return
    run_mcp_stdio(transport=transport, host=host, socket_path=socket_path)


# ---------------------------------------------------------------------------
# `margot s0` subcommands for unified walking + 21-emotion S0 stack
# ---------------------------------------------------------------------------


@s0_app.command("build-refs")
def s0_build_refs(
    out: Path = typer.Option(Path("data/s0_references.npz"), "--out", "-o"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Generate and ZMP/IK-verify all 21 emotions x 4 looping takes into an NPZ library."""
    from margot_duck.s0 import balance_and_verify_library, save_reference_library

    lib = balance_and_verify_library(seed=seed)
    save_reference_library(lib, out)
    console.print(f"[green]Saved verified S0 references[/green] -> {out}")
    console.print_json(json.dumps(lib.summary()))


@s0_app.command("eval")
def s0_eval(
    onnx_path: Path = typer.Argument(..., help="119D->10D S0 student ONNX or 61D->14D policy ONNX"),
    refs: Path = typer.Option(Path("data/s0_references.npz"), "--refs"),
    backlash: bool = typer.Option(True, "--backlash/--no-backlash"),
    out: Path | None = typer.Option(None, "--out", "-o"),
) -> None:
    """Evaluate a policy across all 21 emotions (standing, walking+emoting, transitions) in BAM M6."""
    from margot_duck.s0 import evaluate_s0_policy, load_reference_library

    lib = load_reference_library(refs)
    rep = evaluate_s0_policy(onnx_path, lib, backlash=backlash)
    console.print(
        f"[bold]{rep.policy_mode}[/bold] ({onnx_path}) | "
        f"standing={rep.standing_pass_count}/{rep.standing_total} | "
        f"walking={rep.walking_pass_count}/{rep.walking_total} | "
        f"transition={rep.transition_survived} | "
        f"leg_rmse={rep.mean_leg_rmse_rad:.4f} rad | head_rmse={rep.mean_head_rmse_rad:.4f} rad"
    )
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
        console.print(f"Saved report -> {out}")


@s0_app.command("render")
def s0_render(
    onnx_path: Path = typer.Argument(..., help="119D->10D S0 student ONNX or 61D->14D policy ONNX"),
    refs: Path = typer.Option(Path("data/s0_references.npz"), "--refs"),
    out: Path = typer.Option(Path("renders/s0-tour"), "--out", "-o"),
    backlash: bool = typer.Option(True, "--backlash/--no-backlash"),
) -> None:
    """Render an unbroken 9-emotion + walking transition MP4 and annotated 3x3 contact sheet."""
    from margot_duck.s0 import load_reference_library, render_s0_tour

    lib = load_reference_library(refs)
    vid, sheet = render_s0_tour(onnx_path, lib, out, backlash=backlash)
    console.print(f"[green]Rendered S0 tour[/green] -> {vid} and {sheet}")


@app.command()
def hub(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port", "-p"),
    policy: Path | None = typer.Option(None, "--policy", help="Initial ONNX policy to load"),
    backlash: bool = typer.Option(False, "--backlash", help="Start with ±1 deg gear backlash enabled"),
) -> None:
    """Launch the MargotDuck Hub web application (3D Sim, Policies, Training & Companion)."""
    from margot_duck.studio.server import run_studio

    console.print(f"[bold green]Starting MargotDuck Hub[/bold green] at http://{host}:{port}")
    run_studio(host=host, port=port, initial_policy=policy, backlash=backlash)


@companion_app.command("run")
def companion_run(
    socket_path: Path | None = typer.Option(None, "--socket", help="robotd or duck-sim Unix socket"),
    autonomous: bool = typer.Option(True, "--autonomous/--manual"),
    hz: float = typer.Option(4.0, "--hz", help="Decision loop frequency"),
) -> None:
    """Run the autonomous companion brain against a real MicroDuck or `duck-sim`."""
    from margot_duck.companion import run_robotd_companion_loop

    console.print(f"[bold green]Running Margot Companion loop[/bold green] ({hz:.1f} Hz, autonomous={autonomous})")
    run_robotd_companion_loop(socket_path=socket_path, autonomous=autonomous, hz=hz)


@companion_app.command("chat")
def companion_chat(
    message: str = typer.Argument(..., help="Utterance to send to Margot's companion director"),
) -> None:
    """Dry-run a natural-language command through Margot's companion brain."""
    from margot_duck.companion import (
        CompanionVitals,
        LLMDirector,
        PerceptionFrame,
        RuleBasedDirector,
    )
    from margot_duck.studio.hub_data import build_policy_catalog

    director = LLMDirector(fallback=RuleBasedDirector())
    avail = [p["name"] for p in build_policy_catalog() if p["group"] == "custom"]
    directive = director.decide_utterance(message, PerceptionFrame(), CompanionVitals(), avail)
    console.print_json(json.dumps(directive.to_dict()))


@companion_app.command("quack")
def companion_quack(
    style: Literal["happy", "curious", "alarm", "proud", "sleepy", "playful"] = typer.Argument(
        "happy", help="Quack vocalization style"
    ),
    out: Path = typer.Option(Path("renders/quack.wav"), "--out", "-o", help="Output 48 kHz WAV file"),
    seed: int = typer.Option(4145077059, "--seed", help="32-bit MicroDuck voice personality seed"),
    variant: int = typer.Option(0, "--variant"),
) -> None:
    """Synthesize an authentic Pollen Robotics MicroDuck droid quack WAV."""
    from margot_duck.companion.voice import PollenQuackSynth

    synth = PollenQuackSynth(seed=seed)
    saved = synth.write_wav(out, style=style, variant=variant)
    console.print(
        f"[green]Synthesized[/green] {saved} (style={style}, seed={seed}, "
        f"pitch={synth.personality.pitch_center_hz:.1f} Hz)"
    )


@companion_app.command("pull-detectors")
def companion_pull_detectors(
    out_dir: Path = typer.Option(Path("policies/detectors"), "--out", "-o"),
) -> None:
    """Download Pollen's official YOLO11n person and duck ONNX detectors from Hugging Face."""
    from margot_duck.companion.vision import pull_official_detectors

    paths = pull_official_detectors(out_dir)
    for key, path in paths.items():
        console.print(f"[green]Downloaded[/green] {key} -> {path}")


@companion_app.command("er2-point")
def companion_er2_point(
    image: Path = typer.Argument(..., help="Path to a JPEG or PNG camera frame"),
    prompt: str = typer.Option(..., "--prompt", "-p", help="Target object description to point at"),
    approach: bool = typer.Option(False, "--approach/--look-only", help="Compute safe approach twist as well as head look-at"),
    model: str = typer.Option("gemini-robotics-er-2-preview", "--model", help="Gemini Robotics ER 2 model ID"),
) -> None:
    """Run Gemini Robotics ER 2 spatial pointing on an image and print the clamped MicroDuck directive."""
    from margot_duck.companion.gemini_er import GeminiER2Director, GeminiER2Error
    from margot_duck.companion.state import PerceptionFrame

    if not image.exists():
        console.print(f"[red]Image not found:[/red] {image}")
        raise typer.Exit(code=1)
    mime = "image/png" if image.suffix.lower() == ".png" else "image/jpeg"
    director = GeminiER2Director(model=model)
    try:
        points, directive = director.point_and_direct(
            image.read_bytes(),
            prompt,
            PerceptionFrame(),
            approach=approach,
            mime_type=mime,
        )
    except GeminiER2Error as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print_json(
        json.dumps({"points": [p.to_dict() for p in points], "directive": directive.to_dict()})
    )


@app.command("eval-video")
def eval_video_cmd(
    target: Path = typer.Argument(..., help="Bundle directory, render directory, or rollout MP4/PNG"),
    task: str | None = typer.Option(None, "--task", "-t", help="Explicit task description for visual QA"),
    model: str = typer.Option("gemini-robotics-er-2-preview", "--model", help="Gemini Robotics ER 2 model ID"),
    save: bool = typer.Option(False, "--save", help="Write video_qa_report.json beside the rollout"),
) -> None:
    """Run Gemini Robotics ER 2 automated rollout video QA and combine with BAM M6 eval_report.json."""
    from margot_duck.companion.gemini_er import GeminiER2Error
    from margot_duck.deployment.video_judge import judge_rollout_video

    try:
        report = judge_rollout_video(
            target,
            task_description=task,
            model=model,
            save_report=save,
        )
    except (FileNotFoundError, GeminiER2Error) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    color = {"PASS": "green", "WARN": "yellow", "FAIL": "red"}[report.combined_verdict]
    console.print(
        f"[bold {color}]Combined Verdict: {report.combined_verdict}[/bold {color}] "
        f"(visual={report.visual_verdict}, physics={report.physics_verdict or 'N/A'}, "
        f"progress={report.progress_level}, completion_s={report.completion_time_seconds}, "
        f"reward_hacking={report.reward_hacking_suspected})"
    )
    console.print(report.summary)
    if report.combined_verdict == "FAIL":
        raise typer.Exit(code=1)


@app.command("record-rlds")
def record_rlds_cmd(
    policy: Path = typer.Argument(..., help="Path to 61D->14D .onnx policy or bundle directory"),
    out: Path = typer.Option(Path("datasets/rlds"), "--out", "-o", help="Output RLDS dataset directory"),
    episodes: int = typer.Option(1, "--episodes", "-n", help="Number of episodes to record"),
    duration: float = typer.Option(3.0, "--duration", "-d", help="Episode duration in seconds"),
    instruction: str = typer.Option(
        "walk forward smoothly", "--instruction", "-i", help="Language instruction stored on every step"
    ),
    vx: float = typer.Option(0.20, "--vx", help="Commanded forward velocity (m/s)"),
    vy: float = typer.Option(0.0, "--vy", help="Commanded lateral velocity (m/s)"),
    vyaw: float = typer.Option(0.0, "--vyaw", help="Commanded yaw rate (rad/s)"),
    backlash: bool = typer.Option(True, "--backlash/--no-backlash", help="Enable +/-1 deg gear backlash"),
    rgb: bool = typer.Option(False, "--rgb/--no-rgb", help="Also render offscreen RGB frames into RLDS"),
    seed: int = typer.Option(42, "--seed", help="Initial episode RNG seed"),
) -> None:
    """Record 50 Hz MuJoCo BAM M6 rollouts into an Open X-Embodiment / RLDS dataset."""
    from margot_duck.data.rlds_logger import record_policy_rlds, validate_rlds_episode

    saved = record_policy_rlds(
        policy,
        out,
        episodes=episodes,
        duration_s=duration,
        instruction=instruction,
        twist_cmd=(vx, vy, vyaw),
        backlash=backlash,
        render_rgb=rgb,
        seed=seed,
    )
    for ep_path in saved:
        issues = validate_rlds_episode(ep_path)
        status = "[green]VALID[/green]" if not issues else f"[red]INVALID ({'; '.join(issues)})[/red]"
        console.print(f"Recorded {ep_path} | {status}")
    console.print(f"[cyan]Dataset manifest[/cyan] -> {out / 'dataset_info.json'}")


@app.command("publish-fleet")
def publish_fleet_cmd(
    hf_user: str = typer.Option("radfordben", "--hf-user", help="Hugging Face username or org"),
    push: bool = typer.Option(False, "--push", help="Push validated repos to Hugging Face (requires HF_TOKEN)"),
    public: bool = typer.Option(True, "--public/--private", help="Create public repos for Policy Playground / Arena"),
) -> None:
    """Validate and optionally publish all passing 61D->14D MicroDuck bundles to Hugging Face Hub."""
    from margot_duck.deployment.fleet_publish import publish_fleet

    rep = publish_fleet(hf_user=hf_user, push=push, public=public)
    t = Table(title=f"MicroDuck Fleet Publish ({'LIVE PUSH' if push else 'DRY RUN'})")
    t.add_column("Bundle")
    t.add_column("HF Repo")
    t.add_column("Kind / Encoding")
    t.add_column("Ready")
    t.add_column("Status")
    for p in rep.plans:
        status = p.hub_url if p.pushed else ("ready for --push" if p.ready else "; ".join(p.issues))
        t.add_row(
            p.name,
            p.repo_id,
            f"{p.kind}/{p.encoding}",
            "[green]YES[/green]" if p.ready else "[yellow]NO[/yellow]",
            status,
        )
    console.print(t)
    console.print(f"Ready: {rep.ready_count}/{rep.total_candidates} | Pushed: {rep.pushed_count}")


if __name__ == "__main__":
    app()
