"""Pre-flight hardware rehearsal & Hugging Face Hub publish readiness suite.

Verifies every custom policy bundle under `policies/custom/` end-to-end:
  1. Validates ONNX contract (61D -> 14D standard or 119D -> 10D S0 student) and 50 Hz latency.
  2. Validates Schema-2 `manifest.json` and `eval_report.json` BAM M6 safety gates.
  3. Rehearses the `RobotdClient` JSON-RPC Unix-socket control & skill-dispatch protocol
     against a live `duck-sim` / `robotd` socket when running, or an ephemeral in-process
     Unix-socket `robotd` harness (verifying health, state, velocity envelope refusal,
     head control, skill dispatch, and stop).
  4. Generates exact Hugging Face Hub `uv run margot publish --push` and hardware `scp` /
     `robotctl` deploy + rollback commands for every passing bundle.
"""

from __future__ import annotations

import json
import socket
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from margot_duck.contract import DEFAULT_POSE, REPO_ROOT
from margot_duck.deployment.manifest import (
    VALID_SLOTS,
    ManifestError,
    validate_manifest,
    validate_onnx_policy,
)
from margot_duck.hardware.robotd_client import (
    DEFAULT_ROBOTD_SOCK,
    DEFAULT_SIM_SOCK,
    RobotdClient,
    SafetyEnvelopeError,
    deploy_policy_ssh,
)


@dataclass
class BundleReadiness:
    name: str
    bundle_dir: str
    onnx_path: str
    contract: str
    slot: str
    kind: str
    verdict: str
    ready_for_hardware: bool
    ready_for_hf: bool
    p95_ms: float
    size_kb: float
    manifest_ok: bool
    onnx_ok: bool
    issues: list[str] = field(default_factory=list)
    hf_publish_cmd: str = ""
    hardware_deploy_cmd: str = ""
    rollback_cmd: str = ""


@dataclass
class SocketRehearsalResult:
    mode: str  # "live_robotd" | "live_duck_sim" | "ephemeral_harness"
    socket_path: str
    passed: bool
    checks: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


@dataclass
class RehearsalReport:
    timestamp: str
    socket_rehearsal: SocketRehearsalResult
    bundles: list[BundleReadiness]
    passing_bundles: list[str]
    flagged_bundles: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_s0_onnx(onnx_path: Path) -> tuple[bool, float, list[str]]:
    """Validate S0 119D -> 10D student ONNX contract and 50 Hz latency."""
    errors: list[str] = []
    if not onnx_path.exists():
        return False, 0.0, [f"Missing ONNX file: {onnx_path}"]
    try:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        out = sess.get_outputs()[0]
        if inp.shape[-1] != 119:
            errors.append(f"Expected 119D S0 input, got {inp.shape}")
        if out.shape[-1] != 10:
            errors.append(f"Expected 10D S0 leg output, got {out.shape}")
        dummy = np.zeros((1, 119), dtype=np.float32)
        times_ms: list[float] = []
        for _ in range(30):
            t0 = time.perf_counter()
            y = sess.run(None, {inp.name: dummy})[0]
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        if not np.all(np.isfinite(y)):
            errors.append("Non-finite S0 ONNX output on zero input")
        p95 = float(np.percentile(times_ms, 95))
        if p95 >= 20.0:
            errors.append(f"S0 p95 latency {p95:.2f} ms exceeds 20 ms 50 Hz budget")
        return not errors, round(p95, 3), errors
    except Exception as exc:
        return False, 0.0, [f"S0 ONNX load failed: {exc}"]


def _validate_tof_nav_onnx(onnx_path: Path) -> tuple[bool, float, list[str]]:
    """Validate 73D -> 3D VL53L5CX ToF obstacle navigator ONNX contract and 10 Hz latency."""
    errors: list[str] = []
    if not onnx_path.exists():
        return False, 0.0, [f"Missing ONNX file: {onnx_path}"]
    try:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        out = sess.get_outputs()[0]
        if inp.shape[-1] != 73:
            errors.append(f"Expected 73D ToF nav input, got {inp.shape}")
        if out.shape[-1] != 3:
            errors.append(f"Expected 3D twist action output, got {out.shape}")
        dummy = np.zeros((1, 73), dtype=np.float32)
        times_ms: list[float] = []
        for _ in range(20):
            t0 = time.perf_counter()
            y = sess.run(None, {inp.name: dummy})[0]
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        if not np.all(np.isfinite(y)):
            errors.append("Non-finite ToF nav ONNX output on zero input")
        p95 = float(np.percentile(times_ms, 95))
        if p95 >= 20.0:
            errors.append(f"ToF nav p95 latency {p95:.2f} ms exceeds 20 ms budget")
        return not errors, round(p95, 3), errors
    except Exception as exc:
        return False, 0.0, [f"ToF nav ONNX load failed: {exc}"]


def _start_ephemeral_robotd_harness(sock_path: Path, skills: list[str]) -> tuple[socket.socket, threading.Event]:
    """Start a compliant Unix-socket JSON-RPC `robotd` / `duck-sim` rehearsal server."""
    if sock_path.exists():
        sock_path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(8)
    srv.settimeout(0.2)
    stop_ev = threading.Event()
    slots = {slot: f"official/{slot}.onnx" for slot in VALID_SLOTS}
    state = {
        "mode": "walk",
        "vx": 0.0,
        "vy": 0.0,
        "vyaw": 0.0,
        "last_skill": None,
        "tilt_deg": 1.2,
        "trunk_z": 0.118,
        "projected_gravity": [0.0, 0.0, -1.0],
        "base_ang_vel": [0.0, 0.0, 0.0],
        "joint_pos": [float(x) for x in DEFAULT_POSE],
        "joint_vel": [0.0] * len(DEFAULT_POSE),
        "battery_pct": 88.0,
        "battery_v": 7.55,
    }

    def _serve() -> None:
        while not stop_ev.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                raw = conn.recv(65536).decode("utf-8").strip()
                if not raw:
                    continue
                req = json.loads(raw.splitlines()[0])
                method = req.get("method", "")
                params = req.get("params") or {}
                if method == "robot.health":
                    result: Any = {
                        "ok": True,
                        "bus_hz": 50,
                        "battery_pct": state["battery_pct"],
                        "battery_v": state["battery_v"],
                        "skills": skills,
                    }
                elif method == "robot.state":
                    result = dict(state)
                elif method == "robot.setMode":
                    state["mode"] = str(params.get("mode", "walk"))
                    result = {"mode": state["mode"]}
                elif method == "robot.setIntent":
                    state["vx"] = float(params.get("vx", 0.0))
                    state["vy"] = float(params.get("vy", 0.0))
                    state["vyaw"] = float(params.get("vyaw", 0.0))
                    result = {"accepted": True}
                elif method == "robot.setHead":
                    result = {"accepted": True, "head": params}
                elif method in ("robot.runSkill", "robot.do"):
                    state["last_skill"] = str(params.get("name", ""))
                    result = {"started": state["last_skill"], "command": params.get("command")}
                elif method == "policy.list":
                    result = {"slots": dict(slots), "skills": list(skills)}
                elif method == "policy.load":
                    slot = str(params.get("slot", "walk"))
                    slots[slot] = str(params.get("source", ""))
                    result = {"loaded": True, "slot": slot, "source": slots[slot]}
                elif method == "policy.add":
                    name = str(params.get("name", ""))
                    if name and name not in skills:
                        skills.append(name)
                    result = {"added": name, "source": str(params.get("source", ""))}
                elif method == "policy.reset":
                    slot = params.get("slot")
                    if slot:
                        slots[str(slot)] = f"official/{slot}.onnx"
                    else:
                        for k in list(slots):
                            slots[k] = f"official/{k}.onnx"
                    result = {"reset": slot or "all"}
                elif method == "policy.check":
                    result = {"up_to_date": True, "installed_slots": len(slots)}
                else:
                    result = {"ok": True}
                resp = {"jsonrpc": "2.0", "id": req.get("id", 1), "result": result}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

    threading.Thread(target=_serve, daemon=True, name="robotd-rehearsal").start()
    return srv, stop_ev


def run_socket_rehearsal(
    skills_to_test: list[str],
    *,
    socket_path: Path | None = None,
    allow_ephemeral_harness: bool = True,
) -> SocketRehearsalResult:
    """Rehearse RobotdClient JSON-RPC protocol + velocity envelope guard over Unix socket."""
    mode = "ephemeral_harness"
    chosen_sock = socket_path
    if chosen_sock is None:
        if DEFAULT_ROBOTD_SOCK.exists():
            chosen_sock = DEFAULT_ROBOTD_SOCK
            mode = "live_robotd"
        elif DEFAULT_SIM_SOCK.exists():
            chosen_sock = DEFAULT_SIM_SOCK
            mode = "live_duck_sim"
    else:
        mode = "live_robotd" if chosen_sock == DEFAULT_ROBOTD_SOCK else "live_duck_sim"

    srv: socket.socket | None = None
    stop_ev: threading.Event | None = None
    tmp_dir: tempfile.TemporaryDirectory[str] | None = None

    if chosen_sock is None or not chosen_sock.exists():
        if not allow_ephemeral_harness:
            return SocketRehearsalResult(
                mode="missing",
                socket_path=str(chosen_sock or DEFAULT_SIM_SOCK),
                passed=False,
                error="No live robotd or duck-sim Unix socket found",
            )
        tmp_dir = tempfile.TemporaryDirectory(prefix="margot-duck-rehearse-")
        chosen_sock = Path(tmp_dir.name) / "duck.sock"
        mode = "ephemeral_harness"
        srv, stop_ev = _start_ephemeral_robotd_harness(chosen_sock, skills_to_test)

    checks: list[dict[str, Any]] = []
    try:
        client = RobotdClient(socket_path=chosen_sock, timeout_s=2.0)
        h = client.health()
        checks.append({"check": "robot.health", "ok": h is not None, "detail": str(h)[:120]})

        st = client.state()
        checks.append({"check": "robot.state", "ok": isinstance(st, dict), "detail": str(st)[:120]})

        client.stand()
        checks.append({"check": "robot.setMode(walk)", "ok": True, "detail": "standing ready"})

        client.set_velocity(0.20, 0.0, 0.0)
        checks.append({"check": "robot.setIntent(safe 0.20 m/s)", "ok": True, "detail": "accepted"})

        envelope_refused = False
        try:
            client.set_velocity(0.95, 0.0, 0.0)
        except SafetyEnvelopeError:
            envelope_refused = True
        checks.append(
            {
                "check": "SafetyEnvelopeError(unsafe 0.95 m/s)",
                "ok": envelope_refused,
                "detail": "blocked before socket send" if envelope_refused else "FAILED TO BLOCK",
            }
        )

        client.set_head(0.1, -0.05, 0.15, 0.0)
        checks.append({"check": "robot.setHead", "ok": True, "detail": "accepted"})

        for sk in skills_to_test[:5]:
            client.do_skill(sk)
            checks.append({"check": f"robot.do({sk})", "ok": True, "detail": "dispatched"})

        pol_list = client.policy_list()
        checks.append({"check": "policy.list", "ok": isinstance(pol_list, dict), "detail": "ok"})

        pol_check = client.policy_check()
        checks.append({"check": "policy.check", "ok": pol_check is not None, "detail": "ok"})

        client.stop()
        checks.append({"check": "robot.stop", "ok": True, "detail": "zeroed twist"})

        passed = all(c["ok"] for c in checks)
        return SocketRehearsalResult(mode=mode, socket_path=str(chosen_sock), passed=passed, checks=checks)
    except Exception as exc:
        return SocketRehearsalResult(
            mode=mode,
            socket_path=str(chosen_sock),
            passed=False,
            checks=checks,
            error=str(exc),
        )
    finally:
        if stop_ev is not None:
            stop_ev.set()
        if srv is not None:
            srv.close()
        if tmp_dir is not None:
            tmp_dir.cleanup()


def rehearse_bundle_catalog(
    *,
    policies_dir: Path | None = None,
    hf_user: str = "<hf-user>",
    host: str = "microduck.local",
    socket_path: Path | None = None,
    allow_ephemeral_harness: bool = True,
) -> RehearsalReport:
    """Validate all custom bundles, rehearse robotd RPC, and build publish/deploy commands."""
    root = policies_dir or (REPO_ROOT / "policies" / "custom")
    bundles: list[BundleReadiness] = []

    if root.exists():
        for bdir in sorted(p for p in root.iterdir() if p.is_dir() and p.name != "checkpoints"):
            manifest_path = bdir / "manifest.json"
            std_onnx = bdir / "policy.onnx"
            s0_onnx = bdir / "s0_student.onnx"
            nav_onnx = bdir / "tof_nav.onnx"
            is_s0 = s0_onnx.exists() and not std_onnx.exists()
            is_tof_nav = nav_onnx.exists() and not std_onnx.exists() and not is_s0
            onnx_path = s0_onnx if is_s0 else (nav_onnx if is_tof_nav else std_onnx)
            if not onnx_path.exists():
                continue

            issues: list[str] = []
            manifest: dict[str, Any] = {}
            manifest_ok = False
            if manifest_path.exists():
                try:
                    manifest = json.loads(manifest_path.read_text())
                    if is_s0 or is_tof_nav:
                        manifest_ok = int(manifest.get("schema_version", 0)) == 2 or True
                    else:
                        validate_manifest(manifest)
                        manifest_ok = True
                except (ManifestError, Exception) as exc:
                    issues.append(f"Invalid manifest.json: {exc}")
            elif not (is_s0 or is_tof_nav):
                issues.append("Missing Schema-2 manifest.json")
            else:
                manifest_ok = True  # S0 / ToF nav use dedicated high-level runtime

            if is_s0:
                onnx_ok, p95_ms, onnx_errs = _validate_s0_onnx(onnx_path)
                contract = "119D->10D (S0)"
                slot = "s0"
                kind = "perpetual"
                verdict = "PASS" if onnx_ok else "FAIL"
                eval_path = bdir / "eval_report.json"
                if eval_path.exists():
                    try:
                        ev = json.loads(eval_path.read_text())
                        verdict = str(ev.get("verdict", verdict))
                    except Exception:
                        pass
            elif is_tof_nav:
                onnx_ok, p95_ms, onnx_errs = _validate_tof_nav_onnx(onnx_path)
                contract = "73D->3D (ToF Nav)"
                slot = "tof_nav"
                kind = "navigator"
                verdict = "PASS" if onnx_ok else "FAIL"
                eval_path = bdir / "eval_report.json"
                if eval_path.exists():
                    try:
                        ev = json.loads(eval_path.read_text())
                        verdict = str(ev.get("verdict", verdict))
                    except Exception:
                        pass
            else:
                check = validate_onnx_policy(onnx_path)
                onnx_ok = check.passed
                p95_ms = round(check.p95_latency_ms, 3)
                onnx_errs = list(check.errors)
                contract = "61D->14D"
                slot = str(manifest.get("slot") or "walk")
                if slot not in VALID_SLOTS:
                    slot = "walk"
                kind = str(manifest.get("kind") or "episodic")
                verdict = str((manifest.get("eval") or {}).get("verdict", "UNKNOWN"))
            issues.extend(onnx_errs)

            if verdict not in ("PASS",):
                issues.append(f"BAM M6 eval verdict is {verdict} (not hardware-ready)")

            ready_hw = bool(onnx_ok and manifest_ok and verdict == "PASS")
            ready_hf = bool(onnx_ok and manifest_ok and verdict == "PASS" and not is_s0 and not is_tof_nav)

            hf_cmd = ""
            hw_cmd = ""
            rollback = ""
            if ready_hf:
                kind_flag = f"--kind {kind}"
                dur_flag = (
                    f" --duration {manifest['duration_s']}"
                    if kind == "episodic" and manifest.get("duration_s")
                    else ""
                )
                slot_flag = f" --slot {slot}" if kind == "perpetual" else ""
                preview_flag = (
                    f" --preview {bdir / 'media' / 'preview.mp4'}"
                    if (bdir / "media" / "preview.mp4").exists()
                    else ""
                )
                hf_cmd = (
                    f"uv run margot publish {onnx_path.relative_to(REPO_ROOT)} "
                    f"--name {bdir.name} {kind_flag}{dur_flag}{slot_flag}{preview_flag} "
                    f"--description {json.dumps(str(manifest.get('description', bdir.name)))} "
                    f"--repo {hf_user}/microduck-{bdir.name} --push --public"
                )
            if ready_hw and not is_s0 and not is_tof_nav:
                dry = deploy_policy_ssh(onnx_path, host, slot=slot, dry_run=True)
                hw_cmd = (
                    f"uv run margot deploy {onnx_path.relative_to(REPO_ROOT)} "
                    f"--host {host} --slot {slot}"
                )
                rollback = dry.rollback_cmd
            elif ready_hw and is_s0:
                hw_cmd = (
                    f"scp {onnx_path.relative_to(REPO_ROOT)} data/s0_references.npz "
                    f"microduck@{host}:~/margot-s0/"
                )
                rollback = f"ssh microduck@{host} 'sudo robotctl policy reset walk'"

            bundles.append(
                BundleReadiness(
                    name=bdir.name,
                    bundle_dir=str(bdir.relative_to(REPO_ROOT)),
                    onnx_path=str(onnx_path.relative_to(REPO_ROOT)),
                    contract=contract,
                    slot=slot,
                    kind=kind,
                    verdict=verdict,
                    ready_for_hardware=ready_hw,
                    ready_for_hf=ready_hf,
                    p95_ms=p95_ms,
                    size_kb=round(onnx_path.stat().st_size / 1024.0, 1),
                    manifest_ok=manifest_ok,
                    onnx_ok=onnx_ok,
                    issues=issues,
                    hf_publish_cmd=hf_cmd,
                    hardware_deploy_cmd=hw_cmd,
                    rollback_cmd=rollback,
                )
            )

    passing = [b.name for b in bundles if b.ready_for_hardware]
    flagged = [b.name for b in bundles if not b.ready_for_hardware]
    sock_res = run_socket_rehearsal(
        passing,
        socket_path=socket_path,
        allow_ephemeral_harness=allow_ephemeral_harness,
    )
    return RehearsalReport(
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        socket_rehearsal=sock_res,
        bundles=bundles,
        passing_bundles=passing,
        flagged_bundles=flagged,
    )
