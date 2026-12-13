"""Safe JSON-RPC client for MicroDuck's `robotd` daemon (real hardware or `duck-sim`).

Talks over Unix domain sockets:
  - Real MicroDuck (over SSH or onboard): `/run/robotd.sock`
  - Official simulator (`scripts/duck-sim`): `~/.cache/duck-sim/duck.sock`

Safety invariants:
  1. Intents ONLY — never touches the Dynamixel bus directly (`robotd` owns safety clamps,
     fall->limp reflex, battery cutoff, and deadman timeout).
  2. Strict velocity-envelope validation (`vx` in ±0.4 m/s, `vy` in ±0.3 m/s, `vyaw` in ±1.0 rad/s)
     before transmitting, because `robotd` does not clamp out-of-distribution speeds.
  3. SSH policy deployment ALWAYS runs the local ONNX contract gate before copying to the duck
     and prints the exact one-command rollback (`sudo robotctl policy reset <slot>`).
"""

from __future__ import annotations

import json
import socket
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from margot_duck.contract import ANG_VEL_Z_RANGE, LIN_VEL_X_RANGE, LIN_VEL_Y_RANGE
from margot_duck.deployment.manifest import VALID_SLOTS, validate_onnx_policy

DEFAULT_ROBOTD_SOCK = Path("/run/robotd.sock")
DEFAULT_SIM_SOCK = Path.home() / ".cache" / "duck-sim" / "duck.sock"


class SafetyEnvelopeError(ValueError):
    """Raised when a commanded velocity exceeds MicroDuck's trained operating envelope."""


def validate_velocity_envelope(vx: float, vy: float, vyaw: float) -> None:
    if not (LIN_VEL_X_RANGE[0] <= vx <= LIN_VEL_X_RANGE[1]):
        raise SafetyEnvelopeError(
            f"vx={vx:+.3f} m/s outside safe envelope {LIN_VEL_X_RANGE}"
        )
    if not (LIN_VEL_Y_RANGE[0] <= vy <= LIN_VEL_Y_RANGE[1]):
        raise SafetyEnvelopeError(
            f"vy={vy:+.3f} m/s outside safe envelope {LIN_VEL_Y_RANGE}"
        )
    if not (ANG_VEL_Z_RANGE[0] <= vyaw <= ANG_VEL_Z_RANGE[1]):
        raise SafetyEnvelopeError(
            f"vyaw={vyaw:+.3f} rad/s outside safe envelope {ANG_VEL_Z_RANGE}"
        )


@dataclass
class DeployResult:
    remote_path: str
    slot: str
    loaded: bool
    rollback_cmd: str
    output: str


class RobotdClient:
    """Line-delimited JSON-RPC 2.0 client for MicroDuck's `robotd` Unix socket."""

    def __init__(self, socket_path: Path | None = None, timeout_s: float = 3.0) -> None:
        if socket_path is not None:
            self.socket_path = Path(socket_path)
        elif DEFAULT_ROBOTD_SOCK.exists():
            self.socket_path = DEFAULT_ROBOTD_SOCK
        else:
            self.socket_path = DEFAULT_SIM_SOCK
        self.timeout_s = float(timeout_s)
        self._req_id = 0

    def call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self._req_id += 1
        payload = {
            "jsonrpc": "2.0",
            "id": self._req_id,
            "method": method,
            "params": params or {},
        }
        wire = (json.dumps(payload) + "\n").encode("utf-8")

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout_s)
            sock.connect(str(self.socket_path))
            sock.sendall(wire)
            chunks: list[bytes] = []
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
                if b"\n" in chunk:
                    break

        raw = b"".join(chunks).decode("utf-8").strip()
        if not raw:
            raise RuntimeError(f"Empty response from robotd for method '{method}'")
        resp = json.loads(raw.splitlines()[0])
        if "error" in resp and resp["error"] is not None:
            raise RuntimeError(f"robotd RPC error for '{method}': {resp['error']}")
        return resp.get("result")

    def health(self) -> Any:
        return self.call("robot.health")

    def state(self) -> Any:
        return self.call("robot.state")

    def stand(self) -> Any:
        return self.call("robot.setMode", {"mode": "walk"})

    def set_velocity(self, vx: float = 0.0, vy: float = 0.0, vyaw: float = 0.0) -> Any:
        validate_velocity_envelope(vx, vy, vyaw)
        return self.call(
            "robot.setIntent",
            {"vx": float(vx), "vy": float(vy), "vyaw": float(vyaw)},
        )

    def set_head(
        self,
        neck_pitch: float = 0.0,
        head_pitch: float = 0.0,
        head_yaw: float = 0.0,
        head_roll: float = 0.0,
    ) -> Any:
        return self.call(
            "robot.setHead",
            {
                "neck_pitch": float(neck_pitch),
                "head_pitch": float(head_pitch),
                "head_yaw": float(head_yaw),
                "head_roll": float(head_roll),
            },
        )

    def trigger_skill(self, skill_name: str) -> Any:
        return self.call("robot.runSkill", {"name": skill_name})

    def do_skill(
        self,
        skill_name: str,
        *,
        command: tuple[float, float, float] | None = None,
        command_min: tuple[float, float, float] | None = None,
        command_max: tuple[float, float, float] | None = None,
    ) -> Any:
        """Invoke upstream `robot.do` (robotd 0.24.2+) with strict refusal outside declared bounds."""
        params: dict[str, Any] = {"name": str(skill_name)}
        if command is not None:
            if len(command) != 3:
                raise SafetyEnvelopeError(f"robot.do command must be 3 floats, got {command!r}")
            cmd = [float(command[0]), float(command[1]), float(command[2])]
            if command_min is None or command_max is None:
                raise SafetyEnvelopeError(
                    "robot.do refuses per-run command unless command_min and command_max bounds are declared"
                )
            axes = ("x", "y", "z")
            for idx, axis in enumerate(axes):
                lo = float(command_min[idx])
                hi = float(command_max[idx])
                if not (lo <= cmd[idx] <= hi):
                    raise SafetyEnvelopeError(
                        f"robot.do axis {axis}={cmd[idx]:+.3f} outside declared range [{lo:+.3f}, {hi:+.3f}]"
                    )
            params["command"] = cmd
        return self.call("robot.do", params)

    def policy_list(self) -> Any:
        return self.call("policy.list")

    def policy_load(self, slot: str, source: str) -> Any:
        if slot not in VALID_SLOTS:
            raise ValueError(f"Invalid slot {slot!r}; choose from {VALID_SLOTS}")
        return self.call("policy.load", {"slot": slot, "source": str(source)})

    def policy_add(
        self,
        name: str,
        source: str,
        *,
        command: tuple[float, float, float] | None = None,
        command_min: tuple[float, float, float] | None = None,
        command_max: tuple[float, float, float] | None = None,
    ) -> Any:
        params: dict[str, Any] = {"name": str(name), "source": str(source)}
        if command is not None:
            params["command"] = [float(c) for c in command]
        if command_min is not None:
            params["command_min"] = [float(c) for c in command_min]
        if command_max is not None:
            params["command_max"] = [float(c) for c in command_max]
        return self.call("policy.add", params)

    def policy_reset(self, slot: str | None = None) -> Any:
        params: dict[str, Any] = {}
        if slot is not None:
            if slot not in VALID_SLOTS:
                raise ValueError(f"Invalid slot {slot!r}; choose from {VALID_SLOTS}")
            params["slot"] = slot
        return self.call("policy.reset", params)

    def policy_check(self) -> Any:
        return self.call("policy.check")

    def fetch_camera_frame(
        self,
        snapshot_url: str = "http://127.0.0.1:8080/snapshot.jpg",
        timeout_s: float = 2.0,
    ) -> bytes:
        """Fetch a single camera frame from MicroDuck's `mediad` HTTP console."""
        import urllib.request

        with urllib.request.urlopen(snapshot_url, timeout=timeout_s) as resp:  # noqa: S310
            return bytes(resp.read())

    def stop(self) -> Any:
        return self.call("robot.setIntent", {"vx": 0.0, "vy": 0.0, "vyaw": 0.0})


class SSHTunnel:
    """Forwards a remote MicroDuck `/run/robotd.sock` and `mediad :8080` over `ssh -N -L`."""

    def __init__(
        self,
        host: str,
        *,
        user: str = "microduck",
        remote_sock: str = "/run/robotd.sock",
        local_sock: Path | None = None,
        local_media_port: int = 18080,
        remote_media_port: int = 8080,
    ) -> None:
        import tempfile

        self.host = host
        self.user = user
        self.remote_sock = remote_sock
        self.local_media_port = int(local_media_port)
        self.remote_media_port = int(remote_media_port)
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        if local_sock is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="margot_ssh_")
            self.local_sock = Path(self._tmp_dir.name) / "robotd.sock"
        else:
            self.local_sock = Path(local_sock)
        self._proc: subprocess.Popen[str] | None = None

    @property
    def media_url(self) -> str:
        return f"http://127.0.0.1:{self.local_media_port}/snapshot.jpg"

    def start(self, wait_s: float = 4.0) -> Path:
        import time

        if self.local_sock.exists():
            self.local_sock.unlink()
        cmd = [
            "ssh",
            "-N",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "BatchMode=yes",
            "-L",
            f"{self.local_sock}:{self.remote_sock}",
            "-L",
            f"127.0.0.1:{self.local_media_port}:127.0.0.1:{self.remote_media_port}",
            f"{self.user}@{self.host}",
        ]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if self.local_sock.exists():
                return self.local_sock
            if self._proc.poll() is not None:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"SSH tunnel to {self.user}@{self.host} failed: {err.strip()}")
            time.sleep(0.05)
        raise TimeoutError(f"Timed out waiting for SSH forwarded socket {self.local_sock}")

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def __enter__(self) -> SSHTunnel:
        self.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def deploy_policy_ssh(
    onnx_path: Path,
    host: str,
    *,
    slot: str = "walk",
    user: str = "microduck",
    dry_run: bool = False,
) -> DeployResult:
    """Validate an ONNX policy locally, copy via scp, and load into a real MicroDuck slot."""
    if slot not in VALID_SLOTS:
        raise ValueError(f"Invalid slot {slot!r}; choose from {VALID_SLOTS}")

    check = validate_onnx_policy(Path(onnx_path))
    if not check.passed:
        raise ValueError(f"Refusing to deploy invalid ONNX: {'; '.join(check.errors)}")

    remote_path = f"/home/{user}/{Path(onnx_path).name}"
    rollback_cmd = f"ssh {user}@{host} 'sudo robotctl policy reset {slot}'"

    if dry_run:
        return DeployResult(
            remote_path=remote_path,
            slot=slot,
            loaded=False,
            rollback_cmd=rollback_cmd,
            output=(
                f"[DRY RUN] Would run:\n"
                f"  scp {onnx_path} {user}@{host}:{remote_path}\n"
                f"  ssh {user}@{host} 'sudo robotctl policy load {slot} {remote_path} && robotctl health'"
            ),
        )

    subprocess.run(
        ["scp", str(onnx_path), f"{user}@{host}:{remote_path}"],
        check=True,
        capture_output=True,
        text=True,
    )
    proc = subprocess.run(
        [
            "ssh",
            f"{user}@{host}",
            f"sudo robotctl policy load {slot} {remote_path} && robotctl health",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return DeployResult(
        remote_path=remote_path,
        slot=slot,
        loaded=True,
        rollback_cmd=rollback_cmd,
        output=proc.stdout.strip(),
    )
