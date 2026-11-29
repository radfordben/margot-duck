"""Tests for the safe robotd JSON-RPC Unix-socket client and velocity envelope guards."""

from __future__ import annotations

import json
import socket
import threading
from pathlib import Path

import pytest

from margot_duck.hardware.robotd_client import (
    RobotdClient,
    SafetyEnvelopeError,
    validate_velocity_envelope,
)


def test_velocity_envelope_guard() -> None:
    validate_velocity_envelope(0.3, -0.2, 0.8)
    with pytest.raises(SafetyEnvelopeError):
        validate_velocity_envelope(0.9, 0.0, 0.0)
    with pytest.raises(SafetyEnvelopeError):
        validate_velocity_envelope(0.0, -0.5, 0.0)
    with pytest.raises(SafetyEnvelopeError):
        validate_velocity_envelope(0.0, 0.0, 1.5)


def test_robotd_client_jsonrpc_over_unix_socket(tmp_path: Path) -> None:
    sock_path = tmp_path / "robotd.sock"
    received: list[dict] = []
    ready = threading.Event()

    def _mock_server() -> None:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
            srv.bind(str(sock_path))
            srv.listen(2)
            ready.set()
            for _ in range(2):
                conn, _ = srv.accept()
                with conn:
                    raw = conn.recv(4096).decode("utf-8").strip()
                    req = json.loads(raw)
                    received.append(req)
                    resp = {"jsonrpc": "2.0", "id": req["id"], "result": {"ok": True, "method": req["method"]}}
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

    t = threading.Thread(target=_mock_server, daemon=True)
    t.start()
    assert ready.wait(timeout=2.0)

    client = RobotdClient(socket_path=sock_path)
    h = client.health()
    assert h["ok"] is True
    assert h["method"] == "robot.health"

    w = client.set_velocity(vx=0.2, vy=0.0, vyaw=-0.3)
    assert w["method"] == "robot.setIntent"
    t.join(timeout=2.0)

    assert len(received) == 2
    assert received[1]["params"] == {"vx": 0.2, "vy": 0.0, "vyaw": -0.3}
