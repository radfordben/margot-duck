"""Tests for upstream robotd 0.24.2 manifests, MargotDuck MCP server, VL53L5CX cliff guard, and Shadow ONNX."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pytest

from margot_duck.companion.brain import RuleBasedDirector
from margot_duck.companion.state import CompanionVitals, PerceptionFrame
from margot_duck.companion.tof_nav import (
    DEFAULT_TOF_NAV_ONNX,
    LearnedToFNavigator,
    detect_tof_cliff,
)
from margot_duck.contract import DEFAULT_POSE, REPO_ROOT
from margot_duck.deployment.manifest import (
    MODEL_API_FEEDFORWARD,
    MODEL_API_MOUTH,
    MOUTH_ACTION_DIM,
    MOUTH_OBS_DIM,
    ManifestError,
    build_manifest,
    validate_manifest,
)
from margot_duck.hardware.mcp_server import (
    MargotMCPServer,
    MCPSafetyGuard,
    MockDuckTransport,
    SafetyConfig,
    SimDuckTransport,
)
from margot_duck.hardware.rehearsal import _start_ephemeral_robotd_harness, rehearse_bundle_catalog
from margot_duck.hardware.robotd_client import RobotdClient, SafetyEnvelopeError
from margot_duck.hardware.shadow import run_shadow_check


def test_all_custom_61d_manifests_match_upstream_robotd_024_schema() -> None:
    root = REPO_ROOT / "policies" / "custom"
    checked = 0
    for bdir in sorted(p for p in root.iterdir() if p.is_dir() and p.name != "checkpoints"):
        if not (bdir / "policy.onnx").exists():
            continue
        manifest = json.loads((bdir / "manifest.json").read_text())
        validate_manifest(manifest)
        checked += 1
    assert checked >= 14

    sit = json.loads((root / "sit-stand-colab" / "manifest.json").read_text())
    assert sit["kind"] == "scripted"
    assert sit["command"]["encoding"] == "posture_flag"
    assert sit["ramp_s"] == 2.0
    assert sit["unwind_s"] == 1.0

    pick = json.loads((root / "ground-pick-colab" / "manifest.json").read_text())
    assert pick["kind"] == "episodic"
    assert pick["command"]["encoding"] == "phase"
    assert pick["command"]["period_s"] == 4.0
    assert pick["command"]["end_phase"] == 0.7


def test_upstream_024_manifest_mouth_family_and_encoding_refusals() -> None:
    # Valid 65/15 mouth-family manifest
    m = build_manifest(
        name="mouth-grasp",
        kind="episodic",
        duration_s=3.0,
        obs_len=MOUTH_OBS_DIM,
        action_len=MOUTH_ACTION_DIM,
        model_api=MODEL_API_MOUTH,
        mouth="policy",
        description="Grasping policy controlling the 15th mouth joint.",
    )
    validate_manifest(m)

    # Mixed 65/14 pair refused
    with pytest.raises(ManifestError):
        build_manifest(
            name="bad-pair",
            kind="episodic",
            duration_s=2.0,
            obs_len=MOUTH_OBS_DIM,
            action_len=14,
            model_api=MODEL_API_MOUTH,
            description="bad pair",
        )

    # mouth="policy" refused on 14-action network
    with pytest.raises(ManifestError):
        build_manifest(
            name="bad-mouth",
            kind="episodic",
            duration_s=2.0,
            mouth="policy",
            description="bad mouth",
        )

    # 65/15 requires model_api=3
    with pytest.raises(ManifestError):
        build_manifest(
            name="bad-api",
            kind="episodic",
            duration_s=2.0,
            obs_len=MOUTH_OBS_DIM,
            action_len=MOUTH_ACTION_DIM,
            model_api=MODEL_API_FEEDFORWARD,
            description="wrong api",
        )

    # Phase encoding requires period_s and end_phase
    with pytest.raises(ManifestError):
        build_manifest(
            name="bad-phase",
            kind="episodic",
            duration_s=2.0,
            encoding="phase",
            description="missing phase timing",
        )


def test_robotd_024_do_skill_bounds_and_policy_rpcs(tmp_path: Path) -> None:
    sock = tmp_path / "robotd.sock"
    srv, stop_ev = _start_ephemeral_robotd_harness(sock, ["spin-colab", "bow-colab"])
    try:
        client = RobotdClient(socket_path=sock, timeout_s=2.0)

        # Unparameterized robot.do works
        res = client.do_skill("spin-colab")
        assert res["started"] == "spin-colab"

        # Bounded command inside range works
        res2 = client.do_skill(
            "object-grasp",
            command=(0.10, 0.01, 0.0),
            command_min=(0.05, -0.05, 0.0),
            command_max=(0.15, 0.05, 0.0),
        )
        assert res2["command"] == [0.10, 0.01, 0.0]

        # Out-of-range command is REFUSED (never clamped)
        with pytest.raises(SafetyEnvelopeError, match="outside declared range"):
            client.do_skill(
                "object-grasp",
                command=(0.40, 0.0, 0.0),
                command_min=(0.05, -0.05, 0.0),
                command_max=(0.15, 0.05, 0.0),
            )

        # Command without declared bounds is REFUSED
        with pytest.raises(SafetyEnvelopeError, match="bounds"):
            client.do_skill("object-grasp", command=(0.10, 0.0, 0.0))

        # Policy channel RPCs
        pl = client.policy_list()
        assert "slots" in pl and "skills" in pl
        loaded = client.policy_load("walk", "radfordben/microduck-spin-colab")
        assert loaded["loaded"] is True
        assert client.policy_list()["slots"]["walk"] == "radfordben/microduck-spin-colab"
        client.policy_reset("walk")
        assert client.policy_list()["slots"]["walk"] == "official/walk.onnx"
        assert client.policy_check()["up_to_date"] is True
    finally:
        stop_ev.set()
        srv.close()


def test_tof_cliff_guard_halts_forward_motion() -> None:
    # Flat floor reading matching measured MuJoCo VL53L5CX (row 7 ~ 0.66 m)
    flat = np.full((8, 8), 4.0, dtype=np.float32)
    flat[5, :] = 1.44
    flat[6, :] = 0.88
    flat[7, :] = 0.66
    st_flat = detect_tof_cliff(flat)
    assert st_flat.cliff_detected is False
    assert st_flat.floor_range_m == pytest.approx(0.66, abs=0.02)

    # Table edge / stairwell drop on center + right, solid floor on left
    cliff_grid = flat.copy()
    cliff_grid[7, 2:8] = 2.65
    st_cliff = detect_tof_cliff(cliff_grid)
    assert st_cliff.cliff_detected is True
    assert st_cliff.drop_cells >= 4
    assert st_cliff.safe_turn_side == "left"

    # PerceptionFrame + RuleBasedDirector trigger avoid_cliff reflex with vx == 0
    perc = PerceptionFrame.from_sim_telemetry(
        sim_time=2.0,
        trunk_z=0.118,
        tilt_deg=1.5,
        lin_vel_body=(0.15, 0.0, 0.0),
        duck_pos_xy=(0.0, 0.0),
        duck_yaw_rad=0.0,
        tof_grid=cliff_grid,
        target_xy=(1.5, 0.0),
    )
    assert perc.cliff_detected is True
    director = RuleBasedDirector(use_learned_tof_nav=True)
    directive = director.decide_autonomous(perc, CompanionVitals())
    assert directive.goal == "avoid_cliff"
    assert directive.source == "reflex"
    assert directive.twist is not None
    assert directive.twist[0] == 0.0
    assert directive.twist[2] > 0.0  # steering left toward solid floor

    # LearnedToFNavigator also hard-stops vx on cliff
    if DEFAULT_TOF_NAV_ONNX.exists():
        nav = LearnedToFNavigator(DEFAULT_TOF_NAV_ONNX, cliff_guard=True)
        vx, vy, vyaw = nav.compute_twist(perc)
        assert vx == 0.0
        assert vy == 0.0
        assert vyaw > 0.0


def test_shadow_onnx_verifier_safe_and_blocking_cases() -> None:
    spin_onnx = REPO_ROOT / "policies" / "custom" / "spin-colab" / "policy.onnx"
    assert spin_onnx.exists()

    # Upright nominal state -> SAFE_TO_ENABLE with 0 write commands
    rep = run_shadow_check(
        spin_onnx,
        frames=20,
        state_provider=lambda _i: {
            "base_ang_vel": [0.0, 0.0, 0.0],
            "projected_gravity": [0.0, 0.0, -1.0],
            "joint_pos": DEFAULT_POSE.tolist(),
            "joint_vel": [0.0] * 14,
        },
    )
    assert rep.verdict == "SAFE_TO_ENABLE"
    assert rep.write_commands_sent == 0
    assert rep.frames_evaluated == 20
    assert rep.finite_ok and rep.gravity_upright_ok and rep.joint_range_ok and rep.latency_ok

    # Inverted IMU axis -> BLOCK
    rep_inv = run_shadow_check(
        spin_onnx,
        frames=10,
        state_provider=lambda _i: {
            "projected_gravity": [0.0, 0.0, 1.0],
            "joint_pos": DEFAULT_POSE.tolist(),
        },
    )
    assert rep_inv.verdict == "BLOCK"
    assert rep_inv.gravity_upright_ok is False

    # Out-of-range servo encoder -> BLOCK
    rep_joint = run_shadow_check(
        spin_onnx,
        frames=10,
        state_provider=lambda _i: {
            "projected_gravity": [0.0, 0.0, -1.0],
            "joint_pos": [5.0] * 14,
        },
    )
    assert rep_joint.verdict == "BLOCK"
    assert rep_joint.joint_range_ok is False


def test_mcp_server_protocol_tools_and_safety_interlocks() -> None:
    tr = MockDuckTransport(battery_pct=85.0)
    srv = MargotMCPServer(tr, safety=MCPSafetyGuard(SafetyConfig(min_command_interval_s=0.0)))

    # MCP handshake & tool discovery
    init = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None and init["result"]["serverInfo"]["name"] == "margot-duck-mcp"
    assert srv.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    tools_resp = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert tools_resp is not None
    tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert {
        "duck_health",
        "duck_monitor",
        "duck_camera",
        "duck_policy_list",
        "duck_policy_load",
        "duck_policy_reset",
        "duck_walk",
        "duck_behavior",
        "duck_do",
        "duck_shadow_check",
        "duck_cliff_status",
        "duck_stop",
    }.issubset(tool_names)

    # Read-only tools + camera PNG + shadow check
    cam = srv.call_tool("duck_camera", {"view": "follow"})
    assert cam["isError"] is False
    png_bytes = base64.b64decode(cam["content"][0]["data"])
    assert png_bytes.startswith(b"\x89PNG")

    shadow = srv.call_tool("duck_shadow_check", {"policy": "spin-colab", "frames": 15})
    assert shadow["isError"] is False
    assert json.loads(shadow["content"][0]["text"])["verdict"] == "SAFE_TO_ENABLE"

    # Safe walk + behavior + policy load/reset
    assert srv.call_tool("duck_walk", {"vx": 0.2, "duration_s": 0.5})["isError"] is False
    assert srv.call_tool("duck_behavior", {"name": "spin", "duration_s": 1.0})["isError"] is False
    assert srv.call_tool("duck_policy_load", {"slot": "walk", "source": "sneak-colab"})["isError"] is False
    assert srv.call_tool("duck_policy_reset", {"slot": "walk"})["isError"] is False

    # Safety 1: velocity cap refusal
    bad_vel = srv.call_tool("duck_walk", {"vx": 0.95})
    assert bad_vel["isError"] is True

    # Safety 2: cliff blocks forward vx > 0, allows in-place turn & stop
    tr.set_mock_cliff(True)
    assert srv.call_tool("duck_walk", {"vx": 0.15})["isError"] is True
    assert srv.call_tool("duck_walk", {"vx": 0.0, "vyaw": 0.5})["isError"] is False
    tr.set_mock_cliff(False)

    # Safety 3: fallen state blocks spin/walk, allows getup & stop
    tr.fallen = True
    assert srv.call_tool("duck_walk", {"vx": 0.10})["isError"] is True
    assert srv.call_tool("duck_behavior", {"name": "spin"})["isError"] is True
    assert srv.call_tool("duck_behavior", {"name": "getup"})["isError"] is False
    assert tr.fallen is False

    # Safety 4: low battery (<15%) blocks motion/policy swaps, NEVER blocks quack or duck_stop
    tr.battery_pct = 11.0
    assert srv.call_tool("duck_walk", {"vx": 0.10})["isError"] is True
    assert srv.call_tool("duck_policy_load", {"slot": "walk", "source": "spin-colab"})["isError"] is True
    assert srv.call_tool("duck_behavior", {"name": "quack"})["isError"] is False
    assert srv.call_tool("duck_stop")["isError"] is False

    # Safety 5: rate limit blocks rapid calls, NEVER blocks duck_stop
    tr.battery_pct = 90.0
    srv_rl = MargotMCPServer(tr, safety=MCPSafetyGuard(SafetyConfig(min_command_interval_s=60.0)))
    assert srv_rl.call_tool("duck_walk", {"vx": 0.10})["isError"] is False
    assert srv_rl.call_tool("duck_walk", {"vx": 0.10})["isError"] is True
    assert srv_rl.call_tool("duck_stop")["isError"] is False


@pytest.mark.upstream
def test_mcp_sim_transport_real_mujoco_and_rehearsal() -> None:
    tr = SimDuckTransport(backlash=True)
    try:
        srv = MargotMCPServer(tr, safety=MCPSafetyGuard(SafetyConfig(min_command_interval_s=0.0)))
        walk = srv.call_tool("duck_walk", {"vx": 0.15, "duration_s": 0.4})
        assert walk["isError"] is False
        beh = srv.call_tool("duck_behavior", {"name": "spin", "duration_s": 0.4})
        assert beh["isError"] is False
        cliff = json.loads(srv.call_tool("duck_cliff_status")["content"][0]["text"])
        assert cliff["cliff_detected"] is False
        shadow = json.loads(
            srv.call_tool("duck_shadow_check", {"policy": "waddle-dance-colab", "frames": 15})["content"][0]["text"]
        )
        assert shadow["verdict"] == "SAFE_TO_ENABLE"
        assert shadow["write_commands_sent"] == 0
        cam = srv.call_tool("duck_camera", {"view": "follow"})
        assert cam["isError"] is False
        assert base64.b64decode(cam["content"][0]["data"]).startswith(b"\x89PNG")
    finally:
        tr.close()

    rep = rehearse_bundle_catalog(hf_user="radfordben", allow_ephemeral_harness=True)
    assert rep.socket_rehearsal.passed is True
    assert len(rep.passing_bundles) == 15
