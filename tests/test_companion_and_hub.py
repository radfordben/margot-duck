"""Tests for the Autonomous Companion brain, vitals, dispatcher, and MargotDuck Hub API."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from margot_duck.companion import (
    CompanionAgent,
    CompanionVitals,
    PerceptionFrame,
    RuleBasedDirector,
    clamp_twist,
)
from margot_duck.contract import (
    ANG_VEL_Z_RANGE,
    LIN_VEL_X_RANGE,
    LIN_VEL_Y_RANGE,
    get_robot_assets_dir,
)
from margot_duck.studio.server import create_app

HAS_UPSTREAM = (get_robot_assets_dir() / "robot_walk.xml").exists()


class _FakeDispatcher:
    def __init__(self) -> None:
        self.emotions: list[str] = []
        self.twists: list[tuple[float, float, float]] = []
        self.heads: list[tuple[float, float, float, float]] = []
        self.tricks: list[str] = []
        self.returned_s0: int = 0

    def available_tricks(self) -> list[str]:
        return [
            "s0-colab",
            "velstand-colab",
            "roulade-colab",
            "kick-right-colab",
            "sit-stand-colab",
            "one-leg-colab",
            "hop-colab",
            "sprint-colab",
        ]

    def set_emotion(self, emotion: str) -> None:
        self.emotions.append(emotion)

    def set_twist(self, vx: float, vy: float, vyaw: float) -> None:
        self.twists.append((vx, vy, vyaw))

    def set_head(self, head: tuple[float, float, float, float]) -> None:
        self.heads.append(head)

    def activate_trick(self, bundle_name: str) -> bool:
        self.tricks.append(bundle_name)
        return True

    def return_to_s0(self) -> None:
        self.returned_s0 += 1


def test_companion_velocity_clamp_and_tof_perception() -> None:
    vx, vy, vyaw = clamp_twist(9.9, -9.9, 5.0)
    assert LIN_VEL_X_RANGE[0] <= vx <= LIN_VEL_X_RANGE[1]
    assert LIN_VEL_Y_RANGE[0] <= vy <= LIN_VEL_Y_RANGE[1]
    assert ANG_VEL_Z_RANGE[0] <= vyaw <= ANG_VEL_Z_RANGE[1]

    # Obstacle dead-ahead on the right -> should pick left clear_side
    tof = np.full((8, 8), 2.5, dtype=np.float32)
    tof[2:6, 3:7] = 0.22
    perc = PerceptionFrame.from_sim_telemetry(
        sim_time=1.0,
        trunk_z=0.145,
        tilt_deg=2.0,
        lin_vel_body=(0.0, 0.0, 0.0),
        duck_pos_xy=(0.0, 0.0),
        duck_yaw_rad=0.0,
        tof_grid=tof,
        target_xy=(1.0, 1.0),
    )
    assert perc.nearest_obstacle_m == pytest.approx(0.22, abs=1e-3)
    assert perc.clear_side == "left"
    assert perc.target_distance_m == pytest.approx(np.hypot(1.0, 1.0), abs=1e-2)
    assert perc.target_bearing_rad == pytest.approx(np.pi / 4.0, abs=1e-2)
    assert not perc.fallen


def test_companion_director_reflex_avoidance_and_chat() -> None:
    director = RuleBasedDirector(seed=7)
    vitals = CompanionVitals(autonomous_enabled=True)

    # Fall reflex triggers recovery + alarm quack
    fallen_p = PerceptionFrame(sim_time=2.0, trunk_z=0.05, tilt_deg=65.0, fallen=True)
    d_fall = director.decide_autonomous(fallen_p, vitals)
    assert d_fall.source == "reflex"
    assert d_fall.goal == "recover"
    assert d_fall.quack == "alarm"

    # Obstacle avoidance turns toward clear side with zero forward speed
    obs_p = PerceptionFrame(sim_time=3.0, nearest_obstacle_m=0.25, clear_side="right")
    d_obs = director.decide_autonomous(obs_p, vitals)
    assert d_obs.goal == "avoid_obstacle"
    assert d_obs.twist is not None and d_obs.twist[0] == 0.0 and d_obs.twist[2] < 0.0

    # Natural-language trick + emotion matching
    avail = ["s0-colab", "roulade-colab", "kick-right-colab", "one-leg-colab"]
    d_trick = director.decide_utterance("Please do a somersault!", PerceptionFrame(), vitals, avail)
    assert d_trick.trick == "roulade-colab"
    assert d_trick.quack == "playful"

    d_emo = director.decide_utterance("Be curious for me", PerceptionFrame(), vitals, avail)
    assert d_emo.emotion == "curious"


def test_companion_agent_trick_auto_return_to_s0() -> None:
    disp = _FakeDispatcher()
    agent = CompanionAgent(disp, director=RuleBasedDirector(seed=1), tick_interval_s=0.1)

    d = agent.handle_utterance("Kick the ball!", PerceptionFrame(sim_time=1.0))
    assert d.trick == "kick-right-colab"
    assert disp.tricks == ["kick-right-colab"]
    assert agent.state_dict()["active_trick"] == "kick-right-colab"

    # Advance sim past trick duration -> must auto-return to S0 student
    agent.tick(PerceptionFrame(sim_time=7.0))
    assert disp.returned_s0 == 1
    assert agent.state_dict()["active_trick"] is None
    assert agent.vitals.tricks_performed == 1


def test_hub_static_catalog_runs_and_hardware_endpoints() -> None:
    app = create_app()
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    ov = client.get("/api/hub/overview")
    assert ov.status_code == 200
    ov_data = ov.json()
    assert ov_data["custom_policies"] >= 6
    assert ov_data["s0_emotions"] == 21

    cat = client.get("/api/policies/catalog").json()
    names = {c["name"] for c in cat}
    assert "s0-colab" in names
    assert "velstand-colab" in names

    runs = client.get("/api/runs/all").json()
    assert len(runs) >= 6

    cmd_resp = client.post(
        "/api/training/command",
        json={"skill": "one_leg", "gpu": "L4", "num_envs": 2048, "iterations": 500, "target": "colab_warp"},
    )
    assert cmd_resp.status_code == 200
    assert "MARGOT_SKILL=one_leg" in cmd_resp.json()["command"]

    hw = client.get("/api/hardware/status").json()
    assert hw["custom_bundles_ready"] >= 6
    assert hw["s0_ready"] is True

    # Dry-run hardware validator on committed velstand-colab ONNX
    vel = next(c for c in cat if c["name"] == "velstand-colab")
    dry = client.post(
        "/api/hardware/dry-deploy",
        json={"onnx_path": vel["onnx_path"], "host": "microduck.local", "slot": "walk"},
    )
    assert dry.status_code == 200
    assert "robotctl policy load walk" in dry.json()["output"]

    # Fleet rehearsal endpoint (bundle validation + ephemeral robotd socket RPC)
    reh = client.post(
        "/api/hardware/rehearse",
        json={"host": "microduck.local", "hf_user": "radfordben"},
    )
    assert reh.status_code == 200
    reh_data = reh.json()
    assert reh_data["socket_rehearsal"]["passed"] is True
    assert "velstand-colab" in reh_data["passing_bundles"]


def test_llm_director_runtime_config_and_new_trick_patterns() -> None:
    from margot_duck.companion.brain import LLMDirector

    d = LLMDirector(api_key="")
    assert d.enabled is False

    # Local OpenAI-compatible server (e.g., Ollama) enables without secret key
    cfg = d.configure(base_url="http://localhost:11434/v1", model="llama3.2", enabled=True)
    assert cfg["enabled"] is True
    assert cfg["is_local"] is True
    assert cfg["model"] == "llama3.2"
    assert "api_key" not in cfg

    # Cloud key sets has_api_key without ever exposing raw key
    cfg2 = d.configure(base_url="https://api.openai.com/v1", api_key="sk-test-secret", model="gpt-4o-mini")
    assert cfg2["enabled"] is True
    assert cfg2["has_api_key"] is True
    assert "sk-test-secret" not in str(cfg2)

    # Disconnecting clears key and falls back to offline RuleBasedDirector
    cfg3 = d.configure(enabled=False)
    assert cfg3["enabled"] is False
    assert cfg3["has_api_key"] is False

    # Bow, nod-dance, spin, waddle-dance, sneak, and kick-left patterns route cleanly when available
    p = PerceptionFrame(sim_time=1.0)
    v = CompanionVitals()
    tricks = [
        "bow-colab",
        "nod-dance-colab",
        "spin-colab",
        "waddle-dance-colab",
        "sneak-colab",
        "kick-left-colab",
        "kick-right-colab",
    ]
    assert d.decide_utterance("Take a polite bow!", p, v, tricks).trick == "bow-colab"
    assert d.decide_utterance("Do a nod dance!", p, v, tricks).trick == "nod-dance-colab"
    assert d.decide_utterance("Spin 360!", p, v, tricks).trick == "spin-colab"
    assert d.decide_utterance("Do a waddle dance!", p, v, tricks).trick == "waddle-dance-colab"
    assert d.decide_utterance("Sneak forward!", p, v, tricks).trick == "sneak-colab"
    assert d.decide_utterance("Kick left!", p, v, tricks).trick == "kick-left-colab"
    assert d.decide_utterance("Kick the ball!", p, v, tricks).trick == "kick-right-colab"


def test_learned_tof_navigator_and_director_routing() -> None:
    import numpy as np

    from margot_duck.companion.brain import RuleBasedDirector
    from margot_duck.companion.tof_nav import DEFAULT_TOF_NAV_ONNX, LearnedToFNavigator

    assert DEFAULT_TOF_NAV_ONNX.exists(), "Expected trained policies/custom/tof-nav-colab/tof_nav.onnx"
    nav = LearnedToFNavigator(DEFAULT_TOF_NAV_ONNX)

    # Clear corridor on flat floor (rows 6-7 hit solid floor at 0.88 m / 0.66 m)
    tof_clear = np.full((8, 8), 3.5, dtype=np.float32)
    tof_clear[6, :] = 0.88
    tof_clear[7, :] = 0.66
    p_clear = PerceptionFrame.from_sim_telemetry(
        sim_time=1.0,
        trunk_z=0.12,
        tilt_deg=1.0,
        lin_vel_body=(0.0, 0.0, 0.0),
        duck_pos_xy=(0.0, 0.0),
        duck_yaw_rad=0.0,
        tof_grid=tof_clear,
        target_xy=(2.0, 0.0),
    )
    assert p_clear.tof_flat is not None and len(p_clear.tof_flat) == 64
    twist = nav.compute_twist(p_clear)
    assert all(np.isfinite(twist))
    assert -0.45 <= twist[0] <= 0.45
    assert -0.35 <= twist[1] <= 0.35
    assert -1.2 <= twist[2] <= 1.2

    director = RuleBasedDirector(use_learned_tof_nav=True)
    assert director.has_learned_tof_nav is True
    directive = director.decide_autonomous(p_clear, CompanionVitals())
    assert directive.goal in ("follow_target", "avoid_obstacle")
    assert "Learned ToF nav" in directive.reason
    assert directive.twist is not None


@pytest.mark.upstream
@pytest.mark.skipif(not HAS_UPSTREAM, reason="Run ./scripts/setup.sh first")
def test_hub_live_companion_integration_with_sim() -> None:
    app = create_app()
    client = TestClient(app)

    r_chat = client.post("/api/companion/chat", json={"message": "Be happy and wag!"})
    assert r_chat.status_code == 200
    assert r_chat.json()["directive"]["emotion"] == "happy"

    r_llm = client.post(
        "/api/companion/llm",
        json={"base_url": "http://localhost:11434/v1", "model": "qwen2.5", "enabled": True},
    )
    assert r_llm.status_code == 200
    assert r_llm.json()["llm_enabled"] is True
    r_llm_off = client.post("/api/companion/llm", json={"enabled": False})
    assert r_llm_off.status_code == 200
    assert r_llm_off.json()["llm_enabled"] is False

    r_int = client.post("/api/companion/interact", json={"kind": "treat"})
    assert r_int.status_code == 200
    assert r_int.json()["state"]["vitals"]["interactions_count"] >= 2

    r_wp = client.post("/api/companion/target", json={"x": 0.8, "y": -0.3})
    assert r_wp.status_code == 200
    assert r_wp.json()["target_xy"] == [0.8, -0.3]

    r_pause = client.post("/api/sim/pause", json={"paused": True})
    assert r_pause.status_code == 200
    assert r_pause.json()["paused"] is True

    r_speed = client.post("/api/sim/speed", json={"speed": 0.5})
    assert r_speed.status_code == 200
    assert r_speed.json()["speed"] == pytest.approx(0.5)

    r_step = client.post("/api/sim/step")
    assert r_step.status_code == 200

    r_cols = client.get("/api/scene/collisions")
    assert r_cols.status_code == 200
    assert len(r_cols.json()) > 0

    with client.websocket_connect("/ws/sim") as ws:
        frame = ws.receive_json()
        mv = frame["mujoco_vis"]
        assert "contacts" in mv and "com" in mv and "joint_axes" in mv
        assert len(mv["com"]) == 3
        assert len(mv["joint_axes"]) == 14

    r_snap = client.get("/api/sim/mujoco_frame.jpg?width=320&height=200&contacts=true&forces=true&com=true")
    assert r_snap.status_code in (200, 503)
    if r_snap.status_code == 200:
        assert r_snap.headers["content-type"] == "image/jpeg"
        assert len(r_snap.content) > 2000
