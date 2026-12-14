"""Tests for the FastAPI + WebSocket 3D MicroDuck Studio server."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from margot_duck.contract import get_robot_assets_dir
from margot_duck.studio.server import create_app

HAS_UPSTREAM = (get_robot_assets_dir() / "robot_walk.xml").exists()


def test_studio_static_and_metadata_endpoints() -> None:
    app = create_app()
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "MargotDuck Hub" in r_home.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["skills_registered"] >= 10

    r_skills = client.get("/api/skills")
    assert r_skills.status_code == 200
    names = {s["name"] for s in r_skills.json()}
    assert {"stand", "walk", "velstand", "bow", "one_leg", "recover"}.issubset(names)

    r_rewards = client.get("/api/rewards")
    assert r_rewards.status_code == 200
    assert len(r_rewards.json()) >= 20

    # Modular ES static assets & path traversal guard
    for asset in ("styles.css", "app.js", "js/api.js", "js/scene3d.js", "js/joystick.js", "js/charts.js", "js/palette.js"):
        r_asset = client.get(f"/static/{asset}")
        assert r_asset.status_code == 200, f"Missing static asset: {asset}"
    assert client.get("/static/../server.py").status_code == 404

    # Official MicroDuck Arena 5-seed scores & Hugging Face fleet plan
    r_arena = client.get("/api/arena/scores")
    assert r_arena.status_code == 200
    assert "results" in r_arena.json()

    r_fleet = client.get("/api/fleet/plan?hf_user=radfordben")
    assert r_fleet.status_code == 200
    fleet_data = r_fleet.json()
    assert fleet_data["hf_user"] == "radfordben"
    assert "bundles" in fleet_data and isinstance(fleet_data["bundles"], list)
    assert "publish-fleet" in fleet_data["push_command"]


@pytest.mark.upstream
@pytest.mark.skipif(not HAS_UPSTREAM, reason="Run ./scripts/setup.sh first")
def test_studio_live_sim_endpoints_and_websocket() -> None:
    app = create_app()
    client = TestClient(app)

    r_meshes = client.get("/api/scene/meshes")
    assert r_meshes.status_code == 200
    assert len(r_meshes.json()) > 5

    assert client.post("/api/command", json={"vx": 0.15, "vy": 0.0, "vyaw": 0.0}).status_code == 200
    assert client.post("/api/push", json={"dvx": 0.1, "dvy": 0.05}).status_code == 200
    assert client.post("/api/reset", json={"spawn_mode": "standing"}).status_code == 200

    with client.websocket_connect("/ws/sim") as ws:
        frame = ws.receive_json()
        assert "bodies" in frame and len(frame["bodies"]) > 5
        assert "joints" in frame and len(frame["joints"]) == 14
        assert "tof" in frame and len(frame["tof"]) == 8
