"""Interactive 3D MicroDuck Web Studio (FastAPI + WebSocket + Three.js)."""

from margot_duck.studio.server import create_app, run_studio

__all__ = ["create_app", "run_studio"]
