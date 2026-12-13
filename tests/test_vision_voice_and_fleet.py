"""Tests for Pollen voice synth, YOLO11n person/duck detector runner, and HF fleet publisher."""

from __future__ import annotations

import io
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from margot_duck.companion.brain import RuleBasedDirector
from margot_duck.companion.state import CompanionVitals, PerceptionFrame
from margot_duck.companion.vision import (
    DetectionBox,
    arbitrate_duck_over_person,
    decode_single_class_yolo,
    follow_twist_from_detection,
    letterbox_rgb,
)
from margot_duck.companion.voice import DEFAULT_VOICE_SEED, SAMPLE_RATE, PollenQuackSynth
from margot_duck.deployment.fleet_publish import publish_fleet
from margot_duck.studio.server import create_app


def test_pollen_quack_synth_deterministic_wav_for_all_styles() -> None:
    s1 = PollenQuackSynth(seed=DEFAULT_VOICE_SEED)
    s2 = PollenQuackSynth(seed=DEFAULT_VOICE_SEED)
    assert s1.personality.pitch_center_hz == pytest.approx(s2.personality.pitch_center_hz, abs=1e-9)

    for style in ("happy", "curious", "alarm", "proud", "sleepy", "playful"):
        wav_bytes = s1.synthesize_wav_bytes(style=style, variant=0)
        assert wav_bytes.startswith(b"RIFF")
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            assert w.getnchannels() == 1
            assert w.getsampwidth() == 2
            assert w.getframerate() == SAMPLE_RATE
            assert w.getnframes() > 2000


def test_pollen_quack_wav_hub_endpoint() -> None:
    app = create_app()
    client = TestClient(app)
    r = client.get("/api/companion/quack.wav?style=playful&variant=1")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("audio/wav")
    assert r.content.startswith(b"RIFF")


def test_pollen_vision_yolo_decode_duck_arbitration_and_follow_me() -> None:
    # Letterbox non-square RGB frame to (1, 3, 320, 320) float32 in [0, 1]
    img = np.full((240, 320, 3), 128, dtype=np.uint8)
    chw, scale, (px, py) = letterbox_rgb(img, 320)
    assert chw.shape == (1, 3, 320, 320)
    assert chw.dtype == np.float32
    assert scale == pytest.approx(1.0)
    assert px == 0.0 and py == 40.0

    # Synthetic [1, 5, 2100] YOLO11n output: two overlapping person boxes + one separate person
    raw = np.zeros((1, 5, 2100), dtype=np.float32)
    raw[0, :, 10] = [160.0, 160.0, 80.0, 100.0, 0.85]
    raw[0, :, 11] = [162.0, 158.0, 78.0, 98.0, 0.72]  # NMS duplicate
    raw[0, :, 20] = [60.0, 160.0, 40.0, 60.0, 0.62]
    persons = decode_single_class_yolo(raw, "person", conf_threshold=0.45)
    assert len(persons) == 2
    assert persons[0].score == pytest.approx(0.85, abs=1e-3)

    # Overlapping duck detection suppresses false person detection per Pollen model card
    duck = DetectionBox(label="duck", score=0.79, cx=0.50, cy=0.50, w=0.25, h=0.31)
    arb = arbitrate_duck_over_person(persons, [duck])
    labels = [b.label for b in arb]
    assert labels == ["duck", "person"]
    assert arb[0].label == "duck"

    # Follow-me twist steers left (+vyaw) when person is on left side of image (cx < 0.5)
    person_left = DetectionBox(label="person", score=0.90, cx=0.25, cy=0.50, w=0.15, h=0.20)
    twist, head = follow_twist_from_detection(person_left)
    assert twist[0] > 0.0
    assert twist[2] > 0.0
    assert head[2] > 0.0

    # RuleBasedDirector routes detected person -> follow_person and detected duck -> greet_duck
    director = RuleBasedDirector(use_learned_tof_nav=False)
    p_person = PerceptionFrame(detected_target=person_left.to_dict())
    d_person = director.decide_autonomous(p_person, CompanionVitals())
    assert d_person.goal == "follow_person"
    assert d_person.twist is not None and d_person.twist[2] > 0.0

    p_duck = PerceptionFrame(detected_target=duck.to_dict())
    d_duck = director.decide_autonomous(p_duck, CompanionVitals())
    assert d_duck.goal == "greet_duck"
    assert d_duck.quack == "playful"


def test_fleet_publish_dry_run_validates_all_13_ready_bundles() -> None:
    rep = publish_fleet(hf_user="radfordben", push=False, public=True)
    assert rep.dry_run is True
    assert rep.pushed_count == 0
    assert rep.ready_count == 13
    ready_names = {p.name for p in rep.plans if p.ready}
    assert {
        "velstand-colab",
        "sprint-colab",
        "sit-stand-colab",
        "ground-pick-colab",
        "kick-left-colab",
        "kick-right-colab",
        "spin-colab",
        "waddle-dance-colab",
        "sneak-colab",
        "hop-colab",
        "bow-colab",
        "nod-dance-colab",
        "one-leg-colab",
    }.issubset(ready_names)
    # Roulade FAIL must be excluded from ready set
    roulade = next(p for p in rep.plans if p.name == "roulade-colab")
    assert roulade.ready is False
