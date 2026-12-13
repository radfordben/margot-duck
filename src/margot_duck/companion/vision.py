"""Pollen Robotics official MicroDuck vision detector runner (person + duck YOLO11n ONNX/RKNN).

Matches the exact contract of:
  - `pollen-robotics/microduck-person-detector` (`person_detect.onnx`, 320x320 RGB -> [1, 5, 2100])
  - `pollen-robotics/microduck-duck-detector`   (`duck_detect.onnx`,   320x320 RGB -> [1, 5, 2100])

Implements Pollen's recommended duck-over-person arbitration: because COCO YOLO11n
occasionally labels distant MicroDucks as `person` (score 0.35-0.66), overlapping
or simultaneous duck detections take precedence over person boxes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort
from PIL import Image

from margot_duck.companion.state import clamp_twist

DETECTOR_IMG_SIZE = 320
PERSON_HF_REPO = "pollen-robotics/microduck-person-detector"
DUCK_HF_REPO = "pollen-robotics/microduck-duck-detector"

DetectionLabel = Literal["person", "duck"]


@dataclass(frozen=True)
class DetectionBox:
    """Single 2D bounding box in normalized [0, 1] image coordinates."""

    label: DetectionLabel
    score: float
    cx: float
    cy: float
    w: float
    h: float

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    @property
    def x1(self) -> float:
        return self.cx - 0.5 * self.w

    @property
    def y1(self) -> float:
        return self.cy - 0.5 * self.h

    @property
    def x2(self) -> float:
        return self.cx + 0.5 * self.w

    @property
    def y2(self) -> float:
        return self.cy + 0.5 * self.h

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def box_iou(a: DetectionBox, b: DetectionBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / max(union, 1e-9)


def letterbox_rgb(image: np.ndarray, size: int = DETECTOR_IMG_SIZE) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Letterbox HxWx3 uint8 RGB frame to (1, 3, size, size) float32 in [0, 1]."""
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {arr.shape}")
    h, w = arr.shape[:2]
    scale = min(size / max(w, 1), size / max(h, 1))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    pil = Image.fromarray(arr[:, :, :3]).resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = np.asarray(pil, dtype=np.uint8)
    chw = np.transpose(canvas.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(chw), scale, (float(pad_x), float(pad_y))


def decode_single_class_yolo(
    raw_output: np.ndarray,
    label: DetectionLabel,
    *,
    img_size: int = DETECTOR_IMG_SIZE,
    conf_threshold: float = 0.45,
    nms_iou: float = 0.45,
    max_detections: int = 16,
) -> list[DetectionBox]:
    """Decode Pollen's single-class `[1, 5, N]` (cx, cy, w, h, score) YOLO11n output with NMS."""
    out = np.asarray(raw_output, dtype=np.float32)
    if out.ndim == 3 and out.shape[0] == 1 and out.shape[1] == 5:
        preds = out[0].T  # (N, 5)
    elif out.ndim == 3 and out.shape[0] == 1 and out.shape[2] == 5:
        preds = out[0]
    elif out.ndim == 2 and out.shape[1] == 5:
        preds = out
    else:
        raise ValueError(f"Expected [1, 5, N] or [N, 5] YOLO output, got shape {out.shape}")

    scores = preds[:, 4]
    keep_idx = np.where(scores >= float(conf_threshold))[0]
    if keep_idx.size == 0:
        return []

    filtered = preds[keep_idx]
    order = np.argsort(-filtered[:, 4])
    filtered = filtered[order]

    # Coordinates are in pixels (0..320) or already normalized (0..1)
    scale = 1.0 / float(img_size) if float(np.max(filtered[:, :4])) > 2.0 else 1.0
    candidates = [
        DetectionBox(
            label=label,
            score=round(float(row[4]), 4),
            cx=float(np.clip(row[0] * scale, 0.0, 1.0)),
            cy=float(np.clip(row[1] * scale, 0.0, 1.0)),
            w=float(np.clip(row[2] * scale, 0.0, 1.0)),
            h=float(np.clip(row[3] * scale, 0.0, 1.0)),
        )
        for row in filtered
    ]

    kept: list[DetectionBox] = []
    for box in candidates:
        if all(box_iou(box, prev) < nms_iou for prev in kept):
            kept.append(box)
            if len(kept) >= max_detections:
                break
    return kept


def arbitrate_duck_over_person(
    person_boxes: list[DetectionBox],
    duck_boxes: list[DetectionBox],
    *,
    overlap_iou: float = 0.25,
) -> list[DetectionBox]:
    """Suppress person false positives overlapping a detected MicroDuck (per Pollen detector card)."""
    clean_persons = [
        p for p in person_boxes if all(box_iou(p, d) < overlap_iou for d in duck_boxes)
    ]
    return sorted(duck_boxes + clean_persons, key=lambda b: b.score, reverse=True)


def follow_twist_from_detection(
    box: DetectionBox,
    *,
    target_box_height: float = 0.42,
    deadband_x: float = 0.08,
    max_vx: float = 0.26,
    max_vyaw: float = 0.70,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Compute safe (vx, vy, vyaw) and head_look (neck_p, head_p, head_y, head_r) to follow a detection."""
    # Image x=0 is left (+yaw), x=1 is right (-yaw)
    err_x = 0.5 - box.cx
    vyaw = 0.0 if abs(err_x) < deadband_x else float(np.clip(err_x * 1.5, -max_vyaw, max_vyaw))
    # Box height proxies proximity: stop advancing once target fills target_box_height
    height_gap = target_box_height - box.h
    vx = float(np.clip(height_gap * 0.9, 0.0, max_vx)) if abs(err_x) < 0.35 else 0.0
    head_yaw = float(np.clip(err_x * 0.9, -0.55, 0.55))
    head_pitch = float(np.clip((box.cy - 0.5) * 0.6, -0.35, 0.35))
    return clamp_twist(vx, 0.0, vyaw), (0.0, head_pitch, head_yaw, 0.0)


class PollenVisionDetector:
    """Runs Pollen's official `person_detect.onnx` and/or `duck_detect.onnx` models on RGB frames."""

    def __init__(
        self,
        *,
        person_onnx: Path | None = None,
        duck_onnx: Path | None = None,
        person_conf: float = 0.45,
        duck_conf: float = 0.45,
    ) -> None:
        self.person_conf = float(person_conf)
        self.duck_conf = float(duck_conf)
        self._person_sess = (
            ort.InferenceSession(str(person_onnx), providers=["CPUExecutionProvider"])
            if person_onnx is not None and Path(person_onnx).exists()
            else None
        )
        self._duck_sess = (
            ort.InferenceSession(str(duck_onnx), providers=["CPUExecutionProvider"])
            if duck_onnx is not None and Path(duck_onnx).exists()
            else None
        )

    @property
    def ready(self) -> bool:
        return self._person_sess is not None or self._duck_sess is not None

    def detect(self, rgb_image: np.ndarray) -> list[DetectionBox]:
        if not self.ready:
            return []
        chw, _scale, _pad = letterbox_rgb(rgb_image, DETECTOR_IMG_SIZE)
        persons: list[DetectionBox] = []
        ducks: list[DetectionBox] = []
        if self._person_sess is not None:
            in_name = self._person_sess.get_inputs()[0].name
            out = self._person_sess.run(None, {in_name: chw})[0]
            persons = decode_single_class_yolo(out, "person", conf_threshold=self.person_conf)
        if self._duck_sess is not None:
            in_name = self._duck_sess.get_inputs()[0].name
            out = self._duck_sess.run(None, {in_name: chw})[0]
            ducks = decode_single_class_yolo(out, "duck", conf_threshold=self.duck_conf)
        return arbitrate_duck_over_person(persons, ducks)


def pull_official_detectors(out_dir: Path) -> dict[str, Path]:
    """Download Pollen's official `person_detect.onnx` and `duck_detect.onnx` from Hugging Face."""
    from huggingface_hub import hf_hub_download

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    person_path = Path(
        hf_hub_download(repo_id=PERSON_HF_REPO, filename="person_detect.onnx", local_dir=str(out))
    )
    duck_path = Path(
        hf_hub_download(repo_id=DUCK_HF_REPO, filename="duck_detect.onnx", local_dir=str(out))
    )
    return {"person_onnx": person_path, "duck_onnx": duck_path}
