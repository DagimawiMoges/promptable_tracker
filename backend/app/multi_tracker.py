"""Multi-object tracking with a custom Ultralytics YOLO model ("People & vehicles" mode).

Unlike the single-target pipeline (OWLv2 picks one object, CSRT follows it), this mode
tracks EVERY object of the chosen classes at once:

    frame ──► YOLO (.pt, closed vocabulary) ──► boxes + classes ──► ByteTrack / BoT-SORT ──► persistent IDs

Boxes come only from the YOLO model; the tracker (Ultralytics' ByteTrack by default) only
associates them across frames and gives each object an ID that stays the same while it is
visible (and for a short while after it is occluded).

Ultralytics keeps the tracker state inside the model's predictor, so every tracking run
gets its own freshly loaded model: IDs start again at 1 and two runs never share state.
Loading a .pt from disk takes well under a second for the usual YOLO sizes.

``ultralytics`` is imported lazily, so the rest of the app works without it installed.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .boxes import clamp_box

logger = logging.getLogger("uvicorn.error")

SUPPORTED_TASKS = ("detect", "segment", "pose")  # tasks whose results carry axis-aligned boxes

# Class names treated as "people and vehicles" when choosing the classes ticked by default.
# Matched case-insensitively against whole words of the model's class names.
PEOPLE_AND_VEHICLE_WORDS = {
    "person", "people", "pedestrian", "pedestrians", "human", "man", "woman", "child", "rider", "cyclist",
    "car", "cars", "truck", "trucks", "bus", "buses", "van", "vans", "motorcycle", "motorcycles", "motorbike",
    "motor", "bicycle", "bicycles", "bike", "bikes", "vehicle", "vehicles", "taxi", "pickup", "lorry",
    "trailer", "tractor", "scooter", "tram", "train", "minibus", "ambulance", "suv", "jeep",
}


@dataclass(frozen=True)
class TrackedObject:
    id: int  # tracker ID, stable across frames
    box: list[int]  # [x1, y1, x2, y2] in original-resolution pixels
    score: float  # YOLO confidence of this frame's detection
    label: str  # class name from the model


class MultiTrackRun(Protocol):
    """One tracking pass over one video. Frames must be fed in order."""

    def update(self, frame_bgr: np.ndarray) -> list[TrackedObject]: ...


class MultiTrackerLike(Protocol):
    """What the app needs from a multi-object tracker (lets tests plug in a fake)."""

    names: list[str]  # class names, index = class id
    model_name: str

    def new_run(self, conf: float, class_ids: list[int] | None) -> MultiTrackRun: ...


def default_classes(names: list[str], configured: str | None) -> list[str]:
    """Classes ticked by default: the configured list, else people/vehicle classes, else all."""
    if configured:
        wanted = [c.strip() for c in configured.split(",") if c.strip()]
        lower = {n.lower(): n for n in names}
        chosen = [lower[w.lower()] for w in wanted if w.lower() in lower]
        if chosen:
            return chosen
        logger.warning("TRACKER_YOLO_CLASSES=%r matches none of the model's classes %s", configured, names)
    matched = [n for n in names if set(re.findall(r"[a-z]+", n.lower())) & PEOPLE_AND_VEHICLE_WORDS]
    return matched or list(names)


def find_weights(model: Path | None, model_dir: Path) -> Path | None:
    """The configured .pt, or the first .pt in ``model_dir`` (alphabetically), or None."""
    if model is not None:
        return model
    if model_dir.is_dir():
        found = sorted(model_dir.glob("*.pt"))
        if found:
            return found[0]
    return None


def ultralytics_device(device: str) -> str:
    """Our device strings ('cpu', 'cuda', 'cuda:1', 'mps') -> what Ultralytics expects ('cpu', '0', '1', 'mps')."""
    if device == "cuda":
        return "0"
    if device.startswith("cuda:"):
        return device.split(":", 1)[1]
    return device


class YoloMultiTracker:
    """Ultralytics YOLO + ByteTrack (or BoT-SORT). Implements ``MultiTrackerLike``."""

    def __init__(
        self,
        weights: Path,
        device: str = "cpu",
        imgsz: int = 640,
        iou: float = 0.5,
        tracker_cfg: str = "bytetrack.yaml",
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "The 'ultralytics' package is not installed. Run: pip install ultralytics lap"
            ) from exc
        if not Path(weights).is_file():
            raise FileNotFoundError(f"YOLO weights not found: {weights}")
        self._yolo_cls = YOLO
        self.weights = Path(weights)
        self.device = ultralytics_device(device)
        # FP16 inference on NVIDIA GPUs: roughly 1.5-2x faster YOLO with the same boxes for practical
        # purposes. CPU and Apple MPS stay in FP32.
        self.half = self.device not in ("cpu", "mps")
        self.imgsz = imgsz
        self.iou = iou
        self.tracker_cfg = tracker_cfg
        model = YOLO(str(self.weights))
        if model.task not in SUPPORTED_TASKS:
            raise ValueError(
                f"{self.weights.name} is a '{model.task}' model; tracking needs a detection model "
                f"(task one of {', '.join(SUPPORTED_TASKS)})."
            )
        names = model.names  # {0: "person", 1: "car", ...}
        self.names = [str(names[i]) for i in range(len(names))]
        self.model_name = self.weights.name
        self.task = model.task

    def new_run(self, conf: float, class_ids: list[int] | None) -> "_YoloRun":
        return _YoloRun(self, self._yolo_cls(str(self.weights)), conf, class_ids)


class _YoloRun:
    def __init__(self, owner: YoloMultiTracker, model, conf: float, class_ids: list[int] | None) -> None:
        self._owner = owner
        self._model = model  # fresh model = fresh tracker state
        self._conf = conf
        self._class_ids = class_ids

    def update(self, frame_bgr: np.ndarray) -> list[TrackedObject]:
        o = self._owner
        result = self._model.track(
            frame_bgr,  # Ultralytics expects BGR numpy arrays (OpenCV order)
            persist=True,  # keep the tracker between calls: this is what makes IDs stable
            tracker=o.tracker_cfg,
            conf=self._conf,
            iou=o.iou,
            imgsz=o.imgsz,
            classes=self._class_ids,
            device=o.device,
            half=o.half,
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None:  # no confirmed tracks on this frame
            return []
        height, width = frame_bgr.shape[:2]
        objects = []
        for xyxy, track_id, cls, score in zip(
            boxes.xyxy.cpu().tolist(), boxes.id.int().cpu().tolist(),
            boxes.cls.int().cpu().tolist(), boxes.conf.cpu().tolist(),
        ):
            objects.append(TrackedObject(int(track_id), clamp_box(xyxy, width, height), float(score), o.names[cls]))
        objects.sort(key=lambda t: t.id)
        return objects
