"""Fakes that stand in for OWLv2 / Whisper so the API can be tested without model weights."""
from __future__ import annotations

import cv2
import numpy as np
import torch

from app.detector import Detection, DetectionResult, Query


class RedBlobDetector:
    """Finds red regions with a colour threshold. Implements the DetectorLike protocol.

    NOT part of the product (the product only uses OWLv2); it lets tests and the dev server
    exercise upload -> target -> WebSocket tracking -> lost/recover with a real video.
    Score = how red the blob is; boxes come from connected components.
    """

    def __init__(self) -> None:
        self.calls = 0

    def embed_text(self, queries: list[str]) -> Query:
        return Query("text", list(queries), torch.zeros(1, len(queries), 1))

    def embed_template(self, template_rgb: np.ndarray) -> Query:
        return Query("template", ["template"], torch.zeros(1, 1, 1))

    def detect(self, frame_rgb: np.ndarray, query: Query, threshold: float, rel_threshold: float = 0.0) -> DetectionResult:
        self.calls += 1
        r, g, b = (frame_rgb[..., i].astype(np.int16) for i in range(3))
        mask = ((r > 150) & (g < 90) & (b < 90)).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        detections = []
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if area < 100:
                continue
            score = float(min(0.95, 0.5 + area / (w * h) / 2))
            detections.append(Detection([int(x), int(y), int(x + w), int(y + h)], score, query.labels[0]))
        detections.sort(key=lambda d: d.score, reverse=True)
        best = detections[0].score if detections else 0.05
        kept = [d for d in detections if d.score >= threshold and d.score >= rel_threshold * best]
        return DetectionResult(kept, best)


class FixedTranscriber:
    """Decodes the audio for real (ffmpeg) but returns a fixed transcript instead of running Whisper."""

    def __init__(self, text: str = "Find the red ball.") -> None:
        self.text = text
        self.last_samples = 0

    def transcribe(self, audio_bytes: bytes) -> str:
        from app.speech import decode_audio

        self.last_samples = decode_audio(audio_bytes).size
        return self.text


class RedBlobMultiTracker:
    """Stands in for YOLO + ByteTrack (implements MultiTrackerLike): every red blob is a "car";
    IDs are kept by matching each blob to the previous frame's boxes by IoU.

    NOT part of the product; it lets tests and the dev server exercise the People & vehicles mode
    without ultralytics or a .pt file."""

    model_name = "fake-red-blob.pt"

    def __init__(self) -> None:
        self.names = ["person", "car", "dog"]
        self.runs = 0

    def new_run(self, conf: float, class_ids: list[int] | None) -> "_RedBlobRun":
        self.runs += 1
        return _RedBlobRun(self, conf, class_ids)


class _RedBlobRun:
    LABEL = 1  # "car"

    def __init__(self, owner: RedBlobMultiTracker, conf: float, class_ids: list[int] | None) -> None:
        self._detector = RedBlobDetector()
        self._query = Query("text", [owner.names[self.LABEL]], torch.zeros(1, 1, 1))
        self._conf = conf
        self._enabled = class_ids is None or self.LABEL in class_ids
        self._previous: list = []
        self._next_id = 1

    def update(self, frame_bgr: np.ndarray) -> list:
        from app.boxes import iou
        from app.multi_tracker import TrackedObject

        if not self._enabled:
            return []
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        objects = []
        for det in self._detector.detect(rgb, self._query, self._conf).detections:
            match = max(self._previous, key=lambda o: iou(o.box, det.box), default=None)
            if match is not None and iou(match.box, det.box) > 0.3:
                track_id = match.id
            else:
                track_id, self._next_id = self._next_id, self._next_id + 1
            objects.append(TrackedObject(track_id, det.box, det.score, det.label))
        self._previous = objects
        return objects


class ColorHistogramEmbedder:
    """Deterministic multimodal stand-in for EmbeddingGemma 2 (implements ImageEmbedderLike).

    Maps images to a 4-d RGB + brightness unit vector and recognizes color words in text queries
    ("red", "green", "blue", "bright"/"white", "dark"/"black") so tests and dev_server can
    exercise end-to-end indexing, disk caching, text search, image search and voice search
    without downloading weights.
    """

    model_name = "fake-embeddinggemma-2"

    def __init__(self) -> None:
        self.loaded = True
        self.image_calls = 0
        self.text_calls = 0
        self.image_query_calls = 0

    @staticmethod
    def _vec_for_image(image) -> np.ndarray:
        arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        mean_rgb = arr.mean(axis=(0, 1))
        brightness = float(mean_rgb.mean())
        vec = np.array([mean_rgb[0], mean_rgb[1], mean_rgb[2], brightness], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / max(norm, 1e-12)

    def embed_images(self, images: list) -> np.ndarray:
        self.image_calls += len(images)
        if not images:
            return np.zeros((0, 4), dtype=np.float32)
        return np.stack([self._vec_for_image(img) for img in images], axis=0)

    def embed_text_query(self, text: str) -> np.ndarray:
        self.text_calls += 1
        low = text.lower()
        vec = np.array(
            [
                1.0 if "red" in low else 0.05,
                1.0 if "green" in low else 0.05,
                1.0 if "blue" in low else 0.05,
                0.8 if ("bright" in low or "white" in low) else 0.1,
            ],
            dtype=np.float32,
        )
        return vec / max(float(np.linalg.norm(vec)), 1e-12)

    def embed_image_query(self, image) -> np.ndarray:
        self.image_query_calls += 1
        return self._vec_for_image(image)
