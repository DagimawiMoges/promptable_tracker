"""OWLv2 wrapper: open-vocabulary detection from text queries or from a template crop.

All boxes come straight from OWLv2's box head. Post-processing is done here (not with the
processor's post_process_* helpers) so behaviour is identical across transformers versions.

Speed: the query (text or template) is embedded once into a ``Query`` and reused for every
frame, so a detection call costs one vision-encoder pass. ``detect_text`` / ``detect_template``
are the one-shot convenience entry points built on top of that.
"""
from __future__ import annotations

import hashlib
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
import torchvision
from transformers import Owlv2ForObjectDetection, Owlv2Processor

logger = logging.getLogger("uvicorn.error")

PROMPT_TEMPLATE = "a photo of a {}"
TEMPLATE_LABEL = "template"
MIN_BOX_SIDE = 2  # pixels; smaller boxes are discarded
FEATURE_CACHE_SIZE = 2  # frames whose vision-encoder output is kept (about 11 MB each for the base model)
TEXT_CACHE_SIZE = 32  # embedded text prompts kept


@dataclass(frozen=True)
class Detection:
    box: list[int]  # [x1, y1, x2, y2] in original-resolution pixels
    score: float
    label: str


@dataclass(frozen=True)
class DetectionResult:
    detections: list[Detection]  # sorted by score, best first
    best_score: float  # best raw score in the frame, even if nothing passed the threshold


@dataclass(frozen=True)
class Query:
    """A prompt embedded once and reused on every frame."""

    kind: str  # "text" or "template"
    labels: list[str]  # one label per query embedding
    embeds: torch.Tensor  # (1, num_queries, dim)


class DetectorLike(Protocol):
    """What the rest of the app needs from a detector (lets tests plug in a fake)."""

    def embed_text(self, queries: list[str]) -> Query: ...
    def embed_template(self, template_rgb: np.ndarray) -> Query: ...
    def detect(
        self, frame_rgb: np.ndarray, query: Query, threshold: float, rel_threshold: float = 0.0
    ) -> DetectionResult: ...


def postprocess(
    logits: torch.Tensor,
    boxes: torch.Tensor,
    W: int,
    H: int,
    threshold: float,
    nms_iou: float,
    rel_threshold: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Raw model output -> (xyxy pixels, scores, label indices, best score in frame).

    logits: (num_boxes, num_queries) raw; boxes: (num_boxes, 4) normalized cx, cy, w, h.
    OWLv2 pads the image to a square (bottom/right) before resizing, so normalized
    coordinates are relative to max(W, H) on both axes.
    """
    scores, labels = torch.sigmoid(logits.float()).max(dim=-1)
    best = scores.max().item()
    cx, cy, w, h = boxes.float().unbind(-1)
    xyxy = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1) * max(W, H)
    xyxy[:, 0::2] = xyxy[:, 0::2].clamp(0, W)
    xyxy[:, 1::2] = xyxy[:, 1::2].clamp(0, H)
    keep = (scores >= threshold) & (scores >= rel_threshold * best)
    keep &= ((xyxy[:, 2] - xyxy[:, 0]) >= MIN_BOX_SIDE) & ((xyxy[:, 3] - xyxy[:, 1]) >= MIN_BOX_SIDE)
    xyxy, scores, labels = xyxy[keep], scores[keep], labels[keep]
    keep = torchvision.ops.batched_nms(xyxy, scores, labels, nms_iou)  # sorted by score, descending
    return xyxy[keep], scores[keep], labels[keep], best


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class Detector:
    def __init__(
        self,
        model: Owlv2ForObjectDetection,
        processor: Owlv2Processor,
        device: str = "cpu",
        nms_iou: float = 0.3,
    ) -> None:
        self.device = device
        self.nms_iou = nms_iou
        self.processor = processor
        self.model = model.to(device).eval()
        self._lock = threading.Lock()  # one inference at a time on the model
        # frame content hash -> (image feats, boxes); see _frame_features
        self._feature_cache: OrderedDict[tuple, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._text_cache: OrderedDict[tuple[str, ...], Query] = OrderedDict()  # queries -> embedded Query

    @classmethod
    def load(cls, model_id: str, device: str = "auto", nms_iou: float = 0.3) -> "Detector":
        """Load from the local Hugging Face cache without touching the network. Only when the
        model is not on disk yet (first run) is it downloaded."""
        try:
            processor = Owlv2Processor.from_pretrained(model_id, local_files_only=True)
            model = Owlv2ForObjectDetection.from_pretrained(model_id, local_files_only=True)
            logger.info("Detector %s loaded from local files (offline).", model_id)
        except Exception:
            logger.info("Detector %s is not on disk yet: downloading it once ...", model_id)
            processor = Owlv2Processor.from_pretrained(model_id)
            model = Owlv2ForObjectDetection.from_pretrained(model_id)
        return cls(model, processor, resolve_device(device), nms_iou)

    # ---- query embedding (once per target) ---------------------------------

    def embed_text(self, queries: list[str]) -> Query:
        if not queries:
            raise ValueError("at least one text query is required")
        key = tuple(queries)
        with self._lock:
            if key in self._text_cache:
                self._text_cache.move_to_end(key)
                return self._text_cache[key]
        prompts = [PROMPT_TEMPLATE.format(q) for q in queries]
        # truncation: OWLv2 text encoder takes at most 16 tokens; without it a long query raises
        inputs = self.processor(text=[prompts], return_tensors="pt", truncation=True).to(self.device)
        with self._lock, torch.inference_mode():
            # Same computation as Owlv2Model.forward: pooled text output -> projection -> L2 norm.
            pooled = self.model.owlv2.text_model(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
            ).pooler_output
            embeds = self.model.owlv2.text_projection(pooled)
            embeds = embeds / torch.linalg.norm(embeds, ord=2, dim=-1, keepdim=True)
            query = Query("text", list(queries), embeds.unsqueeze(0))
            self._text_cache[key] = query
            while len(self._text_cache) > TEXT_CACHE_SIZE:
                self._text_cache.popitem(last=False)
        return query

    def embed_template(self, template_rgb: np.ndarray) -> Query:
        pixel_values = self.processor(images=template_rgb, return_tensors="pt")["pixel_values"].to(self.device)
        with self._lock, torch.no_grad():
            feature_map, feats = self._image_features(pixel_values)
            # Same as image_guided_detection: the query is the class embedding of the
            # most "object-like" box in the template image.
            embeds = self.model.embed_image_query(feats, feature_map)[0]
        return Query("template", [TEMPLATE_LABEL], embeds)

    # ---- detection -----------------------------------------------------------

    def detect(
        self, frame_rgb: np.ndarray, query: Query, threshold: float, rel_threshold: float = 0.0
    ) -> DetectionResult:
        H, W = frame_rgb.shape[:2]
        feats, boxes = self._frame_features(frame_rgb)
        with self._lock, torch.inference_mode():
            logits = self.model.class_predictor(feats, query.embeds)[0]
        xyxy, scores, labels, best = postprocess(
            logits[0].cpu(), boxes, W, H, threshold, self.nms_iou, rel_threshold
        )
        detections = [
            Detection(
                box=[int(v) for v in box.round().tolist()],
                score=float(score),
                label=query.labels[int(label)],
            )
            for box, score, label in zip(xyxy, scores, labels)
        ]
        return DetectionResult(detections, best)

    def detect_text(self, frame_rgb: np.ndarray, queries: list[str], threshold: float) -> DetectionResult:
        return self.detect(frame_rgb, self.embed_text(queries), threshold)

    def detect_template(
        self, frame_rgb: np.ndarray, template_rgb: np.ndarray, rel_threshold: float, min_score: float
    ) -> DetectionResult:
        return self.detect(frame_rgb, self.embed_template(template_rgb), min_score, rel_threshold)

    # ---- internals -------------------------------------------------------------

    def _frame_features(self, frame_rgb: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Vision-encoder output for a frame: (image feats on the device, boxes on the CPU).

        Both are independent of the query, so they are cached for the last few frames (keyed by
        the pixel content). Re-detecting on the same frame, e.g. after moving the threshold slider
        or typing another object name, then costs only the class head instead of a full vision
        pass (about 4 s on CPU)."""
        frame_rgb = np.ascontiguousarray(frame_rgb)
        key = (frame_rgb.shape, hashlib.sha1(memoryview(frame_rgb).cast("B")).digest())
        with self._lock:
            cached = self._feature_cache.get(key)
            if cached is not None:
                self._feature_cache.move_to_end(key)
                return cached
        pixel_values = self.processor(images=frame_rgb, return_tensors="pt")["pixel_values"].to(self.device)
        with self._lock, torch.inference_mode():
            feature_map, feats = self._image_features(pixel_values)
            boxes = self.model.box_predictor(feats, feature_map)[0].cpu()
            self._feature_cache[key] = (feats, boxes)
            while len(self._feature_cache) > FEATURE_CACHE_SIZE:
                self._feature_cache.popitem(last=False)
        return feats, boxes

    def _image_features(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feature_map = self.model.image_embedder(pixel_values=pixel_values)[0]
        b, h, w, d = feature_map.shape
        return feature_map, feature_map.reshape(b, h * w, d)
