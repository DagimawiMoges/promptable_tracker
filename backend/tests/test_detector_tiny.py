"""Detector wrapper against a tiny random OWLv2: checks the installed transformers API
and that the cached-embedding path equals the plain model(**inputs) path."""
import numpy as np
import pytest
import torch

from app.detector import PROMPT_TEMPLATE, Detector
from tests.tiny_owlv2 import build_tiny_owlv2


@pytest.fixture(scope="module")
def detector() -> Detector:
    model, processor = build_tiny_owlv2()
    return Detector(model, processor, device="cpu", nms_iou=0.3)


@pytest.fixture(scope="module")
def image() -> np.ndarray:
    return np.random.default_rng(0).integers(0, 255, (60, 100, 3), dtype=np.uint8)


def test_text_path_matches_reference_forward(detector: Detector, image: np.ndarray) -> None:
    queries = ["cat", "red dog"]
    inputs = detector.processor(
        text=[[PROMPT_TEMPLATE.format(q) for q in queries]], images=image, return_tensors="pt"
    )
    with torch.no_grad():
        ref = detector.model(**inputs)
        feature_map, feats = detector._image_features(inputs["pixel_values"])
        logits = detector.model.class_predictor(feats, detector.embed_text(queries).embeds)[0]
        boxes = detector.model.box_predictor(feats, feature_map)
    assert torch.allclose(logits, ref.logits, atol=1e-5)
    assert torch.allclose(boxes, ref.pred_boxes, atol=1e-6)


def test_template_path_matches_image_guided_detection(detector: Detector, image: np.ndarray) -> None:
    template = image[10:40, 20:60]
    inputs = detector.processor(images=image, query_images=template, return_tensors="pt")
    with torch.no_grad():
        ref = detector.model.image_guided_detection(**inputs)
        feature_map, feats = detector._image_features(inputs["pixel_values"])
        logits = detector.model.class_predictor(feats, detector.embed_template(template).embeds)[0]
    assert torch.allclose(logits, ref.logits, atol=1e-5)


def test_detect_text_output_contract(detector: Detector, image: np.ndarray) -> None:
    result = detector.detect_text(image, ["cat", "dog"], threshold=0.0)
    H, W = image.shape[:2]
    assert result.detections, "threshold 0 must return boxes"
    scores = [d.score for d in result.detections]
    assert scores == sorted(scores, reverse=True)
    assert result.best_score >= scores[0] - 1e-6
    for d in result.detections:
        x1, y1, x2, y2 = d.box
        assert all(isinstance(v, int) for v in d.box)
        assert 0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H
        assert d.label in ("cat", "dog")


def test_impossible_threshold_returns_empty_with_best_score(detector: Detector, image: np.ndarray) -> None:
    result = detector.detect_text(image, ["cat"], threshold=1.01)
    assert result.detections == [] and 0.0 <= result.best_score <= 1.0


def test_detect_template_contract(detector: Detector, image: np.ndarray) -> None:
    result = detector.detect_template(image, image[10:40, 20:60], rel_threshold=0.0, min_score=0.0)
    assert result.detections and all(d.label == "template" for d in result.detections)


def test_long_query_is_truncated_not_an_error(detector: Detector) -> None:
    assert detector.embed_text(["very long query " * 20]).embeds.shape[1] == 1
