"""Real-weights integration test. Skipped automatically when the model cannot be loaded
(no network and not in the local Hugging Face cache)."""
import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.config import Settings


@pytest.fixture(scope="module")
def detector():
    from app.detector import Detector

    settings = Settings()
    try:
        return Detector.load(settings.detector_model, settings.device, settings.nms_iou)
    except Exception as exc:  # network error, missing cache, ...
        pytest.skip(f"OWLv2 weights unavailable: {type(exc).__name__}: {exc}")


def sample_image() -> np.ndarray:
    """Grey background with one red circle on the left half."""
    img = Image.new("RGB", (640, 360), (128, 128, 128))
    ImageDraw.Draw(img).ellipse((100, 100, 260, 260), fill=(220, 20, 20))
    return np.asarray(img)


def test_text_detection_finds_red_circle(detector) -> None:
    result = detector.detect_text(sample_image(), ["red circle"], threshold=0.1)
    assert result.detections, f"nothing detected, best score {result.best_score:.3f}"
    x1, y1, x2, y2 = result.detections[0].box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    assert 100 < cx < 260 and 100 < cy < 260
