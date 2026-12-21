"""Run the real app with FAKE models (red-blob detector, fixed transcript) for UI work and
end-to-end tests on machines without the model weights. Never use this for real tracking.

    python -m tests.dev_server [port] [seconds of artificial delay per detector call] [yolo.pt]

Track all mode uses a fake red-blob multi-object tracker, unless a YOLO .pt path is given as
the third argument: then the real YOLO + ByteTrack runs (needs ultralytics).
"""
import sys
import time
from pathlib import Path

import uvicorn

from app.config import get_settings
from app.main import create_app
from app.multi_tracker import YoloMultiTracker
from tests.fakes import ColorHistogramEmbedder, FixedTranscriber, RedBlobDetector, RedBlobMultiTracker


class SlowDetector(RedBlobDetector):
    """Imitates the latency of OWLv2 on a CPU."""

    def __init__(self, delay: float) -> None:
        super().__init__()
        self.delay = delay

    def detect(self, *args, **kwargs):
        time.sleep(self.delay)
        return super().detect(*args, **kwargs)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    delay = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    if len(sys.argv) > 3:
        s = get_settings()
        multi = YoloMultiTracker(Path(sys.argv[3]), "cpu", s.yolo_imgsz, s.yolo_iou, s.yolo_tracker)
    else:
        multi = RedBlobMultiTracker()
    app = create_app(
        detector=SlowDetector(delay),
        transcriber=FixedTranscriber(),
        multi_tracker=multi,
        image_embedder=ColorHistogramEmbedder(),
    )
    uvicorn.run(app, host="127.0.0.1", port=port)
