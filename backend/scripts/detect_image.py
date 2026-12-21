"""Milestone 1 check: detect a text query in an image and save the image with boxes drawn.

    python scripts/detect_image.py photo.jpg "red car" --out out.jpg
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.detector import Detector  # noqa: E402
from app.speech import to_queries  # noqa: E402


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path)
    parser.add_argument("text", help='object name or command, e.g. "red car" or "find the red car"')
    parser.add_argument("--out", type=Path, default=Path("detections.jpg"))
    parser.add_argument("--threshold", type=float, default=settings.text_threshold)
    parser.add_argument("--model", default=settings.detector_model, help="model id or local directory")
    args = parser.parse_args()

    frame_bgr = cv2.imread(str(args.image))
    if frame_bgr is None:
        sys.exit(f"cannot read image: {args.image}")
    queries = to_queries(args.text)
    if not queries:
        sys.exit(f"no object name found in {args.text!r}")

    detector = Detector.load(args.model, settings.device, settings.nms_iou)
    start = time.perf_counter()
    result = detector.detect_text(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), queries, args.threshold)
    elapsed = time.perf_counter() - start

    print(f"queries={queries} device={detector.device} time={elapsed:.2f}s best_score={result.best_score:.3f}")
    for det in result.detections:
        print(f"  {det.label}: score={det.score:.3f} box={det.box}")
        x1, y1, x2, y2 = det.box
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame_bgr, f"{det.label} {det.score:.2f}", (x1, max(y1 - 6, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    if not result.detections:
        print("  nothing above threshold")
    cv2.imwrite(str(args.out), frame_bgr)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
