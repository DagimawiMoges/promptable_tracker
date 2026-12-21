"""Measure speed and (optionally) accuracy of the tracking pipeline on one video.

    python scripts/evaluate.py video.mp4 --text "red car"
    python scripts/evaluate.py video.mp4 --box 100,80,220,200 --start-frame 30 --gt truth.json

Ground truth file: JSON object {"<frame_index>": [x1, y1, x2, y2] | null, ...} in original
pixels (null = object not visible), or CSV lines "frame,x1,y1,x2,y2".

Reports end-to-end FPS, detector time per call, tracker time per frame and, with ground
truth, mean IoU and the share of frames with IoU > 0.5 (over frames where the truth has a box;
a frame with no predicted box counts as IoU 0). The detector score statistics help choosing
TEXT_THRESHOLD / TEMPLATE_MIN_SCORE.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.boxes import Box, clamp_box, iou  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.detector import Detection, DetectorLike  # noqa: E402
from app.session import SOURCE_DETECTOR, SOURCE_USER, SessionParams, TrackingSession  # noqa: E402
from app.speech import to_queries  # noqa: E402
from app.tracker import CSRTTracker  # noqa: E402
from app.video import FrameReader, probe  # noqa: E402


class TimedTracker(CSRTTracker):
    """CSRT that records how long each update takes."""

    times: list[float] = []

    def update(self, frame_bgr: np.ndarray) -> Box | None:
        start = time.perf_counter()
        box = super().update(frame_bgr)
        TimedTracker.times.append(time.perf_counter() - start)
        return box


def load_ground_truth(path: Path) -> dict[int, Box | None]:
    if path.suffix.lower() == ".json":
        return {int(k): v for k, v in json.loads(path.read_text()).items()}
    truth: dict[int, Box | None] = {}
    with path.open(newline="") as f:
        for row in csv.reader(f):
            if row and row[0].strip().isdigit():
                truth[int(row[0])] = [int(float(v)) for v in row[1:5]] if len(row) >= 5 and row[1].strip() else None
    return truth


def evaluate(
    video_path: Path,
    detector: DetectorLike,
    settings: Settings,
    text: str | None = None,
    box: Box | None = None,
    start_frame: int = 0,
    max_frames: int | None = None,
    truth: dict[int, Box | None] | None = None,
    threshold: float | None = None,
) -> dict:
    """Run the same pipeline as the WebSocket route and return the measurements."""
    info = probe(video_path)
    detector_times: list[float] = []
    best_scores: list[float] = []
    TimedTracker.times = []

    def rgb(frame_bgr: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    with FrameReader(video_path) as reader:
        first = reader.read(start_frame)
        if first is None:
            raise SystemExit(f"cannot read frame {start_frame}")

        setup_start = time.perf_counter()
        if box is not None:
            box = clamp_box(box, info.width, info.height)
            query = detector.embed_template(np.ascontiguousarray(rgb(first)[box[1] : box[3], box[0] : box[2]]))
            min_score, rel, drift_min = settings.template_min_score, settings.template_rel_threshold, settings.template_drift_min_score
        else:
            queries = to_queries(text or "")
            if not queries:
                raise SystemExit(f"no object name found in {text!r}")
            query = detector.embed_text(queries)
            min_score, rel, drift_min = (settings.text_threshold if threshold is None else threshold), 0.0, settings.drift_min_score

        def redetect(frame_bgr: np.ndarray) -> list[Detection]:
            start = time.perf_counter()
            result = detector.detect(rgb(frame_bgr), query, min_score, rel)
            detector_times.append(time.perf_counter() - start)
            best_scores.append(result.best_score)
            return result.detections

        session = TrackingSession(
            TimedTracker,
            redetect,
            SessionParams(
                settings.redetect_interval, settings.lost_redetect_interval, settings.drift_iou, drift_min,
                settings.max_misses, settings.redetect_enabled,
            ),
        )
        if box is not None:
            result = session.begin(first, box, None, SOURCE_USER)
        else:
            initial = redetect(first)
            if not initial:
                raise SystemExit(
                    f"nothing detected on frame {start_frame} (best score {best_scores[-1]:.3f}, threshold {min_score})"
                )
            result = session.begin(first, initial[0].box, initial[0].score, SOURCE_DETECTOR)
        setup_seconds = time.perf_counter() - setup_start

        end = info.frame_count if max_frames is None else min(info.frame_count, start_frame + max_frames)
        predictions: dict[int, Box | None] = {start_frame: result.box}
        states = {"tracking": 1, "lost": 0}
        loop_start = time.perf_counter()
        for index in range(start_frame + 1, end):
            frame = reader.read(index)
            if frame is None:
                break
            result = session.step(frame)
            predictions[index] = result.box
            states[result.state] += 1
        loop_seconds = time.perf_counter() - loop_start

    frames = len(predictions)
    report: dict = {
        "video": f"{info.width}x{info.height} @ {info.fps:.2f} fps, {info.frame_count} frames",
        "frames_processed": frames,
        "setup_seconds": setup_seconds,
        "end_to_end_fps": (frames - 1) / loop_seconds if frames > 1 and loop_seconds > 0 else None,
        "detector_calls": len(detector_times),
        "detector_ms_per_call": 1000 * statistics.mean(detector_times) if detector_times else None,
        "tracker_ms_per_frame": 1000 * statistics.mean(TimedTracker.times) if TimedTracker.times else None,
        "detector_share_of_time": sum(detector_times) / (setup_seconds + loop_seconds),
        "frames_tracking": states["tracking"],
        "frames_lost": states["lost"],
        "detector_best_score_min_median_max": (
            [min(best_scores), statistics.median(best_scores), max(best_scores)] if best_scores else None
        ),
    }
    if truth is not None:
        ious = [
            iou(predictions[i], truth[i]) if predictions[i] is not None else 0.0
            for i in predictions
            if truth.get(i) is not None
        ]
        absent = [i for i in predictions if i in truth and truth[i] is None]
        report["gt_frames"] = len(ious)
        report["mean_iou"] = statistics.mean(ious) if ious else None
        report["share_iou_above_0.5"] = sum(v > 0.5 for v in ious) / len(ious) if ious else None
        report["false_boxes_when_absent"] = (
            sum(predictions[i] is not None for i in absent) / len(absent) if absent else None
        )
    return report


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--text", help='text prompt, e.g. "red car"')
    prompt.add_argument("--box", help="x1,y1,x2,y2 on the start frame (template mode)")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None, help="text score threshold (default TEXT_THRESHOLD)")
    parser.add_argument("--gt", type=Path, help="ground-truth boxes (JSON or CSV, see above)")
    parser.add_argument("--model", default=settings.detector_model, help="model id or local directory")
    args = parser.parse_args()

    from app.detector import Detector

    detector = Detector.load(args.model, settings.device, settings.nms_iou)
    box = [int(v) for v in args.box.split(",")] if args.box else None
    report = evaluate(
        args.video, detector, settings, args.text, box, args.start_frame, args.max_frames,
        load_ground_truth(args.gt) if args.gt else None, args.threshold,
    )
    print(f"device: {detector.device}")
    for key, value in report.items():
        if isinstance(value, float):
            value = f"{value:.3f}"
        elif isinstance(value, list):
            value = ", ".join(f"{v:.3f}" for v in value)
        print(f"{key:36s} {value}")


if __name__ == "__main__":
    main()
