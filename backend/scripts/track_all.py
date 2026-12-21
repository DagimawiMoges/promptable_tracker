"""Track every person / vehicle in a video with a YOLO .pt + ByteTrack, without the web UI.

Writes an annotated video (boxes, IDs, a short trail per object) and, optionally, every box
per frame as JSON, and prints how many unique objects of each class were seen and the speed.

    python scripts/track_all.py video.mp4 --model models/best.pt --out tracked.mp4
    python scripts/track_all.py video.mp4 --model models/best.pt --json tracks.json --classes person,car
    python scripts/track_all.py video.mp4 --tracker botsort.yaml --conf 0.4 --max-frames 300

``--model`` defaults to the first .pt in backend/models/. Run from the backend/ folder.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.detector import resolve_device  # noqa: E402
from app.multi_tracker import TrackedObject, YoloMultiTracker, default_classes, find_weights  # noqa: E402
from app.video import PrefetchReader, probe  # noqa: E402

TRAIL = 30  # frames of path drawn behind each object


def color(track_id: int) -> tuple[int, int, int]:
    """Stable, distinct BGR colour per ID (same golden-angle hues as the web UI)."""
    hue = int((track_id * 137.508) % 360 / 2)  # OpenCV hue is 0..179
    b, g, r = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def annotate(frame, objects: list[TrackedObject], trails: dict[int, deque]) -> None:
    for o in objects:
        c = color(o.id)
        x1, y1, x2, y2 = o.box
        trails[o.id].append(((x1 + x2) // 2, (y1 + y2) // 2))
        pts = list(trails[o.id])
        for a, b in zip(pts, pts[1:]):
            cv2.line(frame, a, b, c, 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
        label = f"#{o.id} {o.label} {o.score:.2f}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = y1 - h - 6 if y1 - h - 6 >= 0 else y1
        cv2.rectangle(frame, (x1, ty), (x1 + w + 6, ty + h + 6), c, -1)
        cv2.putText(frame, label, (x1 + 3, ty + h + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (17, 14, 11), 1, cv2.LINE_AA)


def main() -> None:
    s = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, default=None, help="YOLO .pt (default: first .pt in models/)")
    parser.add_argument("--out", type=Path, default=None, help="annotated output video (.mp4 or .avi)")
    parser.add_argument("--json", type=Path, default=None, help='per-frame boxes: {"frame": [{id, box, score, label}]}')
    parser.add_argument("--classes", default=None, help="comma-separated class names (default: people and vehicles)")
    parser.add_argument("--conf", type=float, default=s.yolo_conf)
    parser.add_argument("--tracker", default=s.yolo_tracker, help="bytetrack.yaml, botsort.yaml or a .yaml path")
    parser.add_argument("--imgsz", type=int, default=s.yolo_imgsz)
    parser.add_argument("--device", default=s.device)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    weights = find_weights(args.model, s.yolo_model_dir)
    if weights is None:
        sys.exit(f"No YOLO model: pass --model path/to/model.pt or put one in {s.yolo_model_dir}/")
    tracker = YoloMultiTracker(weights, resolve_device(args.device), args.imgsz, s.yolo_iou, args.tracker)
    classes = default_classes(tracker.names, args.classes)
    run = tracker.new_run(args.conf, [tracker.names.index(c) for c in classes])

    info = probe(args.video)
    end = info.frame_count if args.max_frames is None else min(info.frame_count, args.start_frame + args.max_frames)
    print(f"{weights.name} on {resolve_device(args.device)}: classes {classes}, conf >= {args.conf}, "
          f"tracker {args.tracker}; frames {args.start_frame}..{end - 1} of {args.video.name}")

    writer = None
    if args.out:
        fourcc = cv2.VideoWriter_fourcc(*("MJPG" if args.out.suffix.lower() == ".avi" else "mp4v"))
        writer = cv2.VideoWriter(str(args.out), fourcc, info.fps, (info.width, info.height))
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=TRAIL))
    unique: dict[str, set[int]] = defaultdict(set)
    per_frame: dict[str, list[dict]] = {}
    track_seconds = 0.0
    frames = 0
    started = time.perf_counter()
    with PrefetchReader(args.video, args.start_frame, end) as reader:  # decodes ahead on its own thread
        while (item := reader.next()) is not None:
            index, frame = item
            t = time.perf_counter()
            objects = run.update(frame)
            track_seconds += time.perf_counter() - t
            frames += 1
            for o in objects:
                unique[o.label].add(o.id)
            per_frame[str(index)] = [{"id": o.id, "box": o.box, "score": round(o.score, 4), "label": o.label}
                                     for o in objects]
            if writer is not None:
                annotate(frame, objects, trails)
                writer.write(frame)
            if frames % 100 == 0:
                print(f"  frame {index}: {len(objects)} object(s), {frames / (time.perf_counter() - started):.1f} fps")
    if writer is not None:
        writer.release()
    if args.json:
        args.json.write_text(json.dumps(per_frame))

    elapsed = time.perf_counter() - started
    print(f"\n{frames} frames in {elapsed:.1f}s: {frames / elapsed:.1f} fps end to end, "
          f"{1000 * track_seconds / max(frames, 1):.1f} ms per frame for YOLO + tracker")
    print("Unique objects (track IDs) per class:")
    for label in sorted(unique):
        print(f"  {label:<16} {len(unique[label])}")
    if not unique:
        print("  none")
    if args.out:
        print(f"Annotated video: {args.out}")
    if args.json:
        print(f"Boxes per frame: {args.json}")


if __name__ == "__main__":
    main()
