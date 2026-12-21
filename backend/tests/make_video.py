"""Synthetic test video: a red textured ball moves over a static noisy background,
leaves the frame on the right, and later re-enters from the left.

    python -m tests.make_video out.webm        (needs ffmpeg for .webm / .mp4)

Also writes <out>.gt.json with the ground-truth box per frame (null while out of frame).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

W, H, FPS, FRAMES, R = 640, 360, 30, 240, 28


def ball_center(i: int) -> tuple[int, int] | None:
    """Frames 0-99 visible moving right, 100-149 out of frame, 150-239 back from the left."""
    y = int(180 + 60 * np.sin(i / 15))
    if i < 100:
        return 120 + int(i * 5.6), y
    if i < 150:
        return None
    return -R + int((i - 150) * 5), y


def frames():
    rng = np.random.default_rng(0)
    background = cv2.GaussianBlur(rng.integers(60, 190, (H, W, 3), dtype=np.uint8), (0, 0), 3)
    cv2.rectangle(background, (40, 250), (160, 330), (160, 120, 40), -1)  # static blue-ish distractor
    for i in range(FRAMES):
        frame = background.copy()
        center = ball_center(i)
        box = None
        if center is not None:
            cx, cy = center
            cv2.circle(frame, (cx, cy), R, (30, 30, 220), -1)  # BGR red
            cv2.circle(frame, (cx - 9, cy - 9), 6, (40, 40, 255), -1)
            cv2.line(frame, (cx - R + 6, cy + 8), (cx + R - 6, cy + 8), (20, 20, 170), 3)
            x1, y1, x2, y2 = max(cx - R, 0), max(cy - R, 0), min(cx + R, W), min(cy + R, H)
            if x2 - x1 >= 8:
                box = [x1, y1, x2, y2]
        yield frame, box


def write(out: Path) -> None:
    truth = {}
    if out.suffix == ".avi":
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
        for i, (frame, box) in enumerate(frames()):
            writer.write(frame)
            truth[i] = box
        writer.release()
    else:
        codec = ["-c:v", "libvpx-vp9", "-b:v", "1M"] if out.suffix == ".webm" else ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
        proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
             "-r", str(FPS), "-i", "pipe:0", *codec, str(out)],
            stdin=subprocess.PIPE,
        )
        assert proc.stdin is not None
        for i, (frame, box) in enumerate(frames()):
            proc.stdin.write(frame.tobytes())
            truth[i] = box
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed")
    Path(str(out) + ".gt.json").write_text(json.dumps(truth))


if __name__ == "__main__":
    write(Path(sys.argv[1]))
    print("wrote", sys.argv[1])
