"""OpenCV video reading and metadata."""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


class UnsupportedVideoError(ValueError):
    """The file is not a video OpenCV can decode."""


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    width: int
    height: int
    frame_count: int


def probe(path: Path) -> VideoInfo:
    """Read metadata and make sure the first frame actually decodes."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise UnsupportedVideoError("the file could not be opened as a video")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise UnsupportedVideoError("the video has no decodable frames (unsupported codec?)")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or frame_count <= 0:
            raise UnsupportedVideoError("the video reports no frame rate or frame count")
        height, width = frame.shape[:2]
        return VideoInfo(fps=fps, width=width, height=height, frame_count=frame_count)
    finally:
        cap.release()


class FrameReader:
    """Reads BGR frames by index. Sequential reads are fast; other indices seek first."""

    def __init__(self, path: Path) -> None:
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            raise UnsupportedVideoError(f"cannot open video: {path}")
        self._next_index = 0

    def read(self, index: int) -> np.ndarray | None:
        """Frame at ``index``, or None past the end of the video."""
        if index < 0:
            return None
        if index != self._next_index:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._next_index = -1  # force a seek next time
            return None
        self._next_index = index + 1
        return frame

    def release(self) -> None:
        self._cap.release()

    def __enter__(self) -> "FrameReader":
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


def read_frame(path: Path, index: int) -> np.ndarray | None:
    with FrameReader(path) as reader:
        return reader.read(index)


class PrefetchReader:
    """Decodes frames ``start..end-1`` in order on a background thread, up to ``depth`` frames
    ahead, so video decoding overlaps with the work done on each frame (CSRT, YOLO, sending).

    OpenCV releases the GIL while decoding, so this is real parallelism. ``next()`` returns
    ``(index, frame)`` and ``None`` at the end of the video (or when the container reports more
    frames than can be decoded). Always call ``close()``.
    """

    def __init__(self, path: Path, start: int, end: int, depth: int = 8) -> None:
        self._reader = FrameReader(path)  # raises UnsupportedVideoError here, in the caller's thread
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, depth))
        self._stop = threading.Event()
        self._done = False
        self._thread = threading.Thread(target=self._run, args=(start, end), name="frame-prefetch", daemon=True)
        self._thread.start()

    def _put(self, item: object) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self, start: int, end: int) -> None:
        try:
            for index in range(start, end):
                if self._stop.is_set():
                    return
                frame = self._reader.read(index)
                if frame is None:
                    break
                if not self._put((index, frame)):
                    return
            self._put(None)
        except BaseException as exc:  # handed to the consumer, raised by next()
            self._put(exc)
        finally:
            self._reader.release()

    def next(self) -> tuple[int, np.ndarray] | None:
        while not self._done:
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._stop.is_set() or not self._thread.is_alive() and self._queue.empty():
                    self._done = True
                continue
            if item is None:
                self._done = True
            elif isinstance(item, BaseException):
                self._done = True
                raise item
            else:
                return item
        return None

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def __enter__(self) -> "PrefetchReader":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
