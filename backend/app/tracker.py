"""CSRT single-object tracker wrapper (OpenCV contrib).

Checked against the installed OpenCV: 5.0 / 4.5+ expose ``cv2.TrackerCSRT_create``;
some builds only have it under ``cv2.legacy``. Both are tried.
CSRT gives no confidence score; it only reports success or failure.
"""
from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np

from .boxes import Box, clamp_box

MIN_TRACK_SIDE = 2  # a tracked box thinner than this (after clamping to the frame) counts as failure


class TrackerLike(Protocol):
    def init(self, frame_bgr: np.ndarray, box: Box) -> None: ...
    def update(self, frame_bgr: np.ndarray) -> Box | None: ...


def _create_csrt() -> "cv2.Tracker":
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    if hasattr(cv2, "TrackerCSRT"):
        return cv2.TrackerCSRT.create()
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        return cv2.legacy.TrackerCSRT_create()
    raise RuntimeError(
        "This OpenCV build has no CSRT tracker. Install 'opencv-contrib-python-headless' "
        "and uninstall other opencv-python packages."
    )


class CSRTTracker:
    def __init__(self) -> None:
        self._tracker: "cv2.Tracker | None" = None

    def init(self, frame_bgr: np.ndarray, box: Box) -> None:
        """(Re)start tracking ``box`` ([x1, y1, x2, y2]) on this frame."""
        x1, y1, x2, y2 = box
        self._tracker = _create_csrt()  # a fresh tracker; CSRT cannot be re-initialised in place
        self._tracker.init(frame_bgr, (int(x1), int(y1), int(x2 - x1), int(y2 - y1)))

    def update(self, frame_bgr: np.ndarray) -> Box | None:
        """New box on this frame, or None if the tracker lost the object."""
        if self._tracker is None:
            return None
        ok, (x, y, w, h) = self._tracker.update(frame_bgr)
        if not ok:
            return None
        height, width = frame_bgr.shape[:2]
        box = clamp_box([x, y, x + w, y + h], width, height)
        if box[2] - box[0] < MIN_TRACK_SIDE or box[3] - box[1] < MIN_TRACK_SIDE:
            return None  # drifted out of the frame
        return box
