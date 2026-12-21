"""Tracking state machine: a CSRT tracker corrected by periodic re-detection.

TRACKING: update the tracker every frame; every ``redetect_interval`` frames also run the
          detector and correct drift.
LOST:     run the detector every ``lost_redetect_interval`` frames until the target is found.

With ``redetect_enabled=False`` the detector is never called after the first frame: the
tracker alone follows the target, and LOST (tracker failure) is final.

The session knows nothing about OWLv2 or OpenCV: it gets a ``redetect`` function
(frame -> detections above threshold, best first) and a tracker factory, so it can be
unit-tested with fakes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .boxes import Box, iou
from .detector import Detection
from .tracker import TrackerLike

TRACKING = "tracking"
LOST = "lost"

SOURCE_TRACKER = "tracker"
SOURCE_DETECTOR = "detector"
SOURCE_USER = "user"

Redetect = Callable[[np.ndarray], list[Detection]]


@dataclass(frozen=True)
class SessionParams:
    redetect_interval: int = 15
    lost_redetect_interval: int = 5
    drift_iou: float = 0.5
    drift_min_score: float = 0.3
    max_misses: int = 3
    redetect_enabled: bool = True  # False: tracker only after the first frame, no detector calls


@dataclass(frozen=True)
class FrameResult:
    box: Box | None  # None while LOST
    score: float | None  # score of the most recent detection that confirmed the target
    state: str  # "tracking" | "lost"
    source: str | None  # "tracker" | "detector" | "user"; None when there is no box


class TrackingSession:
    def __init__(self, tracker_factory: Callable[[], TrackerLike], redetect: Redetect, params: SessionParams) -> None:
        self._tracker_factory = tracker_factory
        self._redetect = redetect
        self.params = params
        self._tracker: TrackerLike | None = None
        self.state = LOST
        self._score: float | None = None
        self._misses = 0
        self._frames_since_check = 0

    # ---- first frame -------------------------------------------------------

    def begin(self, frame: np.ndarray, box: Box, score: float | None, source: str) -> FrameResult:
        """Start tracking ``box`` on ``frame`` (the frame the target was chosen on)."""
        self._init_tracker(frame, box, score)
        return FrameResult(box, score, TRACKING, source)

    def begin_lost(self, frame: np.ndarray) -> FrameResult:
        """Start on a frame where the target's position is unknown: detect immediately."""
        self._enter_lost()
        return self._check_lost(frame)

    # ---- every following frame ----------------------------------------------

    def step(self, frame: np.ndarray) -> FrameResult:
        self._frames_since_check += 1
        if self.state == LOST:
            if self.params.redetect_enabled and self._frames_since_check >= self.params.lost_redetect_interval:
                return self._check_lost(frame)
            return FrameResult(None, None, LOST, None)

        assert self._tracker is not None
        box = self._tracker.update(frame)
        if box is None:  # the tracker itself reports failure
            return self._enter_lost()
        if self.params.redetect_enabled and self._frames_since_check >= self.params.redetect_interval:
            return self._check_drift(frame, box)
        return FrameResult(box, self._score, TRACKING, SOURCE_TRACKER)

    # ---- internals -------------------------------------------------------------

    def _init_tracker(self, frame: np.ndarray, box: Box, score: float | None) -> None:
        self._tracker = self._tracker_factory()
        self._tracker.init(frame, box)
        self.state = TRACKING
        self._score = score
        self._misses = 0
        self._frames_since_check = 0

    def _enter_lost(self) -> FrameResult:
        self.state = LOST
        self._tracker = None
        self._score = None
        self._misses = 0
        self._frames_since_check = 0
        return FrameResult(None, None, LOST, None)

    def _check_drift(self, frame: np.ndarray, tracked: Box) -> FrameResult:
        self._frames_since_check = 0
        detections = self._redetect(frame)
        if not detections:
            self._misses += 1
            if self._misses >= self.params.max_misses:
                return self._enter_lost()
            return FrameResult(tracked, self._score, TRACKING, SOURCE_TRACKER)

        self._misses = 0
        best = max(detections, key=lambda d: iou(d.box, tracked))
        if iou(best.box, tracked) >= self.params.drift_iou:
            self._score = best.score  # detector agrees with the tracker
            return FrameResult(tracked, self._score, TRACKING, SOURCE_TRACKER)
        if best.score >= self.params.drift_min_score:
            self._init_tracker(frame, best.box, best.score)  # drifted: trust the detector
            return FrameResult(best.box, best.score, TRACKING, SOURCE_DETECTOR)
        # Disagreement, but the detection is not confident enough to override the tracker.
        return FrameResult(tracked, self._score, TRACKING, SOURCE_TRACKER)

    def _check_lost(self, frame: np.ndarray) -> FrameResult:
        self._frames_since_check = 0
        detections = self._redetect(frame)
        if not detections:
            return FrameResult(None, None, LOST, None)
        best = max(detections, key=lambda d: d.score)
        self._init_tracker(frame, best.box, best.score)
        return FrameResult(best.box, best.score, TRACKING, SOURCE_DETECTOR)
