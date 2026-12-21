"""State machine with a fake detector and a fake tracker (no models, no OpenCV tracking)."""
import numpy as np

from app.detector import Detection
from app.session import LOST, TRACKING, SessionParams, TrackingSession

FRAME = np.zeros((100, 100, 3), dtype=np.uint8)
PARAMS = SessionParams(redetect_interval=3, lost_redetect_interval=2, drift_iou=0.5, drift_min_score=0.3, max_misses=2)


class FakeTracker:
    """Returns its init box shifted by `drift` px per update; fails when `fail` is set."""

    instances: list["FakeTracker"] = []
    drift = 0
    fail = False

    def __init__(self) -> None:
        self.box: list[int] | None = None
        FakeTracker.instances.append(self)

    def init(self, frame, box) -> None:
        self.box = list(box)

    def update(self, frame):
        if FakeTracker.fail:
            return None
        assert self.box is not None
        self.box = [self.box[0] + FakeTracker.drift, self.box[1], self.box[2] + FakeTracker.drift, self.box[3]]
        return list(self.box)


class FakeDetector:
    def __init__(self) -> None:
        self.detections: list[Detection] = []
        self.calls = 0

    def __call__(self, frame) -> list[Detection]:
        self.calls += 1
        return list(self.detections)


def make(drift: int = 0) -> tuple[TrackingSession, FakeDetector]:
    FakeTracker.instances, FakeTracker.drift, FakeTracker.fail = [], drift, False
    detector = FakeDetector()
    return TrackingSession(FakeTracker, detector, PARAMS), detector


def det(box, score=0.9) -> Detection:
    return Detection(box, score, "thing")


def test_begin_reports_initial_box_and_source() -> None:
    session, detector = make()
    result = session.begin(FRAME, [10, 10, 30, 30], None, "user")
    assert (result.box, result.state, result.source, result.score) == ([10, 10, 30, 30], TRACKING, "user", None)
    assert detector.calls == 0  # a user box needs no detection


def test_tracker_runs_every_frame_detector_only_every_interval() -> None:
    session, detector = make()
    detector.detections = [det([10, 10, 30, 30])]
    session.begin(FRAME, [10, 10, 30, 30], 0.8, "detector")
    results = [session.step(FRAME) for _ in range(7)]
    assert detector.calls == 2  # steps 3 and 6
    assert all(r.source == "tracker" and r.state == TRACKING for r in results)
    assert results[1].score == 0.8 and results[2].score == 0.9  # score refreshed when the detector agrees


def test_drift_is_corrected_with_the_detection_closest_to_the_tracker() -> None:
    session, detector = make(drift=10)  # after 3 steps the tracker is 30 px off
    near, far = det([12, 10, 32, 30], 0.6), det([70, 70, 90, 90], 0.95)
    detector.detections = [far, near]
    session.begin(FRAME, [10, 10, 30, 30], 0.8, "detector")
    session.step(FRAME), session.step(FRAME)
    result = session.step(FRAME)  # tracker says [40..60]; IoU with `near` is 0 -> drift
    assert result.source == "detector" and result.state == TRACKING
    assert result.box in (near.box, far.box)
    assert len(FakeTracker.instances) == 2  # tracker was re-initialised
    assert FakeTracker.instances[-1].box == result.box


def test_highest_iou_detection_wins_over_highest_score() -> None:
    session, detector = make(drift=4)  # tracker at [22,10,42,30] after 3 steps
    overlapping, elsewhere = det([30, 10, 50, 30], 0.5), det([70, 70, 90, 90], 0.99)
    detector.detections = [elsewhere, overlapping]
    session.begin(FRAME, [10, 10, 30, 30], 0.8, "detector")
    session.step(FRAME), session.step(FRAME)
    result = session.step(FRAME)  # IoU(tracker, overlapping) = 12/28 < 0.5 -> re-init on `overlapping`
    assert result.box == overlapping.box and result.source == "detector" and result.score == 0.5


def test_no_reinit_when_detector_agrees_with_tracker() -> None:
    session, detector = make(drift=1)
    detector.detections = [det([12, 10, 32, 30])]
    session.begin(FRAME, [10, 10, 30, 30], 0.8, "detector")
    results = [session.step(FRAME) for _ in range(3)]
    assert results[-1].source == "tracker" and results[-1].box == [13, 10, 33, 30]
    assert len(FakeTracker.instances) == 1


def test_low_confidence_disagreement_does_not_override_tracker() -> None:
    session, detector = make()
    detector.detections = [det([70, 70, 90, 90], score=0.25)]  # below drift_min_score 0.3
    session.begin(FRAME, [10, 10, 30, 30], 0.8, "detector")
    results = [session.step(FRAME) for _ in range(3)]
    assert results[-1].box == [10, 10, 30, 30] and results[-1].source == "tracker"
    assert len(FakeTracker.instances) == 1


def test_goes_lost_after_max_misses_and_reports_null_box() -> None:
    session, detector = make()
    session.begin(FRAME, [10, 10, 30, 30], 0.8, "detector")  # detector returns nothing
    results = [session.step(FRAME) for _ in range(6)]
    assert [r.state for r in results] == [TRACKING] * 5 + [LOST]  # misses at steps 3 and 6
    assert results[-1].box is None and results[-1].score is None and results[-1].source is None


def test_a_hit_resets_the_miss_counter() -> None:
    session, detector = make()
    session.begin(FRAME, [10, 10, 30, 30], 0.8, "detector")
    for _ in range(3):
        session.step(FRAME)  # miss 1
    detector.detections = [det([10, 10, 30, 30])]
    for _ in range(3):
        session.step(FRAME)  # hit
    detector.detections = []
    states = [session.step(FRAME).state for _ in range(3)]  # miss 1 again, not 2
    assert states == [TRACKING] * 3


def test_tracker_failure_goes_lost_immediately() -> None:
    session, _ = make()
    session.begin(FRAME, [10, 10, 30, 30], 0.8, "detector")
    FakeTracker.fail = True
    result = session.step(FRAME)
    assert result.state == LOST and result.box is None


def test_recovery_from_lost_uses_highest_score_and_lost_interval() -> None:
    session, detector = make()
    session.begin(FRAME, [10, 10, 30, 30], 0.8, "detector")
    FakeTracker.fail = True
    session.step(FRAME)  # -> LOST
    FakeTracker.fail = False
    calls_before = detector.calls
    assert session.step(FRAME).state == LOST and detector.calls == calls_before  # frame 1 of 2: no check
    assert session.step(FRAME).state == LOST and detector.calls == calls_before + 1  # checked, nothing found
    low, high = det([50, 50, 70, 70], 0.4), det([60, 20, 80, 40], 0.7)
    detector.detections = [low, high]
    assert session.step(FRAME).state == LOST  # not a check frame
    result = session.step(FRAME)
    assert (result.state, result.source, result.box, result.score) == (TRACKING, "detector", high.box, 0.7)
    follow = session.step(FRAME)
    assert follow.source == "tracker" and follow.box == high.box and follow.score == 0.7


def test_begin_lost_detects_on_the_first_frame() -> None:
    session, detector = make()
    detector.detections = [det([5, 5, 25, 25], 0.6)]
    result = session.begin_lost(FRAME)
    assert (result.state, result.source, result.box) == (TRACKING, "detector", [5, 5, 25, 25])

    session, detector = make()
    assert session.begin_lost(FRAME).state == LOST and detector.calls == 1


def test_redetect_disabled_never_calls_detector_and_lost_is_final() -> None:
    FakeTracker.instances, FakeTracker.drift, FakeTracker.fail = [], 1, False
    detector = FakeDetector()
    detector.detections = [det([70, 70, 90, 90], 0.99)]
    params = SessionParams(redetect_interval=3, lost_redetect_interval=2, redetect_enabled=False)
    session = TrackingSession(FakeTracker, detector, params)
    session.begin(FRAME, [10, 10, 30, 30], 0.8, "detector")
    results = [session.step(FRAME) for _ in range(10)]
    assert detector.calls == 0 and all(r.source == "tracker" and r.score == 0.8 for r in results)
    assert results[-1].box == [20, 10, 40, 30]  # the tracker alone moved the box
    FakeTracker.fail = True
    assert session.step(FRAME).state == LOST
    FakeTracker.fail = False
    assert all(session.step(FRAME).state == LOST for _ in range(10)) and detector.calls == 0
