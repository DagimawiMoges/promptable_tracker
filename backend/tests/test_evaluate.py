"""evaluate.py with the fake detector: the measurement code runs and the numbers make sense."""
import json
from pathlib import Path

from app.config import Settings
from scripts.evaluate import evaluate, load_ground_truth
from tests.fakes import RedBlobDetector
from tests.make_video import write as write_video


def test_evaluate_reports_speed_and_accuracy(tmp_path: Path) -> None:
    video = tmp_path / "ball.avi"
    write_video(video)
    truth = load_ground_truth(Path(str(video) + ".gt.json"))
    report = evaluate(video, RedBlobDetector(), Settings(redetect_enabled=True), text="find the red ball", start_frame=5, truth=truth)

    assert report["frames_processed"] == 235
    assert report["end_to_end_fps"] > 0 and report["tracker_ms_per_frame"] > 0 and report["detector_ms_per_call"] > 0
    assert report["detector_calls"] >= 235 // 15
    assert report["frames_lost"] > 0 and report["frames_tracking"] > 150
    assert 0.5 < report["mean_iou"] <= 1 and 0.5 < report["share_iou_above_0.5"] <= 1


def test_ground_truth_csv(tmp_path: Path) -> None:
    path = tmp_path / "gt.csv"
    path.write_text("frame,x1,y1,x2,y2\n0,1,2,3,4\n1,,,,\n2,5.0,6,7,8\n")
    assert load_ground_truth(path) == {0: [1, 2, 3, 4], 1: None, 2: [5, 6, 7, 8]}
    as_json = tmp_path / "gt.json"
    as_json.write_text(json.dumps({"3": [1, 2, 3, 4], "4": None}))
    assert load_ground_truth(as_json) == {3: [1, 2, 3, 4], 4: None}
