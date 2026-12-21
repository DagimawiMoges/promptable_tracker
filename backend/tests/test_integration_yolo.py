"""Real YOLO + ByteTrack on a short video made from a real photo (Ultralytics' bus.jpg, which
ships inside the ultralytics package: people and a bus).

Skipped unless ultralytics is installed and a .pt is available: set TRACKER_TEST_YOLO_MODEL to
your model, or put one in backend/models/. With a custom model that does not know "person" or
"bus" the class checks are skipped, but the API path is still exercised."""
import os
from pathlib import Path

import cv2
import pytest
from fastapi.testclient import TestClient

ultralytics = pytest.importorskip("ultralytics")

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.multi_tracker import YoloMultiTracker, find_weights  # noqa: E402
from tests.fakes import FixedTranscriber, RedBlobDetector  # noqa: E402

BACKEND = Path(__file__).resolve().parents[1]
WEIGHTS = (Path(os.environ["TRACKER_TEST_YOLO_MODEL"]) if os.environ.get("TRACKER_TEST_YOLO_MODEL")
           else find_weights(None, BACKEND / "models"))
pytestmark = pytest.mark.skipif(WEIGHTS is None or not WEIGHTS.is_file(), reason="no YOLO .pt available")
FRAMES = 30


@pytest.fixture(scope="module")
def video_path(tmp_path_factory) -> Path:
    """A slow pan across bus.jpg (810x1080): the people and the bus move a few pixels per frame."""
    image = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    path = tmp_path_factory.mktemp("video") / "bus_pan.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 640))
    for i in range(FRAMES):
        x, y = i * 5, 200 + i * 4
        out.write(cv2.resize(image[y : y + 760, x : x + 660], (640, 640)))
    out.release()
    return path


def test_real_yolo_tracks_people_and_the_bus(tmp_path: Path, video_path: Path) -> None:
    tracker = YoloMultiTracker(WEIGHTS, "cpu")
    app = create_app(Settings(upload_dir=tmp_path), detector=RedBlobDetector(), transcriber=FixedTranscriber(),
                     multi_tracker=tracker)
    with TestClient(app) as client:
        settings = client.get("/api/settings").json()
        assert settings["yolo_available"] and settings["yolo_classes"] == tracker.names
        with video_path.open("rb") as f:
            vid = client.post("/api/videos", files={"file": ("bus.avi", f, "video/x-msvideo")}).json()["video_id"]
        messages = []
        with client.websocket_connect(f"/api/ws/track-all/{vid}") as ws:
            ws.send_json({"action": "start", "from_frame": 0, "conf": 0.3, "classes": settings["yolo_default_classes"]})
            while "frame_index" in (message := ws.receive_json()):
                messages.append(message)
            assert message == {"done": True}

    assert [m["frame_index"] for m in messages] == list(range(FRAMES))
    if not {"person", "bus"} <= set(tracker.names):
        pytest.skip("model has no 'person'/'bus' classes: API path checked, detection quality not")
    labels = {o["label"] for m in messages for o in m["objects"]}
    assert {"person", "bus"} <= labels
    # Stable IDs: the bus keeps one ID on (nearly) every frame.
    bus_ids = [o["id"] for m in messages for o in m["objects"] if o["label"] == "bus"]
    most_common = max(set(bus_ids), key=bus_ids.count)
    assert bus_ids.count(most_common) >= FRAMES - 2
    # People: a handful of IDs, not a new ID on every frame.
    person_ids = {o["id"] for m in messages for o in m["objects"] if o["label"] == "person"}
    assert 2 <= len(person_ids) <= 8


def test_command_line_script_writes_video_and_json(tmp_path: Path, video_path: Path) -> None:
    import json
    import subprocess
    import sys

    out, boxes = tmp_path / "tracked.avi", tmp_path / "tracks.json"
    result = subprocess.run(
        [sys.executable, "scripts/track_all.py", str(video_path), "--model", str(WEIGHTS), "--device", "cpu",
         "--out", str(out), "--json", str(boxes)],
        cwd=BACKEND, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "Unique objects" in result.stdout
    frames = json.loads(boxes.read_text())
    assert sorted(frames, key=int) == [str(i) for i in range(FRAMES)]
    reader = cv2.VideoCapture(str(out))
    assert int(reader.get(cv2.CAP_PROP_FRAME_COUNT)) == FRAMES
    reader.release()
