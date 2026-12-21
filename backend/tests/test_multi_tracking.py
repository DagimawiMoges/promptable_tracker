"""People & vehicles mode: YOLO multi-object tracking over the WebSocket API.

Uses a fake (red-blob) multi-object tracker so no ultralytics / .pt file is needed; the real
YOLO path is covered by test_integration_yolo.py."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.multi_tracker import default_classes, find_weights, ultralytics_device
from tests.fakes import FixedTranscriber, RedBlobDetector, RedBlobMultiTracker
from tests.make_video import write as write_video


@pytest.fixture(scope="module")
def video_path(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("video") / "ball.avi"
    write_video(path)
    return path


@pytest.fixture(scope="module")
def multi() -> RedBlobMultiTracker:
    return RedBlobMultiTracker()


@pytest.fixture(scope="module")
def client(tmp_path_factory, multi):
    settings = Settings(upload_dir=tmp_path_factory.mktemp("uploads"), max_upload_mb=5)
    app = create_app(settings, detector=RedBlobDetector(), transcriber=FixedTranscriber(), multi_tracker=multi)
    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="module")
def video(client: TestClient, video_path: Path) -> dict:
    with video_path.open("rb") as f:
        return client.post("/api/videos", files={"file": ("ball.avi", f, "video/x-msvideo")}).json()


def track_all(client: TestClient, video_id: str, **start) -> list[dict]:
    messages = []
    with client.websocket_connect(f"/api/ws/track-all/{video_id}") as ws:
        ws.send_json({"action": "start", **start})
        while True:
            message = ws.receive_json()
            if "frame_index" not in message:
                assert message == {"done": True}, message
                return messages
            messages.append(message)


def test_settings_describe_the_yolo_model(client: TestClient) -> None:
    s = client.get("/api/settings").json()
    assert s["yolo_available"] is True and s["yolo_error"] is None
    assert s["yolo_model"] == "fake-red-blob.pt"
    assert s["yolo_classes"] == ["person", "car", "dog"]
    assert s["yolo_default_classes"] == ["person", "car"]  # people and vehicles only
    assert s["yolo_conf"] == 0.25 and s["yolo_tracker"] == "bytetrack.yaml"


def test_tracks_every_frame_with_stable_ids(client: TestClient, video: dict) -> None:
    """The ball is visible on frames 0-99, out of frame 100-149, back from 150."""
    messages = track_all(client, video["video_id"], from_frame=0, classes=["person", "car"])
    assert [m["frame_index"] for m in messages] == list(range(240))
    by_frame = {m["frame_index"]: m["objects"] for m in messages}
    first = by_frame[10][0]
    assert set(first) == {"id", "box", "score", "label"} and first["label"] == "car"
    assert all(isinstance(v, int) for v in first["box"]) and 0 < first["score"] <= 1
    # one object with the same ID the whole time it is visible
    assert {o["id"] for i in range(0, 95) for o in by_frame[i]} == {first["id"]}
    assert all(by_frame[i] == [] for i in range(105, 148))
    # when it comes back it is a new track (a new ID)
    returned = {o["id"] for i in range(160, 240) for o in by_frame[i]}
    assert len(returned) == 1 and first["id"] not in returned


def test_class_filter_and_start_frame(client: TestClient, video: dict) -> None:
    messages = track_all(client, video["video_id"], from_frame=200, classes=["person"])
    assert messages[0]["frame_index"] == 200 and len(messages) == 40
    assert all(m["objects"] == [] for m in messages)  # the fake only ever sees "car"


def test_each_run_starts_fresh(client: TestClient, video: dict, multi: RedBlobMultiTracker) -> None:
    before = multi.runs
    a = track_all(client, video["video_id"], from_frame=230)
    b = track_all(client, video["video_id"], from_frame=230)
    assert multi.runs == before + 2
    assert a == b and a[0]["objects"][0]["id"] == 1  # IDs restart at 1 in every run


def test_start_message_validation(client: TestClient, video: dict) -> None:
    with client.websocket_connect(f"/api/ws/track-all/{video['video_id']}") as ws:
        for bad in (
            {"from_frame": 99999},
            {"from_frame": 0, "conf": 2},
            {"from_frame": 0, "conf": True},
            {"from_frame": 0, "classes": []},
            {"from_frame": 0, "classes": ["airplane"]},
            {"from_frame": 0, "classes": "car"},
        ):
            ws.send_json({"action": "start", **bad})
            assert "error" in ws.receive_json(), bad
        ws.send_json({"action": "start", "from_frame": 0})
        assert ws.receive_json()["frame_index"] == 0
        ws.send_json({"action": "stop"})
        while "stopped" not in (message := ws.receive_json()):
            assert "frame_index" in message
    with client.websocket_connect("/api/ws/track-all/nope") as ws:
        assert "Unknown video_id" in ws.receive_json()["error"]


def test_without_a_yolo_model_the_mode_is_off_with_a_reason(tmp_path: Path, video_path: Path) -> None:
    settings = Settings(upload_dir=tmp_path / "up", yolo_model_dir=tmp_path / "no-models")
    app = create_app(settings, detector=RedBlobDetector(), transcriber=FixedTranscriber())
    with TestClient(app) as client:
        s = client.get("/api/settings").json()
        assert s["yolo_available"] is False and s["yolo_classes"] == []
        assert ".pt" in s["yolo_error"]
        with video_path.open("rb") as f:
            vid = client.post("/api/videos", files={"file": ("ball.avi", f, "video/x-msvideo")}).json()["video_id"]
        with client.websocket_connect(f"/api/ws/track-all/{vid}") as ws:
            assert ".pt" in ws.receive_json()["error"]
        # the single-object modes are unaffected
        assert client.post(f"/api/videos/{vid}/targets/text", json={"frame_index": 10, "text": "ball"}).status_code == 200


def test_a_broken_pt_file_is_reported_not_fatal(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    (models / "broken.pt").write_bytes(b"not a model")
    settings = Settings(upload_dir=tmp_path / "up", yolo_model_dir=models)
    app = create_app(settings, detector=RedBlobDetector(), transcriber=FixedTranscriber())
    with TestClient(app) as client:
        s = client.get("/api/settings").json()
        assert s["yolo_available"] is False and "broken.pt" in s["yolo_error"]


def test_default_classes() -> None:
    coco = ["person", "bicycle", "car", "dog", "traffic light", "truck"]
    assert default_classes(coco, None) == ["person", "bicycle", "car", "truck"]
    assert default_classes(["Pedestrian", "Car-Sedan", "sign"], None) == ["Pedestrian", "Car-Sedan"]
    assert default_classes(["cat", "dog"], None) == ["cat", "dog"]  # nothing matches: all
    assert default_classes(coco, "Dog, car") == ["dog", "car"]
    assert default_classes(coco, "unicorn") == ["person", "bicycle", "car", "truck"]


def test_find_weights_and_device(tmp_path: Path) -> None:
    assert find_weights(None, tmp_path / "missing") is None
    (tmp_path / "b.pt").write_bytes(b"")
    (tmp_path / "a.pt").write_bytes(b"")
    assert find_weights(None, tmp_path) == tmp_path / "a.pt"
    assert find_weights(Path("x/best.pt"), tmp_path) == Path("x/best.pt")
    assert [ultralytics_device(d) for d in ("cpu", "cuda", "cuda:1", "mps")] == ["cpu", "0", "1", "mps"]
