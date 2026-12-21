"""HTTP + WebSocket API with the real app, a real synthetic video, the real CSRT tracker
and a fake (colour-threshold) detector, so no model weights are needed."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.boxes import iou
from app.config import Settings
from app.main import create_app
from tests.fakes import FixedTranscriber, RedBlobDetector
from tests.make_video import write as write_video


@pytest.fixture(scope="module")
def video_path(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("video") / "ball.avi"  # MJPG: needs no ffmpeg binary
    write_video(path)
    return path


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    settings = Settings(upload_dir=tmp_path_factory.mktemp("uploads"), max_upload_mb=5, redetect_enabled=True)
    app = create_app(settings, detector=RedBlobDetector(), transcriber=FixedTranscriber("Find the red ball."))
    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="module")
def video(client: TestClient, video_path: Path) -> dict:
    with video_path.open("rb") as f:
        response = client.post("/api/videos", files={"file": ("ball.avi", f, "video/x-msvideo")})
    assert response.status_code == 200, response.text
    return response.json()


def track(client: TestClient, target_id: str, from_frame: int) -> list[dict]:
    messages = []
    with client.websocket_connect(f"/api/ws/track/{target_id}") as ws:
        ws.send_json({"action": "start", "from_frame": from_frame})
        while True:
            message = ws.receive_json()
            if "frame_index" not in message:
                assert message == {"done": True}
                return messages
            messages.append(message)


def test_upload_returns_metadata(video: dict, client: TestClient) -> None:
    assert (video["width"], video["height"], video["frame_count"]) == (640, 360, 240)
    assert video["fps"] == pytest.approx(30)
    assert client.get(f"/api/videos/{video['video_id']}").json() == video


def test_video_file_supports_range_requests(video: dict, client: TestClient) -> None:
    response = client.get(f"/api/videos/{video['video_id']}/file", headers={"Range": "bytes=10-109"})
    assert response.status_code == 206
    assert len(response.content) == 100
    assert response.headers["content-range"].startswith("bytes 10-109/")


def test_upload_rejects_non_video_and_oversized_files(client: TestClient) -> None:
    assert client.post("/api/videos", files={"file": ("x.mp4", b"not a video", "video/mp4")}).status_code == 415
    big = client.post("/api/videos", files={"file": ("x.mp4", b"0" * (6 * 1024 * 1024), "video/mp4")})
    assert big.status_code == 413


def test_unknown_ids_return_404(client: TestClient) -> None:
    assert client.get("/api/videos/nope").status_code == 404
    assert client.post("/api/targets/nope/select", json={"candidate_index": 0}).status_code == 404


def test_text_target_returns_scored_candidates(video: dict, client: TestClient) -> None:
    response = client.post(
        f"/api/videos/{video['video_id']}/targets/text", json={"frame_index": 10, "text": "Find the red ball."}
    )
    body = response.json()
    assert response.status_code == 200
    assert body["mode"] == "text" and body["queries"] == ["red ball"] and body["selected_index"] == 0
    candidate = body["candidates"][0]
    assert len(candidate["box"]) == 4 and all(isinstance(v, int) for v in candidate["box"])
    assert 0 < candidate["score"] <= 1 and candidate["label"] == "red ball"


def test_text_target_nothing_found_is_not_an_error(video: dict, client: TestClient) -> None:
    body = client.post(
        f"/api/videos/{video['video_id']}/targets/text", json={"frame_index": 120, "text": "red ball"}
    ).json()  # frame 120: the ball is out of the frame
    assert body["candidates"] == [] and body["selected_index"] is None and body["best_score"] is not None


def test_text_target_validation(video: dict, client: TestClient) -> None:
    url = f"/api/videos/{video['video_id']}/targets/text"
    assert client.post(url, json={"frame_index": 10, "text": "find the"}).status_code == 422  # only command words
    assert client.post(url, json={"frame_index": 9999, "text": "ball"}).status_code == 422
    assert client.post(url, json={"frame_index": 10, "text": "ball", "threshold": 2}).status_code == 422


def test_threshold_is_applied(video: dict, client: TestClient) -> None:
    body = client.post(
        f"/api/videos/{video['video_id']}/targets/text", json={"frame_index": 10, "text": "ball", "threshold": 0.99}
    ).json()
    assert body["candidates"] == [] and body["threshold"] == 0.99 and body["best_score"] < 0.99


def test_box_target_and_select(video: dict, client: TestClient) -> None:
    url = f"/api/videos/{video['video_id']}/targets/box"
    body = client.post(url, json={"frame_index": 10, "box": [210, 215, 150, 150]}).json()  # corners unordered
    assert body["mode"] == "box" and body["candidates"][0]["box"] == [150, 150, 210, 215]
    assert client.post(url, json={"frame_index": 10, "box": [10, 10, 12, 50]}).status_code == 422  # too small
    select = f"/api/targets/{body['target_id']}/select"
    assert client.post(select, json={"candidate_index": 0}).json()["selected_index"] == 0
    assert client.post(select, json={"candidate_index": 1}).status_code == 422


def test_tracking_stream_follows_loses_and_recovers(video: dict, client: TestClient, video_path: Path) -> None:
    """The ball leaves the frame around frame 100 and re-enters around frame 150."""
    truth = json.loads(Path(str(video_path) + ".gt.json").read_text())
    target = client.post(
        f"/api/videos/{video['video_id']}/targets/box", json={"frame_index": 5, "box": [118, 170, 180, 235]}
    ).json()
    messages = track(client, target["target_id"], from_frame=5)

    assert [m["frame_index"] for m in messages] == list(range(5, 240))  # one message per frame, in order
    assert messages[0]["source"] == "user" and messages[0]["box"] == [118, 170, 180, 235]
    assert set(messages[0]) == {"frame_index", "box", "score", "state", "source"}
    assert {m["source"] for m in messages} == {"user", "tracker", "detector", None}

    by_frame = {m["frame_index"]: m for m in messages}
    assert all(by_frame[i]["state"] == "tracking" for i in range(5, 90))
    # Out of frame from 100 to 149. LOST is reached at the latest after MAX_MISSES empty detector
    # checks (3 x 15 frames), sooner if CSRT itself reports failure.
    assert all(by_frame[i]["state"] == "lost" and by_frame[i]["box"] is None for i in range(146, 150))
    assert all(by_frame[i]["state"] == "tracking" for i in range(175, 240))  # recovered
    overlaps = [iou(by_frame[i]["box"], truth[str(i)]) for i in list(range(30, 85)) + list(range(180, 235))]
    assert sum(overlaps) / len(overlaps) > 0.6


def test_tracking_from_other_frame_starts_with_detection(video: dict, client: TestClient) -> None:
    target = client.post(
        f"/api/videos/{video['video_id']}/targets/text", json={"frame_index": 10, "text": "red ball"}
    ).json()
    messages = track(client, target["target_id"], from_frame=30)
    assert messages[0]["frame_index"] == 30 and messages[0]["source"] == "detector" and messages[0]["box"]


def test_websocket_stop_and_errors(video: dict, client: TestClient) -> None:
    target = client.post(
        f"/api/videos/{video['video_id']}/targets/text", json={"frame_index": 10, "text": "red ball"}
    ).json()
    with client.websocket_connect(f"/api/ws/track/{target['target_id']}") as ws:
        ws.send_json({"action": "start", "from_frame": 10})
        assert ws.receive_json()["frame_index"] == 10
        ws.send_json({"action": "stop"})
        while "stopped" not in (message := ws.receive_json()):
            assert "frame_index" in message
        ws.send_json({"action": "dance"})
        assert "error" in ws.receive_json()
        ws.send_json({"action": "start", "from_frame": 99999})
        assert "error" in ws.receive_json()
    with client.websocket_connect("/api/ws/track/nope") as ws:
        assert "error" in ws.receive_json()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_voice_target_gives_same_candidates_as_text(video: dict, client: TestClient) -> None:
    webm = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=300:duration=1",
         "-c:a", "libopus", "-f", "webm", "pipe:1"],
        capture_output=True, check=True,
    ).stdout
    base = f"/api/videos/{video['video_id']}/targets"
    voice = client.post(f"{base}/voice", files={"audio": ("cmd.webm", webm, "audio/webm")}, data={"frame_index": "10"})
    assert voice.status_code == 200, voice.text
    text = client.post(f"{base}/text", json={"frame_index": 10, "text": "Find the red ball."}).json()
    body = voice.json()
    assert body["mode"] == "voice" and body["transcript"] == "Find the red ball."
    assert body["queries"] == text["queries"] and body["candidates"] == text["candidates"]

    bad = client.post(f"{base}/voice", files={"audio": ("cmd.webm", b"garbage", "audio/webm")}, data={"frame_index": "10"})
    assert bad.status_code == 400


def test_voice_without_ffmpeg_returns_clear_503(video: dict, client: TestClient, monkeypatch) -> None:
    monkeypatch.setattr("app.speech.shutil.which", lambda name: None)
    response = client.post(
        f"/api/videos/{video['video_id']}/targets/voice",
        files={"audio": ("cmd.webm", b"abc", "audio/webm")}, data={"frame_index": "10"},
    )
    assert response.status_code == 503 and "ffmpeg" in response.json()["detail"]


def test_every_route_is_documented(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    for path, methods in schema["paths"].items():
        for method, operation in methods.items():
            assert operation.get("description"), f"{method} {path} has no description"


def test_tracker_only_mode_runs_detector_once(tmp_path, video_path: Path) -> None:
    """Default settings (REDETECT_ENABLED off): one detection to pick the target, then CSRT only."""
    detector = RedBlobDetector()
    app = create_app(Settings(upload_dir=tmp_path), detector=detector, transcriber=FixedTranscriber())
    with TestClient(app) as client:
        with video_path.open("rb") as f:
            video = client.post("/api/videos", files={"file": ("ball.avi", f)}).json()
        target = client.post(
            f"/api/videos/{video['video_id']}/targets/text", json={"frame_index": 5, "text": "red ball"}
        ).json()
        assert detector.calls == 1
        messages = track(client, target["target_id"], from_frame=5)
    assert detector.calls == 1  # no further OWLv2 calls during tracking
    assert len(messages) == 235 and messages[0]["source"] == "detector"
    assert {m["source"] for m in messages[1:]} <= {"tracker", None}
    assert all(m["state"] == "tracking" for m in messages[:80])


def test_video_folder_is_off_by_default(client: TestClient) -> None:
    assert client.get("/api/settings").json()["library_available"] is False
    assert client.get("/api/library").json() == []
    assert client.post("/api/library/open", json={"name": "ball.avi"}).status_code == 404


def test_video_folder_lists_and_opens_videos_in_place(tmp_path, video_path: Path) -> None:
    folder = tmp_path / "drive"
    folder.mkdir()
    shutil.copy(video_path, folder / "my clip.avi")
    (folder / "notes.txt").write_text("not a video")
    (folder / "broken.mp4").write_bytes(b"not really a video")
    (tmp_path / "secret.avi").write_bytes(b"outside the folder")
    upload_dir = tmp_path / "uploads"
    settings = Settings(upload_dir=upload_dir, video_dir=folder)
    app = create_app(settings, detector=RedBlobDetector(), transcriber=FixedTranscriber("x"))
    with TestClient(app) as client:
        assert client.get("/api/settings").json()["library_available"] is True
        listed = client.get("/api/library").json()
        assert [v["name"] for v in listed] == ["broken.mp4", "my clip.avi"]  # videos only, sorted

        meta = client.post("/api/library/open", json={"name": "my clip.avi"}).json()
        assert (meta["width"], meta["height"], meta["frame_count"]) == (640, 360, 240)
        assert client.get(f"/api/videos/{meta['video_id']}/frames/0").status_code == 200
        assert client.get(f"/api/videos/{meta['video_id']}/file").content == (folder / "my clip.avi").read_bytes()
        assert list(upload_dir.iterdir()) == []  # read in place, nothing copied

        target = client.post(f"/api/videos/{meta['video_id']}/targets/text", json={"frame_index": 0, "text": "ball"}).json()
        assert target["selected_index"] == 0
        assert len(track(client, target["target_id"], 0)) == 240  # tracking works on a folder video

        assert client.post("/api/library/open", json={"name": "broken.mp4"}).status_code == 415
        for name in ["notes.txt", "../secret.avi", "missing.mp4", str(tmp_path / "secret.avi")]:
            assert client.post("/api/library/open", json={"name": name}).status_code == 404, name


def test_video_folder_cache_copies_once_and_evicts_old_copies(tmp_path, video_path: Path) -> None:
    folder, cache = tmp_path / "drive", tmp_path / "ram"
    folder.mkdir()
    for name in ["a.avi", "b.avi"]:
        shutil.copy(video_path, folder / name)
    size_gb = video_path.stat().st_size / 1e9
    settings = Settings(upload_dir=tmp_path / "uploads", video_dir=folder, video_cache_dir=cache,
                        video_cache_max_gb=size_gb * 1.5)  # room for one copy only
    app = create_app(settings, detector=RedBlobDetector(), transcriber=FixedTranscriber("x"))
    with TestClient(app) as client:
        a = client.post("/api/library/open", json={"name": "a.avi"}).json()
        assert [f.name for f in cache.iterdir()] == ["a.avi"]
        inode = (cache / "a.avi").stat().st_ino
        a2 = client.post("/api/library/open", json={"name": "a.avi"}).json()
        assert (cache / "a.avi").stat().st_ino == inode  # reused, not copied again
        assert client.get(f"/api/videos/{a2['video_id']}/file").content == video_path.read_bytes()

        target = client.post(f"/api/videos/{a2['video_id']}/targets/text", json={"frame_index": 0, "text": "ball"}).json()
        assert len(track(client, target["target_id"], 0)) == 240  # tracking reads the cached copy

        b = client.post("/api/library/open", json={"name": "b.avi"}).json()
        assert sorted(f.name for f in cache.iterdir()) == ["b.avi"]  # a.avi evicted to make room
        assert client.get(f"/api/videos/{a['video_id']}").status_code == 404  # its ids are gone too
        assert client.get(f"/api/videos/{b['video_id']}/frames/0").status_code == 200


def test_video_folder_cache_rejects_a_video_bigger_than_the_cache(tmp_path, video_path: Path) -> None:
    folder = tmp_path / "drive"
    folder.mkdir()
    shutil.copy(video_path, folder / "big.avi")
    settings = Settings(upload_dir=tmp_path / "uploads", video_dir=folder, video_cache_dir=tmp_path / "ram",
                        video_cache_max_gb=0.000001)
    app = create_app(settings, detector=RedBlobDetector(), transcriber=FixedTranscriber("x"))
    with TestClient(app) as client:
        response = client.post("/api/library/open", json={"name": "big.avi"})
    assert response.status_code == 507 and "VIDEO_CACHE_MAX_GB" in response.json()["detail"]
