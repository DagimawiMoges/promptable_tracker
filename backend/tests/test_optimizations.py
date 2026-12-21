"""Performance changes keep behaviour identical: prefetched decoding, the frame / feature caches,
upload de-duplication and partial top-k ranking."""
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.detector import Detector
from app.image_search import ImageCorpusIndex
from app.main import create_app
from app.video import FrameReader, PrefetchReader
from tests.fakes import ColorHistogramEmbedder, FixedTranscriber, RedBlobDetector
from tests.make_video import write as write_video
from tests.tiny_owlv2 import build_tiny_owlv2


@pytest.fixture(scope="module")
def video_path(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("video") / "ball.avi"
    write_video(path)
    return path


# ---- PrefetchReader -----------------------------------------------------------------


def test_prefetch_reader_yields_the_same_frames_in_order(video_path: Path) -> None:
    with FrameReader(video_path) as plain:
        expected = [plain.read(i) for i in range(30, 240)]
    got = []
    with PrefetchReader(video_path, 30, 240, depth=4) as reader:
        while (item := reader.next()) is not None:
            got.append(item)
        assert reader.next() is None  # stays at the end
    assert [i for i, _ in got] == list(range(30, 240))
    assert all(np.array_equal(a, f) for a, (_, f) in zip(expected, got))


def test_prefetch_reader_stops_at_undecodable_frames(video_path: Path) -> None:
    with PrefetchReader(video_path, 235, 300) as reader:  # container has 240 frames
        indices = []
        while (item := reader.next()) is not None:
            indices.append(item[0])
    assert indices == [235, 236, 237, 238, 239]


def test_prefetch_reader_close_early_does_not_hang(video_path: Path) -> None:
    reader = PrefetchReader(video_path, 0, 240, depth=2)
    assert reader.next()[0] == 0
    reader.close()  # the decoder thread is blocked on a full queue: must still exit
    assert not reader._thread.is_alive()
    assert reader.next() is None


# ---- OWLv2 caches ----------------------------------------------------------------------


def test_detector_reuses_vision_pass_for_the_same_frame() -> None:
    model, processor = build_tiny_owlv2()
    detector = Detector(model, processor, device="cpu")
    calls = 0
    embedder = detector.model.image_embedder

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return embedder(*args, **kwargs)

    detector.model.image_embedder = counting
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 255, (60, 100, 3), dtype=np.uint8)
    query = detector.embed_text(["cat"])
    first = detector.detect(frame, query, 0.0)
    again = detector.detect(frame.copy(), query, 0.0)  # same pixels, different array
    other_query = detector.detect(frame, detector.embed_text(["dog"]), 0.0)
    assert calls == 1
    assert again == first
    assert other_query.detections and other_query != first
    detector.detect(rng.integers(0, 255, (60, 100, 3), dtype=np.uint8), query, 0.0)  # new frame
    assert calls == 2
    assert detector.embed_text(["cat"]) is query  # text prompt embedded once


# ---- uploads ---------------------------------------------------------------------------


def test_same_video_uploaded_twice_is_stored_once(tmp_path: Path, video_path: Path) -> None:
    upload_dir = tmp_path / "uploads"
    app = create_app(Settings(upload_dir=upload_dir), detector=RedBlobDetector(), transcriber=FixedTranscriber())
    with TestClient(app) as client:
        ids = []
        for name in ("ball.avi", "copy.avi"):
            with video_path.open("rb") as f:
                response = client.post("/api/videos", files={"file": (name, f, "video/x-msvideo")})
            assert response.status_code == 200, response.text
            ids.append(response.json()["video_id"])
        assert ids[0] != ids[1]
        assert len(list(upload_dir.iterdir())) == 1  # one copy, no leftover .part file
        for video_id in ids:
            assert client.get(f"/api/videos/{video_id}/frames/10").status_code == 200
        assert client.post("/api/videos", files={"file": ("x.mp4", b"not a video", "video/mp4")}).status_code == 415
        assert len(list(upload_dir.iterdir())) == 1  # the rejected file was removed


# ---- image search ------------------------------------------------------------------------


def test_top_k_ranking_matches_full_sort(tmp_path: Path) -> None:
    index = ImageCorpusIndex(embedder=ColorHistogramEmbedder(), index_dir=None)
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(500, 16)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    from app.image_search import IndexedImage

    index._entries = [IndexedImage(str(i), f"{i}.jpg", f"{i}.jpg", "upload", tmp_path / f"{i}.jpg", 1, 1, 1, 1)
                      for i in range(500)]
    index._vectors = vectors
    query = rng.normal(size=16).astype(np.float32)
    scores = vectors @ (query / np.linalg.norm(query))
    full = [str(i) for i in np.argsort(-scores)]
    assert [h.image.id for h in index._rank(query, 10, -1.0)] == full[:10]
    assert [h.image.id for h in index._rank(query, 10, -1.0, exclude_id=full[0])] == full[1:11]
    assert [h.image.id for h in index._rank(query, 1000, -1.0)] == full
    cut = float(scores[int(full[5])])
    assert [h.image.id for h in index._rank(query, 10, cut)] == full[:6]
