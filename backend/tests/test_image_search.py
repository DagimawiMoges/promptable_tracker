"""Tests for multimodal image corpus search (indexing, disk caching, text/image/similar/voice API)."""
from __future__ import annotations

import io
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.image_search import (
    FrameInterval,
    ImageCorpusIndex,
    _l2_normalize,
    parse_extra_image_dirs,
    parse_frame_name,
)
from app.main import create_app
from tests.fakes import ColorHistogramEmbedder, FixedTranscriber, RedBlobDetector


def _png_bytes(rgb: tuple[int, int, int], size: tuple[int, int] = (48, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, rgb).save(buf, format="PNG")
    return buf.getvalue()


def _write_png(path: Path, rgb: tuple[int, int, int], size: tuple[int, int] = (48, 32)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes(rgb, size))
    return path


def test_l2_normalize_rejects_nan() -> None:
    with pytest.raises(ValueError, match="NaN"):
        _l2_normalize(np.array([[1.0, float("nan")]], dtype=np.float32))


def test_index_sync_caches_and_reuses_embeddings_across_restarts(tmp_path: Path) -> None:
    img_dir = tmp_path / "corpus"
    idx_dir = tmp_path / "index"
    _write_png(img_dir / "red_car.png", (240, 20, 20))
    _write_png(img_dir / "nested" / "blue_sky.png", (20, 30, 240))
    (img_dir / "notes.txt").write_text("ignore me")
    (img_dir / "broken.jpg").write_bytes(b"not an image")

    embedder = ColorHistogramEmbedder()
    index = ImageCorpusIndex(embedder=embedder, image_dir=img_dir, upload_dir=None, index_dir=idx_dir)
    assert index.count == 0
    assert index.pending_folder_count() == 3  # 2 valid + 1 broken .jpg

    stats = index.sync()
    assert stats.total_indexed == 2
    assert stats.newly_indexed == 2
    assert stats.reused == 0
    assert stats.failed == 1
    assert embedder.image_calls == 2
    assert index.dim == 4

    # Second sync with nothing changed should reuse cached vectors (0 new embed calls)
    stats2 = index.sync()
    assert stats2.total_indexed == 2
    assert stats2.newly_indexed == 0
    assert stats2.reused == 2
    assert embedder.image_calls == 2

    # Reload from disk into a fresh ImageCorpusIndex: zero embedder calls needed!
    embedder2 = ColorHistogramEmbedder()
    reloaded = ImageCorpusIndex(embedder=embedder2, image_dir=img_dir, upload_dir=None, index_dir=idx_dir)
    assert reloaded.count == 2
    assert reloaded.dim == 4
    assert embedder2.image_calls == 0

    hits = reloaded.search_text("a bright red car", top_k=2)
    assert [h.image.name for h in hits] == ["red_car.png", "blue_sky.png"]
    assert hits[0].score > hits[1].score

    # Adding a new image embeds ONLY the new file
    _write_png(img_dir / "green_tree.png", (20, 230, 25))
    stats3 = reloaded.sync()
    assert stats3.total_indexed == 3
    assert stats3.newly_indexed == 1
    assert stats3.reused == 2
    assert embedder2.image_calls == 1

    # Rebuild forces re-embedding all 3 images
    stats4 = reloaded.sync(rebuild=True)
    assert stats4.total_indexed == 3
    assert stats4.newly_indexed == 3
    assert stats4.reused == 0
    assert embedder2.image_calls == 4


def test_image_search_api_end_to_end(tmp_path: Path) -> None:
    folder = tmp_path / "drive_images"
    _write_png(folder / "crimson.png", (250, 10, 10), (64, 40))
    _write_png(folder / "ocean.png", (10, 20, 250), (64, 40))

    settings = Settings(
        upload_dir=tmp_path / "video_uploads",
        image_dir=folder,
        image_upload_dir=tmp_path / "img_uploads",
        image_index_dir=tmp_path / "img_index",
    )
    app = create_app(
        settings,
        detector=RedBlobDetector(),
        transcriber=FixedTranscriber("find the green leaf"),
        image_embedder=ColorHistogramEmbedder(),
    )

    with TestClient(app) as client:
        # Settings expose image search availability
        pub = client.get("/api/settings").json()
        assert pub["image_search_available"] is True
        assert pub["image_dir_configured"] is True
        assert pub["embedding_model"] == "fake-embeddinggemma-2"

        # Status before indexing shows 2 pending files
        st = client.get("/api/images/status").json()
        assert st["indexed_count"] == 0 and st["pending_count"] == 2

        # Index server folder
        idx_out = client.post("/api/images/index", json={"rebuild": False}).json()
        assert idx_out["total_indexed"] == 2 and idx_out["newly_indexed"] == 2 and idx_out["embedding_dim"] == 4

        # Upload a green image + a non-image (skipped)
        up = client.post(
            "/api/images/upload",
            files=[
                ("files", ("forest.png", _png_bytes((15, 240, 20)), "image/png")),
                ("files", ("bad.png", b"not-a-png", "image/png")),
            ],
        )
        assert up.status_code == 200, up.text
        up_body = up.json()
        assert len(up_body["added"]) == 1 and up_body["added"][0]["name"] == "forest.png"
        assert len(up_body["skipped"]) == 1
        assert up_body["total_indexed"] == 3
        forest_id = up_body["added"][0]["image_id"]

        # Full image & thumbnail serving
        assert client.get(f"/api/images/{forest_id}/file").status_code == 200
        thumb = client.get(f"/api/images/{forest_id}/thumb")
        assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"
        assert client.get("/api/images/does-not-exist/file").status_code == 404

        # Text search: blue should rank ocean.png #1
        res = client.post("/api/images/search/text", json={"query": "deep blue ocean", "top_k": 3}).json()
        assert res["mode"] == "text"
        assert res["hits"][0]["image"]["name"] == "ocean.png"
        ocean_id = res["hits"][0]["image"]["image_id"]

        # Image query search: red query image should rank crimson.png #1
        img_res = client.post(
            "/api/images/search/image",
            files={"file": ("query.png", _png_bytes((245, 5, 5)), "image/png")},
            data={"top_k": "2"},
        )
        assert img_res.status_code == 200, img_res.text
        assert img_res.json()["hits"][0]["image"]["name"] == "crimson.png"
        assert len(img_res.json()["hits"]) == 2

        # Reject invalid query image
        bad_q = client.post(
            "/api/images/search/image",
            files={"file": ("bad.jpg", b"not an image", "image/jpeg")},
        )
        assert bad_q.status_code == 415

        # Similar search excludes the query image itself
        sim = client.post(f"/api/images/search/similar/{forest_id}", json={"top_k": 5})
        assert sim.status_code == 200
        returned_ids = [h["image"]["image_id"] for h in sim.json()["hits"]]
        assert forest_id not in returned_ids and len(returned_ids) == 2

        # Deleting a folder image is forbidden (read-only), deleting an upload succeeds
        assert client.delete(f"/api/images/{ocean_id}").status_code == 403
        del_out = client.delete(f"/api/images/{forest_id}")
        assert del_out.status_code == 200 and del_out.json()["total_indexed"] == 2
        assert client.delete(f"/api/images/{forest_id}").status_code == 404


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_image_search_voice_endpoint(tmp_path: Path) -> None:
    folder = tmp_path / "imgs"
    _write_png(folder / "red.png", (245, 10, 10))
    _write_png(folder / "green.png", (10, 245, 10))
    settings = Settings(
        upload_dir=tmp_path / "video_uploads",
        image_dir=folder,
        image_upload_dir=tmp_path / "img_uploads",
        image_index_dir=tmp_path / "img_index",
    )
    app = create_app(
        settings,
        detector=RedBlobDetector(),
        transcriber=FixedTranscriber("show me the green forest"),
        image_embedder=ColorHistogramEmbedder(),
    )
    webm = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=300:duration=1",
         "-c:a", "libopus", "-f", "webm", "pipe:1"],
        capture_output=True, check=True,
    ).stdout
    with TestClient(app) as client:
        client.post("/api/images/index", json={})
        res = client.post(
            "/api/images/search/voice",
            files={"audio": ("q.webm", webm, "audio/webm")},
            data={"top_k": "2"},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["mode"] == "voice"
        assert body["transcript"] == "show me the green forest"
        assert body["hits"][0]["image"]["name"] == "green.png"


def test_parse_extra_image_dirs() -> None:
    parsed = parse_extra_image_dirs("coco=/tmp/val2017, /tmp/other, folder=/tmp/colliding, coco=/tmp/dup")
    assert [(label, str(p)) for label, p in parsed] == [
        ("coco", "/tmp/val2017"),
        ("other", "/tmp/other"),
        ("extra:folder", "/tmp/colliding"),
        ("coco_2", "/tmp/dup"),
    ]
    assert parse_extra_image_dirs(None) == []
    assert parse_extra_image_dirs(" , \n ") == []


def test_extra_dirs_checkpoint_resume_and_mtime_tolerance(tmp_path: Path) -> None:
    drive_dir = tmp_path / "drive_images"
    coco_dir = tmp_path / "coco_val"
    idx_dir = tmp_path / "index"
    _write_png(drive_dir / "mine.png", (240, 20, 20))
    for i in range(5):
        _write_png(coco_dir / f"00000{i}.png", (10, 20 + i * 30, 220))

    # First index only drive_dir
    base_embedder = ColorHistogramEmbedder()
    idx1 = ImageCorpusIndex(embedder=base_embedder, image_dir=drive_dir, index_dir=idx_dir)
    s1 = idx1.sync()
    assert s1.total_indexed == 1 and base_embedder.image_calls == 1

    # Add coco_dir with a failing embedder that crashes after 2 batches (batch_size=2, checkpoint_every=2)
    class FlakyEmbedder(ColorHistogramEmbedder):
        def __init__(self, fail_after: int) -> None:
            super().__init__()
            self.fail_after = fail_after

        def embed_images(self, images):
            if self.image_calls >= self.fail_after:
                raise RuntimeError("simulated Colab disconnect")
            return super().embed_images(images)

    flaky = FlakyEmbedder(fail_after=2)
    idx2 = ImageCorpusIndex(
        embedder=flaky,
        image_dir=drive_dir,
        extra_dirs={"coco": coco_dir},
        index_dir=idx_dir,
        batch_size=2,
        checkpoint_every=2,
    )
    with pytest.raises(RuntimeError, match="simulated Colab disconnect"):
        idx2.sync()

    # Reload after crash: 1 drive image + 2 checkpointed coco images should already be persisted!
    resume_embedder = ColorHistogramEmbedder()
    idx3 = ImageCorpusIndex(
        embedder=resume_embedder,
        image_dir=drive_dir,
        extra_dirs={"coco": coco_dir},
        index_dir=idx_dir,
        batch_size=2,
        checkpoint_every=2,
    )
    assert idx3.count == 3
    assert idx3.source_counts() == {"coco": 2, "folder": 1}

    # Touch mtime on an already-checkpointed coco file (simulating re-unzip in a fresh Colab runtime)
    touched = coco_dir / "000000.png"
    st = touched.stat()
    os.utime(touched, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))

    # Resume sync: should only embed the remaining 3 coco images (0 re-embeds for drive or touched coco)
    s3 = idx3.sync()
    assert s3.total_indexed == 6
    assert s3.newly_indexed == 3
    assert s3.reused == 3
    assert resume_embedder.image_calls == 3


def test_copied_image_dir_reuses_index_when_mtime_is_ignored(tmp_path: Path) -> None:
    drive_dir, local_dir, idx_dir = tmp_path / "drive", tmp_path / "local", tmp_path / "index"
    original = _write_png(drive_dir / "sub" / "red.png", (240, 20, 20))
    ImageCorpusIndex(embedder=ColorHistogramEmbedder(), image_dir=drive_dir, index_dir=idx_dir).sync()

    # Same images unpacked elsewhere, with other dates
    shutil.copytree(drive_dir, local_dir)
    st = original.stat()
    os.utime(local_dir / "sub" / "red.png", ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))

    strict = ImageCorpusIndex(embedder=ColorHistogramEmbedder(), image_dir=local_dir, index_dir=idx_dir)
    assert strict.count == 0

    embedder = ColorHistogramEmbedder()
    copy = ImageCorpusIndex(
        embedder=embedder, image_dir=local_dir, index_dir=idx_dir, image_dir_ignore_mtime=True
    )
    assert copy.count == 1 and copy.pending_folder_count() == 0
    assert copy.sync().reused == 1 and embedder.image_calls == 0

    # The saved index still fits the original folder
    back = ImageCorpusIndex(embedder=ColorHistogramEmbedder(), image_dir=drive_dir, index_dir=idx_dir)
    assert back.count == 1 and back.pending_folder_count() == 0


def test_parse_frame_name() -> None:
    assert parse_frame_name("Oturum_1_frame_000123.webp") == ("Oturum_1_frame_*", 123)
    assert parse_frame_name("frame_000007.webp") == ("frame_*", 7)
    assert parse_frame_name("frame_001125_3.webp") == ("frame_*_3", 1125)
    assert parse_frame_name("day1/frame_000002.jpg") == ("day1/frame_*", 2)
    assert parse_frame_name("bird1/000004.jpg") == ("bird1/*", 4)
    assert parse_frame_name("000000000139.jpg") is None  # COCO: a photo, not a frame
    assert parse_frame_name("Referans_Nesne_01.jpg") is None


def test_search_in_frame_interval(tmp_path: Path) -> None:
    folder = tmp_path / "drive"
    for i in range(10):
        _write_png(folder / f"Oturum_1_frame_{i:06d}.png", (240, 10, 10))
        _write_png(folder / f"frame_{i:06d}_2.png", (240, 10, 10))
    _write_png(folder / "Referans_Nesne_01.png", (255, 0, 0))
    settings = Settings(
        upload_dir=tmp_path / "video_uploads",
        image_dir=folder,
        image_upload_dir=tmp_path / "img_uploads",
        image_index_dir=tmp_path / "img_index",
    )
    app = create_app(
        settings,
        detector=RedBlobDetector(),
        transcriber=FixedTranscriber("red"),
        image_embedder=ColorHistogramEmbedder(),
    )

    with TestClient(app) as client:
        client.post("/api/images/index", json={})
        videos = client.get("/api/images/status").json()["videos"]
        assert [(v["name"], v["frame_count"], v["last_frame"]) for v in videos] == [
            ("Oturum_1_frame_*", 10, 9), ("frame_*_2", 10, 9),
        ]

        def search(**interval):
            res = client.post("/api/images/search/text", json={"query": "red", "top_k": 50, "interval": interval})
            assert res.status_code == 200, res.text
            return res.json()

        assert search()["searched_count"] == 21  # no interval: everything, reference picture included

        out = search(video="Oturum_1_frame_*", frame_from=3, frame_to=5)
        assert out["searched_count"] == 3
        assert sorted(h["image"]["frame"] for h in out["hits"]) == [3, 4, 5]
        assert {h["image"]["video"] for h in out["hits"]} == {"Oturum_1_frame_*"}

        assert search(frame_from=8)["searched_count"] == 4  # both videos, to the end
        assert search(frame_from=100)["hits"] == []
        bad = client.post("/api/images/search/text", json={"query": "red", "interval": {"frame_from": 5, "frame_to": 3}})
        assert bad.status_code == 422

        by_image = client.post(
            "/api/images/search/image",
            files={"file": ("q.png", _png_bytes((245, 5, 5)), "image/png")},
            data={"top_k": "50", "interval": '{"video": "frame_*_2", "frame_to": 1}'},
        ).json()
        assert sorted(h["image"]["frame"] for h in by_image["hits"]) == [0, 1]

        ref = out["hits"][0]["image"]["image_id"]
        similar = client.post(f"/api/images/search/similar/{ref}", json={"interval": {"frame_from": 9}, "top_k": 50}).json()
        assert [h["image"]["frame"] for h in similar["hits"]] == [9, 9]


def test_dataset_with_its_own_index(tmp_path: Path) -> None:
    folder, uav = tmp_path / "drive", tmp_path / "uav"
    main_idx, uav_idx = tmp_path / "index", tmp_path / "index_uav"
    for i in range(31):
        _write_png(folder / f"frame_{i:06d}.png", (240, 10, 10))
    for i in range(1, 62, 3):
        _write_png(uav / "bird1" / f"{i:06d}.png", (240, 10, 10))

    # Indexed separately, as the UAV123 notebook does
    ImageCorpusIndex(embedder=ColorHistogramEmbedder(), image_dir=folder, index_dir=main_idx).sync()
    ImageCorpusIndex(embedder=ColorHistogramEmbedder(), extra_dirs=[("uav123", uav)], index_dir=uav_idx).sync()
    uav_before = (uav_idx / "index_meta.json").read_bytes()

    embedder = ColorHistogramEmbedder()
    both = ImageCorpusIndex(
        embedder=embedder, image_dir=folder, index_dir=main_idx,
        extra_dirs=[("uav123", uav)], extra_index_dirs=[("uav123", uav_idx)],
    )
    assert both.source_counts() == {"folder": 31, "uav123": 21}
    assert both.sync().newly_indexed == 0 and embedder.image_calls == 0
    assert '"uav123"' not in (main_idx / "index_meta.json").read_text()

    # Some of its images are gone in this session: the separate index must not shrink
    for i in range(1, 31, 3):
        (uav / "bird1" / f"{i:06d}.png").unlink()
    fewer = ImageCorpusIndex(
        embedder=embedder, image_dir=folder, index_dir=main_idx,
        extra_dirs=[("uav123", uav)], extra_index_dirs=[("uav123", uav_idx)],
    )
    assert fewer.source_counts() == {"folder": 31, "uav123": 11}
    fewer.sync()
    assert (uav_idx / "index_meta.json").read_bytes() == uav_before

    # The same time means other frames at another frame rate
    interval = FrameInterval(first_time=1.0, last_time=2.0, fps={"folder": 10, "uav123": 30})
    found = {(e.source, parse_frame_name(e.rel_path)[1]) for e in both.list_images() if interval.contains(e)}
    assert found == {("folder", n) for n in range(10, 21)} | {("uav123", n) for n in range(31, 61, 3)}


def test_image_search_pagination_and_extra_dirs_api(tmp_path: Path) -> None:
    folder = tmp_path / "drive"
    coco = tmp_path / "coco"
    _write_png(folder / "a.png", (240, 10, 10))
    for i in range(4):
        _write_png(coco / f"img_{i}.png", (10, 10, 200 + i * 10))

    settings = Settings(
        upload_dir=tmp_path / "video_uploads",
        image_dir=folder,
        extra_image_dirs=f"coco={coco}",
        image_upload_dir=tmp_path / "img_uploads",
        image_index_dir=tmp_path / "img_index",
    )
    app = create_app(
        settings,
        detector=RedBlobDetector(),
        transcriber=FixedTranscriber("blue"),
        image_embedder=ColorHistogramEmbedder(),
    )

    with TestClient(app) as client:
        st0 = client.get("/api/images/status").json()
        assert st0["pending_count"] == 5 and st0["indexed_count"] == 0

        idx = client.post("/api/images/index", json={}).json()
        assert idx["total_indexed"] == 5

        # Paginated /status
        page1 = client.get("/api/images/status?offset=0&limit=2").json()
        assert page1["indexed_count"] == 5
        assert page1["sources"] == {"coco": 4, "folder": 1}
        assert page1["has_more"] is True
        assert len(page1["images"]) == 2

        # Fast status: no folder scan; the pending count has its own endpoint
        fast = client.get("/api/images/status?limit=2&check_pending=false").json()
        assert fast["pending_count"] is None and len(fast["images"]) == 2
        assert client.get("/api/images/pending").json() == {"pending_count": 0}

        # Paginated /list
        page2 = client.get("/api/images/list?offset=2&limit=2").json()
        assert page2["total"] == 5 and page2["has_more"] is True and len(page2["images"]) == 2

        page3 = client.get("/api/images/list?offset=4&limit=2").json()
        assert page3["total"] == 5 and page3["has_more"] is False and len(page3["images"]) == 1

        # Source filter & read-only protection on extra dataset
        coco_only = client.get("/api/images/list?source=coco&limit=10").json()
        assert coco_only["total"] == 4
        assert all(img["source"] == "coco" for img in coco_only["images"])
        assert client.delete(f"/api/images/{coco_only['images'][0]['image_id']}").status_code == 403
