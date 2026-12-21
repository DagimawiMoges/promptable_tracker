"""Tests for multimodal image corpus search (indexing, disk caching, text/image/similar/voice API)."""
from __future__ import annotations

import io
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.image_search import ImageCorpusIndex, _l2_normalize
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
