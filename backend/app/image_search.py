"""Multimodal image corpus search powered by EmbeddingGemma 2 (Gemma 4 architecture).

Indexes a folder of images (e.g. Google Drive on Colab via ``TRACKER_IMAGE_DIR``) and/or
images uploaded through the browser into a shared 768-dimensional L2-normalized vector
space (``google/embeddinggemma-2``). Queries can be text, voice (transcribed via the
existing Whisper transcriber), or another image (image-to-image similarity search).

Vectors and metadata are cached on disk (``index_meta.json`` + ``index_vectors.npz``) so
already-indexed images are not re-embedded on server restarts. ``sentence-transformers``
is imported lazily so the rest of the app works without it installed.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import logging
import os
import re
import stat
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Mapping, Protocol

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger("uvicorn.error")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
INDEX_VERSION = 1
META_FILENAME = "index_meta.json"
VECTORS_FILENAME = "index_vectors.npz"
STAT_WORKERS = 16  # parallel file checks: each one is a slow round trip on a Google Drive mount
THUMB_CACHE_SIZE = 1024  # rendered thumbnails kept in memory (roughly 20-40 KB each)


@dataclass(frozen=True)
class IndexedImage:
    id: str
    name: str
    rel_path: str
    source: str  # "folder" | "upload"
    path: Path
    width: int
    height: int
    size: int
    mtime_ns: int


# "Oturum_1_frame_000123", "frame_000123", "frame_000123_2" (the last number tells videos apart)
_FRAME_NAME = re.compile(r"^(?P<before>.*frame[_-]?)(?P<number>\d+)(?P<after>(?:[_-]\d+)?)$", re.IGNORECASE)


@lru_cache(maxsize=200_000)
def parse_frame_name(rel_path: str) -> tuple[str, int] | None:
    """Split a video frame's file name into (video, frame number); ``None`` for any other image.

    The video is named by the part all its frames share, with ``*`` for the number:
    ``Oturum_1_frame_000123.webp`` -> ``("Oturum_1_frame_*", 123)``. Datasets with one folder per video
    use plain numbers: ``bird1/000001.jpg`` -> ``("bird1/*", 1)``.
    """
    path = PurePosixPath(rel_path)
    match = _FRAME_NAME.match(path.stem)
    if match is not None:
        video = (path.parent / f"{match['before']}*{match['after']}").as_posix()
        return video, int(match["number"])
    if len(path.parts) > 1 and path.stem.isascii() and path.stem.isdigit():
        return f"{path.parent.as_posix()}/*", int(path.stem)
    return None


@dataclass(frozen=True)
class FrameInterval:
    """Part of the corpus to search. Every limit is optional and inclusive.

    ``source`` is a collection ("folder", "uav123", ...). Times are in seconds and need ``fps``, the frame
    rate of each source, because file names only hold frame numbers.
    """

    source: str | None = None
    video: str | None = None
    first: int | None = None
    last: int | None = None
    first_time: float | None = None
    last_time: float | None = None
    fps: Mapping[str, float] = field(default_factory=dict)

    def contains(self, entry: IndexedImage) -> bool:
        if self.source is not None and entry.source != self.source:
            return False
        if self.video is None and all(
            limit is None for limit in (self.first, self.last, self.first_time, self.last_time)
        ):
            return True
        parsed = parse_frame_name(entry.rel_path)
        if parsed is None:
            return False
        video, frame = parsed
        if self.video is not None and video != self.video:
            return False
        if (self.first is not None and frame < self.first) or (self.last is not None and frame > self.last):
            return False
        if self.first_time is None and self.last_time is None:
            return True
        fps = self.fps.get(entry.source)
        if not fps:
            return False
        seconds = frame / fps
        margin = 1e-6  # absorbs rounding
        return (self.first_time is None or seconds >= self.first_time - margin) and (
            self.last_time is None or seconds <= self.last_time + margin
        )


@dataclass(frozen=True)
class FrameVideo:
    """One video in the corpus, known only from its frames' file names."""

    source: str
    name: str
    frame_count: int
    first_frame: int
    last_frame: int


@dataclass(frozen=True)
class SearchHit:
    image: IndexedImage
    score: float


@dataclass(frozen=True)
class IndexStats:
    total_indexed: int
    newly_indexed: int
    reused: int
    removed: int
    failed: int
    elapsed_seconds: float


class ImageEmbedderLike(Protocol):
    """Minimal interface for a multimodal image+text embedder (lets tests plug in a fake)."""

    model_name: str
    loaded: bool

    def embed_images(self, images: list[Image.Image]) -> np.ndarray: ...

    def embed_text_query(self, text: str) -> np.ndarray: ...

    def embed_image_query(self, image: Image.Image) -> np.ndarray: ...


class ImageSearchUnavailableError(RuntimeError):
    """Raised when sentence-transformers or the embedding model cannot be loaded."""


def sentence_transformers_available() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if not np.all(np.isfinite(arr)):
        raise ValueError(
            "Embedding model produced NaN or Inf values. On CUDA GPUs without native bfloat16 "
            "(such as T4), ensure float32 is used rather than float16."
        )
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (arr / norms).astype(np.float32)


def _prepare_rgb(image: Image.Image) -> Image.Image:
    return ImageOps.exif_transpose(image).convert("RGB")


def _pick_dtype(device: str):
    """Choose a numerically safe dtype for EmbeddingGemma 2.

    EmbeddingGemma 2 can produce NaN outputs in float16 due to sliding-window attention,
    so we use bfloat16 only on GPUs with native bf16 support and float32 everywhere else
    (including T4 GPUs and CPU).
    """
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float32
    return torch.float32


class EmbeddingGemmaEmbedder:
    """Lazy loader for ``google/embeddinggemma-2`` (Gemma 4 multimodal embeddings)."""

    def __init__(
        self,
        model_name: str = "google/embeddinggemma-2",
        device: str = "cpu",
        batch_size: int = 16,
        truncate_dim: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.truncate_dim = truncate_dim
        self._model = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _ensure_loaded(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImageSearchUnavailableError(
                    "The 'sentence-transformers' package is not installed. "
                    'Install it with: pip install -U "sentence-transformers[image]"'
                ) from exc

            dtype = _pick_dtype(self.device)
            logger.info(
                "[image-search] Loading %s on %s (dtype=%s) ...",
                self.model_name, self.device, dtype,
            )
            started = time.perf_counter()
            kwargs: dict = {"device": self.device, "model_kwargs": {"dtype": dtype}}
            if self.truncate_dim is not None:
                kwargs["truncate_dim"] = self.truncate_dim
            try:
                model = SentenceTransformer(self.model_name, **kwargs)
            except TypeError:
                # Fallback for older transformers/sentence-transformers expecting torch_dtype
                kwargs["model_kwargs"] = {"torch_dtype": dtype}
                model = SentenceTransformer(self.model_name, **kwargs)
            except Exception as exc:
                raise ImageSearchUnavailableError(
                    f"Could not load embedding model '{self.model_name}'. Cause: {exc}"
                ) from exc
            self._model = model
            logger.info(
                "[image-search] Embedding model %s ready in %.1fs.",
                self.model_name, time.perf_counter() - started,
            )
            return self._model

    def _encode(self, method_name: str, inputs: list, batch_size: int) -> np.ndarray:
        model = self._ensure_loaded()
        fn = getattr(model, method_name, None) or model.encode
        try:
            out = fn(
                inputs,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except TypeError:
            # Some multimodal encoders expect {"image": pil_img} dicts instead of bare PIL images
            wrapped = [{"image": x} if isinstance(x, Image.Image) else x for x in inputs]
            out = fn(
                wrapped,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return _l2_normalize(out)

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, 0), dtype=np.float32)
        rgb = [_prepare_rgb(img) for img in images]
        return self._encode("encode_document", rgb, self.batch_size)

    def embed_text_query(self, text: str) -> np.ndarray:
        vec = self._encode("encode_query", [text], batch_size=1)
        return vec[0]

    def embed_image_query(self, image: Image.Image) -> np.ndarray:
        rgb = _prepare_rgb(image)
        vec = self._encode("encode_query", [rgb], batch_size=1)
        return vec[0]


def _make_image_id(source: str, rel_path: str) -> str:
    return hashlib.sha1(f"{source}:{rel_path}".encode("utf-8")).hexdigest()[:16]


def parse_extra_image_dirs(raw: str | None) -> list[tuple[str, Path]]:
    """Parse ``TRACKER_EXTRA_IMAGE_DIRS`` (comma/newline-separated ``path`` or ``label=path`` entries).

    Labels default to the folder basename and are kept distinct from ``folder`` and ``upload``.
    """
    if not raw:
        return []
    result: list[tuple[str, Path]] = []
    used: set[str] = {"folder", "upload"}
    for piece in raw.replace("\n", ",").split(","):
        item = piece.strip()
        if not item:
            continue
        if "=" in item:
            raw_label, raw_path = item.split("=", 1)
            label = raw_label.strip()
            path = Path(raw_path.strip()).expanduser()
        else:
            path = Path(item).expanduser()
            label = path.name or "extra"
        if not label or label in ("folder", "upload"):
            label = f"extra:{label or 'dir'}"
        base = label
        suffix = 2
        while label in used:
            label = f"{base}_{suffix}"
            suffix += 1
        used.add(label)
        result.append((label, path))
    return result


def parse_extra_image_fps(raw: str | None) -> dict[str, float]:
    """Parse ``TRACKER_EXTRA_IMAGE_FPS`` (comma-separated ``label=fps`` entries)."""
    result: dict[str, float] = {}
    for piece in (raw or "").split(","):
        label, _, value = piece.partition("=")
        if not piece.strip():
            continue
        try:
            fps = float(value)
        except ValueError:
            fps = 0.0
        if not label.strip() or not fps > 0:
            raise ValueError(f"TRACKER_EXTRA_IMAGE_FPS: '{piece.strip()}' is not label=fps, e.g. uav123=30")
        result[label.strip()] = fps
    return result


def _format_eta(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, secs = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m{secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def _iter_image_files(root: Path) -> list[tuple[str, Path]]:
    """Return sorted ``(rel_path_posix, full_path)`` for all image files under ``root``."""
    if not root.is_dir():
        return []
    found: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            full = Path(dirpath) / fname
            # No is_file() here: os.walk already separates folders, and callers stat() every file anyway.
            if full.suffix.lower() in IMAGE_EXTENSIONS:
                rel = full.relative_to(root).as_posix()
                found.append((rel, full))
    found.sort(key=lambda item: item[0].lower())
    return found


def _stat_many(paths: list[Path | None]) -> list[os.stat_result | None]:
    """stat() many files in parallel; ``None`` for a missing path or anything that is not a regular file."""

    def one(path: Path | None) -> os.stat_result | None:
        if path is None:
            return None
        try:
            st = path.stat()
        except OSError:
            return None
        return st if stat.S_ISREG(st.st_mode) else None

    if not paths:
        return []
    with ThreadPoolExecutor(max_workers=STAT_WORKERS) as pool:
        return list(pool.map(one, paths))


def _open_image_dimensions(path: Path) -> tuple[int, int]:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        return img.width, img.height


class ImageCorpusIndex:
    """In-memory vector index backed by an on-disk cache (JSON metadata + NPZ embeddings)."""

    def __init__(
        self,
        embedder: ImageEmbedderLike,
        image_dir: Path | None = None,
        upload_dir: Path | None = None,
        index_dir: Path | None = None,
        batch_size: int = 16,
        extra_dirs: dict[str, Path] | list[tuple[str, Path]] | None = None,
        checkpoint_every: int = 256,
        image_dir_ignore_mtime: bool = False,
        extra_index_dirs: list[tuple[str, Path]] | None = None,
    ) -> None:
        self.embedder = embedder
        self.image_dir = image_dir
        self.upload_dir = upload_dir
        self.index_dir = index_dir
        self.batch_size = max(1, int(batch_size))
        self.checkpoint_every = max(0, int(checkpoint_every))
        self.image_dir_ignore_mtime = image_dir_ignore_mtime
        self.extra_dirs: dict[str, Path] = {}
        if extra_dirs:
            pairs = extra_dirs.items() if isinstance(extra_dirs, dict) else extra_dirs
            for label, path in pairs:
                clean = str(label).strip()
                if clean and clean not in ("folder", "upload"):
                    self.extra_dirs[clean] = Path(path)
        # Extra datasets with their own index folder; the main index neither stores nor changes them.
        self.extra_index_dirs: dict[str, Path] = {
            label: Path(path) for label, path in (extra_index_dirs or []) if label in self.extra_dirs
        }
        self._saved_extra_ids: dict[str, set[str]] = {label: set() for label in self.extra_index_dirs}
        self._lock = threading.RLock()
        self._entries: list[IndexedImage] = []
        self._by_id: dict[str, IndexedImage] = {}
        self._vectors: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._thumbs: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()  # rendered JPEG thumbnails
        self._load_cache()

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def dim(self) -> int:
        with self._lock:
            return int(self._vectors.shape[1]) if self._vectors.ndim == 2 and self._vectors.size else 0

    @property
    def model_name(self) -> str:
        return self.embedder.model_name

    @property
    def model_loaded(self) -> bool:
        return self.embedder.loaded

    @property
    def has_configured_dirs(self) -> bool:
        if self.image_dir is not None and self.image_dir.is_dir():
            return True
        return any(p.is_dir() for p in self.extra_dirs.values())

    def _checks_mtime(self, source: str) -> bool:
        """Uploads and the main folder can change, so they must match in size and mtime. Extra datasets
        (e.g. COCO), and the main folder when it is a copy, match by size: unpacking them again in a new
        session changes the dates but must not invalidate the cached vectors."""
        return source == "upload" or (source == "folder" and not self.image_dir_ignore_mtime)

    def _cache_matches(self, source: str, cached_size: int, cached_mtime_ns: int, st: os.stat_result) -> bool:
        """Return True when a file on disk still matches its cached entry."""
        if st.st_size != cached_size:
            return False
        return st.st_mtime_ns == cached_mtime_ns or not self._checks_mtime(source)

    def list_images(self) -> list[IndexedImage]:
        with self._lock:
            return list(self._entries)

    def list_images_page(
        self, offset: int = 0, limit: int = 60, source: str | None = None
    ) -> tuple[list[IndexedImage], int]:
        with self._lock:
            entries = self._entries if source is None else [e for e in self._entries if e.source == source]
            total = len(entries)
            return list(entries[offset : offset + limit]), total

    def source_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        with self._lock:
            for e in self._entries:
                counts[e.source] = counts.get(e.source, 0) + 1
        return counts

    def frame_videos(self) -> list[FrameVideo]:
        """The videos whose frames are in the corpus, sorted by name."""
        frames: dict[tuple[str, str], list[int]] = {}
        for entry in self.list_images():
            parsed = parse_frame_name(entry.rel_path)
            if parsed is not None:
                frames.setdefault((entry.source, parsed[0]), []).append(parsed[1])
        return [
            FrameVideo(
                source=source,
                name=name,
                frame_count=len(numbers),
                first_frame=min(numbers),
                last_frame=max(numbers),
            )
            for (source, name), numbers in sorted(frames.items())
        ]

    def count_in(self, interval: FrameInterval | None) -> int:
        """How many indexed images a search limited to ``interval`` looks at."""
        if interval is None:
            return self.count
        return sum(interval.contains(entry) for entry in self.list_images())

    def get_image(self, image_id: str) -> IndexedImage | None:
        with self._lock:
            return self._by_id.get(image_id)

    def pending_folder_count(self) -> int:
        """Count image files on disk (folder + extra dirs + uploads) not yet in the current index."""
        disk = self._discover_all_files()
        with self._lock:
            indexed = {(e.source, e.rel_path): (e.size, e.mtime_ns) for e in self._entries}
        pending = 0
        for (source, rel, _path), st in zip(disk, _stat_many([path for _, _, path in disk])):
            if st is None:
                continue
            known = indexed.get((source, rel))
            if known is None or not self._cache_matches(source, *known, st):
                pending += 1
        return pending

    def _discover_all_files(self) -> list[tuple[str, str, Path]]:
        items: list[tuple[str, str, Path]] = []
        if self.image_dir is not None and self.image_dir.is_dir():
            for rel, path in _iter_image_files(self.image_dir):
                items.append(("folder", rel, path))
        for label, root in self.extra_dirs.items():
            if root.is_dir():
                for rel, path in _iter_image_files(root):
                    items.append((label, rel, path))
        if self.upload_dir is not None and self.upload_dir.is_dir():
            for rel, path in _iter_image_files(self.upload_dir):
                items.append(("upload", rel, path))
        return items

    def _cached_path(self, source: str, rel_path: str) -> Path | None:
        """Path of a cached entry, without touching the disk (the caller checks that the file exists)."""
        if source == "folder":
            root = self.image_dir
        elif source == "upload":
            root = self.upload_dir
        else:
            root = self.extra_dirs.get(source)
        rel = Path(rel_path)
        if root is None or rel.is_absolute() or ".." in rel.parts:
            return None
        return root / rel

    def _load_cache(self) -> None:
        entries: list[IndexedImage] = []
        blocks: list[np.ndarray] = []
        if self.index_dir is not None:
            loaded, vectors, _ = self._read_index(self.index_dir, skip_sources=set(self.extra_index_dirs))
            if loaded:
                entries += loaded
                blocks.append(vectors)
        for label, folder in self.extra_index_dirs.items():
            loaded, vectors, saved_ids = self._read_index(folder, only_source=label)
            self._saved_extra_ids[label] = saved_ids
            if not loaded:
                continue
            if blocks and vectors.shape[1] != blocks[0].shape[1]:
                logger.warning(
                    "[image-search] Skipping the %s index: its vectors have %d dimensions, the others %d.",
                    label, vectors.shape[1], blocks[0].shape[1],
                )
                continue
            entries += loaded
            blocks.append(vectors)
        if entries:
            self._entries = entries
            self._by_id = {e.id: e for e in entries}
            self._vectors = np.concatenate(blocks, axis=0) if len(blocks) > 1 else blocks[0]

    def _read_index(
        self, folder: Path, only_source: str | None = None, skip_sources: set[str] = frozenset()
    ) -> tuple[list[IndexedImage], np.ndarray, set[str]]:
        """Read one index folder. Returns the usable entries, their vectors, and the ids of every stored
        entry of ``only_source`` (also those whose image is not on this machine right now)."""
        empty = np.zeros((0, 0), dtype=np.float32)
        saved_ids: set[str] = set()
        meta_path = folder / META_FILENAME
        vec_path = folder / VECTORS_FILENAME
        if not meta_path.is_file() or not vec_path.is_file():
            return [], empty, saved_ids
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if only_source is not None:
                saved_ids = {item["id"] for item in meta.get("entries", []) if item["source"] == only_source}
            if meta.get("version") != INDEX_VERSION or meta.get("model_name") != self.embedder.model_name:
                logger.info(
                    "[image-search] Ignoring cached index in %s (model/version mismatch: %s vs %s).",
                    folder, meta.get("model_name"), self.embedder.model_name,
                )
                return [], empty, saved_ids
            with np.load(vec_path) as data:
                vectors = np.asarray(data["vectors"], dtype=np.float32)
            raw_entries = meta.get("entries", [])
            if len(raw_entries) != len(vectors):
                logger.warning("[image-search] Cache length mismatch in %s; ignoring it.", folder)
                return [], empty, saved_ids
            kept_entries: list[IndexedImage] = []
            kept_indices: list[int] = []
            paths = [self._cached_path(item["source"], item["rel_path"]) for item in raw_entries]
            for idx, (item, path, st) in enumerate(zip(raw_entries, paths, _stat_many(paths))):
                source = item["source"]
                if source in skip_sources or (only_source is not None and source != only_source):
                    continue
                if path is None or st is None:
                    continue
                if not self._cache_matches(source, int(item["size"]), int(item["mtime_ns"]), st):
                    continue
                kept_entries.append(
                    IndexedImage(
                        id=item["id"],
                        name=item["name"],
                        rel_path=item["rel_path"],
                        source=source,
                        path=path,
                        width=int(item["width"]),
                        height=int(item["height"]),
                        size=int(item["size"]),
                        # Keep the date of the original in Drive: the index stays valid for that folder too.
                        mtime_ns=int(item["mtime_ns"]) if source == "folder" else st.st_mtime_ns,
                    )
                )
                kept_indices.append(idx)
            if not kept_entries:
                return [], empty, saved_ids
            kept_vectors = _l2_normalize(vectors[kept_indices])
            logger.info(
                "[image-search] Loaded cached index: %d images (%d-d) from %s.",
                len(kept_entries), kept_vectors.shape[1], folder,
            )
            return kept_entries, kept_vectors, saved_ids
        except Exception as exc:
            logger.warning("[image-search] Could not load cached index from %s: %s", folder, exc)
            return [], empty, saved_ids

    def _save_cache_locked(self) -> None:
        if self.index_dir is not None:
            self._write_index(self.index_dir, [i for i, e in enumerate(self._entries) if e.source not in self.extra_index_dirs])
        for label, folder in self.extra_index_dirs.items():
            rows = [i for i, e in enumerate(self._entries) if e.source == label]
            ids = {self._entries[i].id for i in rows}
            # Only ever add to a separate index: in a session where some of its images are missing,
            # saving would throw away vectors that took hours to compute.
            if ids > self._saved_extra_ids[label]:
                self._write_index(folder, rows)
                self._saved_extra_ids[label] = ids

    def _write_index(self, folder: Path, rows: list[int]) -> None:
        """Save the given rows of the in-memory index to one index folder."""
        folder.mkdir(parents=True, exist_ok=True)
        meta_path = folder / META_FILENAME
        vec_path = folder / VECTORS_FILENAME
        everything = len(rows) == len(self._entries)
        vectors = self._vectors if everything else self._vectors[rows]
        meta = {
            "version": INDEX_VERSION,
            "model_name": self.embedder.model_name,
            "dim": int(vectors.shape[1]) if vectors.ndim == 2 and vectors.size else 0,
            "entries": [
                {
                    "id": e.id,
                    "name": e.name,
                    "rel_path": e.rel_path,
                    "source": e.source,
                    "width": e.width,
                    "height": e.height,
                    "size": e.size,
                    "mtime_ns": e.mtime_ns,
                }
                for e in (self._entries[i] for i in rows)
            ],
        }
        tmp_vec = folder / f".{VECTORS_FILENAME}.tmp"
        with tmp_vec.open("wb") as fh:
            # Uncompressed .npz is ~10x faster to write/load for float32 matrices while staying 100% compatible.
            np.savez(fh, vectors=vectors)
        os.replace(tmp_vec, vec_path)

        tmp_meta = folder / f".{META_FILENAME}.tmp"
        tmp_meta.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp_meta, meta_path)

    def _commit_index(
        self,
        reused_entries: list[IndexedImage],
        reused_vecs: list[np.ndarray],
        new_entries: list[IndexedImage],
        new_vecs: list[np.ndarray],
    ) -> int:
        """Sort and atomically swap entries + vectors in memory and persist the on-disk cache."""
        all_entries = reused_entries + new_entries
        vector_blocks: list[np.ndarray] = []
        if reused_vecs:
            vector_blocks.append(np.stack(reused_vecs, axis=0))
        vector_blocks.extend(new_vecs)
        all_vectors = np.concatenate(vector_blocks, axis=0) if vector_blocks else np.zeros((0, 0), dtype=np.float32)

        # Keep deterministic alphabetical order by (source, rel_path)
        if all_entries:
            order = sorted(range(len(all_entries)), key=lambda i: (all_entries[i].source, all_entries[i].rel_path.lower()))
            all_entries = [all_entries[i] for i in order]
            all_vectors = all_vectors[order]

        with self._lock:
            self._entries = all_entries
            self._by_id = {e.id: e for e in all_entries}
            self._vectors = all_vectors
            self._save_cache_locked()
        return len(all_entries)

    def sync(self, rebuild: bool = False) -> IndexStats:
        """Scan ``image_dir``, ``extra_dirs``, and ``upload_dir``, embed new/changed images, and update cache."""
        started = time.perf_counter()
        disk_files = self._discover_all_files()

        with self._lock:
            prev_count = len(self._entries)
            prev_map: dict[tuple[str, str], tuple[IndexedImage, np.ndarray]] = {}
            for entry, vec in zip(self._entries, self._vectors):
                # A rebuild leaves datasets with their own index alone: they are rebuilt where they were made.
                if not rebuild or entry.source in self.extra_index_dirs:
                    prev_map[(entry.source, entry.rel_path)] = (entry, vec)

        reused_entries: list[IndexedImage] = []
        reused_vecs: list[np.ndarray] = []
        to_embed: list[tuple[str, str, Path, int, int]] = []

        for (source, rel, path), st in zip(disk_files, _stat_many([path for _, _, path in disk_files])):
            if st is None:
                continue
            cached = prev_map.get((source, rel))
            if cached is not None and self._cache_matches(source, cached[0].size, cached[0].mtime_ns, st):
                reused_entries.append(cached[0])
                reused_vecs.append(cached[1])
            else:
                to_embed.append((source, rel, path, st.st_size, st.st_mtime_ns))

        new_entries: list[IndexedImage] = []
        new_vecs: list[np.ndarray] = []
        failed = 0

        if to_embed:
            logger.info("[image-search] Embedding %d image(s) with %s ...", len(to_embed), self.embedder.model_name)
            embed_started = time.perf_counter()
            since_checkpoint = 0
            for start in range(0, len(to_embed), self.batch_size):
                chunk = to_embed[start : start + self.batch_size]
                pil_batch: list[Image.Image] = []
                meta_batch: list[IndexedImage] = []
                for source, rel, path, size, mtime_ns in chunk:
                    try:
                        with Image.open(path) as img:
                            rgb = _prepare_rgb(img)
                            width, height = rgb.width, rgb.height
                        pil_batch.append(rgb)
                        meta_batch.append(
                            IndexedImage(
                                id=_make_image_id(source, rel),
                                name=path.name,
                                rel_path=rel,
                                source=source,
                                path=path,
                                width=width,
                                height=height,
                                size=size,
                                mtime_ns=mtime_ns,
                            )
                        )
                    except (UnidentifiedImageError, OSError) as exc:
                        failed += 1
                        logger.warning("[image-search] Skipping unreadable image %s: %s", path, exc)
                if pil_batch:
                    vecs = _l2_normalize(self.embedder.embed_images(pil_batch))
                    new_entries.extend(meta_batch)
                    new_vecs.append(vecs)
                    since_checkpoint += len(meta_batch)
                    done = min(start + len(chunk), len(to_embed))
                    embed_elapsed = max(time.perf_counter() - embed_started, 1e-6)
                    rate = done / embed_elapsed
                    eta_part = f", ~{_format_eta((len(to_embed) - done) / rate)} left" if done < len(to_embed) and rate > 0 else ""
                    if self.checkpoint_every > 0 and since_checkpoint >= self.checkpoint_every and done < len(to_embed):
                        self._commit_index(reused_entries, reused_vecs, new_entries, new_vecs)
                        since_checkpoint = 0
                        logger.info(
                            "[image-search] Embedded %d / %d (%.1f img/s%s) — checkpoint saved.",
                            done, len(to_embed), rate, eta_part,
                        )
                    else:
                        logger.info(
                            "[image-search] Embedded %d / %d (%.1f img/s%s) ...",
                            done, len(to_embed), rate, eta_part,
                        )

        total_indexed = self._commit_index(reused_entries, reused_vecs, new_entries, new_vecs)
        removed = max(0, prev_count - len(reused_entries))
        elapsed = time.perf_counter() - started
        logger.info(
            "[image-search] Index ready: %d total (%d new, %d reused, %d removed, %d failed) in %.2fs.",
            total_indexed, len(new_entries), len(reused_entries), removed, failed, elapsed,
        )
        return IndexStats(
            total_indexed=total_indexed,
            newly_indexed=len(new_entries),
            reused=len(reused_entries),
            removed=removed,
            failed=failed,
            elapsed_seconds=round(elapsed, 3),
        )

    def add_uploads(self, files: list[tuple[str, bytes]]) -> tuple[list[IndexedImage], list[str]]:
        """Validate, save to ``upload_dir``, embed, and append uploaded images.

        Returns ``(added_entries, skipped_errors)``.
        """
        if self.upload_dir is None:
            raise RuntimeError("upload_dir is not configured for ImageCorpusIndex.")
        self.upload_dir.mkdir(parents=True, exist_ok=True)

        pil_batch: list[Image.Image] = []
        meta_batch: list[IndexedImage] = []
        skipped: list[str] = []

        for raw_name, raw_bytes in files:
            safe_name = Path(raw_name or "image.jpg").name
            suffix = Path(safe_name).suffix.lower()
            if suffix not in IMAGE_EXTENSIONS:
                skipped.append(f"{safe_name}: unsupported image extension")
                continue
            try:
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    rgb = _prepare_rgb(img)
                    width, height = rgb.width, rgb.height
            except (UnidentifiedImageError, OSError):
                skipped.append(f"{safe_name}: not a valid image")
                continue

            # Avoid collisions while keeping readable filenames
            target = self.upload_dir / safe_name
            if target.exists():
                stem = Path(safe_name).stem
                counter = 1
                while (self.upload_dir / f"{stem}_{counter}{suffix}").exists():
                    counter += 1
                target = self.upload_dir / f"{stem}_{counter}{suffix}"

            target.write_bytes(raw_bytes)
            st = target.stat()
            rel = target.relative_to(self.upload_dir).as_posix()
            pil_batch.append(rgb)
            meta_batch.append(
                IndexedImage(
                    id=_make_image_id("upload", rel),
                    name=target.name,
                    rel_path=rel,
                    source="upload",
                    path=target,
                    width=width,
                    height=height,
                    size=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                )
            )

        if not pil_batch:
            return [], skipped

        all_new_vecs: list[np.ndarray] = []
        try:
            for start in range(0, len(pil_batch), self.batch_size):
                batch_vecs = _l2_normalize(self.embedder.embed_images(pil_batch[start : start + self.batch_size]))
                all_new_vecs.append(batch_vecs)
        except Exception:
            # Roll back newly written files if embedding fails so disk & index stay consistent
            for entry in meta_batch:
                entry.path.unlink(missing_ok=True)
            raise

        new_matrix = np.concatenate(all_new_vecs, axis=0)
        with self._lock:
            self._entries.extend(meta_batch)
            for e in meta_batch:
                self._by_id[e.id] = e
            if self._vectors.size == 0:
                self._vectors = new_matrix
            else:
                self._vectors = np.concatenate([self._vectors, new_matrix], axis=0)
            self._save_cache_locked()

        logger.info("[image-search] Added %d uploaded image(s) (total indexed: %d).", len(meta_batch), len(self._entries))
        return meta_batch, skipped

    def delete_upload(self, image_id: str) -> bool:
        """Delete an uploaded image from disk and the index. Refuses to delete server-folder files."""
        with self._lock:
            entry = self._by_id.get(image_id)
            if entry is None:
                return False
            if entry.source != "upload":
                raise PermissionError("Only browser-uploaded images can be deleted (server folder images are read-only).")
            idx = next(i for i, e in enumerate(self._entries) if e.id == image_id)
            self._entries.pop(idx)
            del self._by_id[image_id]
            if len(self._entries) == 0:
                self._vectors = np.zeros((0, 0), dtype=np.float32)
            else:
                self._vectors = np.delete(self._vectors, idx, axis=0)
            entry.path.unlink(missing_ok=True)
            self._save_cache_locked()
            return True

    def _rank(
        self,
        query_vec: np.ndarray,
        top_k: int,
        min_score: float,
        exclude_id: str | None = None,
        interval: FrameInterval | None = None,
    ) -> list[SearchHit]:
        q = _l2_normalize(query_vec)[0]
        with self._lock:
            if not self._entries or self._vectors.size == 0:
                return []
            entries = list(self._entries)
            vectors = self._vectors
        if interval is not None:
            # Narrow the corpus first, so top_k is filled from inside the interval.
            inside = [i for i, entry in enumerate(entries) if interval.contains(entry)]
            if not inside:
                return []
            entries = [entries[i] for i in inside]
            vectors = vectors[inside]
        scores = vectors @ q

        # Only the best top_k (+1 for an excluded query image) need sorting: O(n) instead of O(n log n).
        k = min(len(scores), top_k + (1 if exclude_id is not None else 0))
        if 0 < k < len(scores):
            candidates = np.argpartition(-scores, k - 1)[:k]
            order = candidates[np.argsort(-scores[candidates], kind="stable")]
        else:
            order = np.argsort(-scores, kind="stable")
        hits: list[SearchHit] = []
        for idx in order:
            entry = entries[int(idx)]
            if exclude_id is not None and entry.id == exclude_id:
                continue
            score = float(scores[int(idx)])
            if score < min_score:
                break
            hits.append(SearchHit(image=entry, score=score))
            if len(hits) >= top_k:
                break
        return hits

    def search_text(
        self, query: str, top_k: int = 12, min_score: float = -1.0, interval: FrameInterval | None = None
    ) -> list[SearchHit]:
        started = time.perf_counter()
        q_vec = self.embedder.embed_text_query(query)
        hits = self._rank(q_vec, top_k=top_k, min_score=min_score, interval=interval)
        logger.info(
            "[image-search] text %r -> %d hit(s)%s in %.2fs",
            query, len(hits),
            f", top={hits[0].image.name} ({hits[0].score:.3f})" if hits else "",
            time.perf_counter() - started,
        )
        return hits

    def warm_up(self) -> None:
        """Blocking. Load the embedding model and run one query, so the first real search is fast."""
        self.embedder.embed_text_query("warm up")

    def search_similar(
        self, image_id: str, top_k: int = 12, min_score: float = -1.0, interval: FrameInterval | None = None
    ) -> list[SearchHit] | None:
        """Images similar to an indexed one, using its stored vector (no model, no file read).

        Returns ``None`` when ``image_id`` is not in the index."""
        with self._lock:
            idx = next((i for i, e in enumerate(self._entries) if e.id == image_id), None)
            if idx is None:
                return None
            vec = self._vectors[idx].copy()
        return self._rank(vec, top_k=top_k, min_score=min_score, exclude_id=image_id, interval=interval)

    def search_image(
        self,
        image: Image.Image,
        top_k: int = 12,
        min_score: float = -1.0,
        exclude_id: str | None = None,
        interval: FrameInterval | None = None,
    ) -> list[SearchHit]:
        started = time.perf_counter()
        q_vec = self.embedder.embed_image_query(image)
        hits = self._rank(q_vec, top_k=top_k, min_score=min_score, exclude_id=exclude_id, interval=interval)
        logger.info(
            "[image-search] image query -> %d hit(s)%s in %.2fs",
            len(hits),
            f", top={hits[0].image.name} ({hits[0].score:.3f})" if hits else "",
            time.perf_counter() - started,
        )
        return hits

    def render_thumbnail(self, image_id: str, max_size: int = 480) -> bytes | None:
        entry = self.get_image(image_id)
        if entry is None or not entry.path.is_file():
            return None
        key = (image_id, entry.mtime_ns, max_size)
        with self._lock:
            cached = self._thumbs.get(key)
            if cached is not None:
                self._thumbs.move_to_end(key)
                return cached
        with Image.open(entry.path) as img:
            # JPEG: let the decoder downscale by 2/4/8 while decoding (much faster for camera photos);
            # the result is still at least max_size on each side, then LANCZOS does the rest.
            img.draft("RGB", (max_size, max_size))
            rgb = _prepare_rgb(img)
            rgb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=85)
            jpeg = buf.getvalue()
        with self._lock:
            self._thumbs[key] = jpeg
            while len(self._thumbs) > THUMB_CACHE_SIZE:
                self._thumbs.popitem(last=False)
        return jpeg
