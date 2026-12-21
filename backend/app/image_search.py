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
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger("uvicorn.error")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
INDEX_VERSION = 1
META_FILENAME = "index_meta.json"
VECTORS_FILENAME = "index_vectors.npz"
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
            if full.suffix.lower() in IMAGE_EXTENSIONS and full.is_file():
                rel = full.relative_to(root).as_posix()
                found.append((rel, full))
    found.sort(key=lambda item: item[0].lower())
    return found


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
    ) -> None:
        self.embedder = embedder
        self.image_dir = image_dir
        self.upload_dir = upload_dir
        self.index_dir = index_dir
        self.batch_size = max(1, int(batch_size))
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

    def list_images(self) -> list[IndexedImage]:
        with self._lock:
            return list(self._entries)

    def get_image(self, image_id: str) -> IndexedImage | None:
        with self._lock:
            return self._by_id.get(image_id)

    def pending_folder_count(self) -> int:
        """Count image files on disk (folder + uploads) not yet in the current index."""
        disk = self._discover_all_files()
        with self._lock:
            existing = {(e.source, e.rel_path, e.size, e.mtime_ns) for e in self._entries}
        pending = 0
        for source, rel, path in disk:
            try:
                st = path.stat()
            except OSError:
                continue
            if (source, rel, st.st_size, st.st_mtime_ns) not in existing:
                pending += 1
        return pending

    def _discover_all_files(self) -> list[tuple[str, str, Path]]:
        items: list[tuple[str, str, Path]] = []
        if self.image_dir is not None and self.image_dir.is_dir():
            for rel, path in _iter_image_files(self.image_dir):
                items.append(("folder", rel, path))
        if self.upload_dir is not None and self.upload_dir.is_dir():
            for rel, path in _iter_image_files(self.upload_dir):
                items.append(("upload", rel, path))
        return items

    def _resolve_disk_path(self, source: str, rel_path: str) -> Path | None:
        root = self.image_dir if source == "folder" else self.upload_dir
        if root is None:
            return None
        candidate = (root / rel_path).resolve()
        try:
            candidate.relative_to(root.resolve())
        except ValueError:
            return None
        return candidate if candidate.is_file() else None

    def _load_cache(self) -> None:
        if self.index_dir is None:
            return
        meta_path = self.index_dir / META_FILENAME
        vec_path = self.index_dir / VECTORS_FILENAME
        if not meta_path.is_file() or not vec_path.is_file():
            return
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("version") != INDEX_VERSION or meta.get("model_name") != self.embedder.model_name:
                logger.info(
                    "[image-search] Ignoring cached index (model/version mismatch: %s vs %s).",
                    meta.get("model_name"), self.embedder.model_name,
                )
                return
            with np.load(vec_path) as data:
                vectors = np.asarray(data["vectors"], dtype=np.float32)
            raw_entries = meta.get("entries", [])
            if len(raw_entries) != len(vectors):
                logger.warning("[image-search] Cache length mismatch; ignoring cache.")
                return
            kept_entries: list[IndexedImage] = []
            kept_indices: list[int] = []
            for idx, item in enumerate(raw_entries):
                path = self._resolve_disk_path(item["source"], item["rel_path"])
                if path is None:
                    continue
                try:
                    st = path.stat()
                except OSError:
                    continue
                if st.st_size != item["size"] or st.st_mtime_ns != item["mtime_ns"]:
                    continue
                kept_entries.append(
                    IndexedImage(
                        id=item["id"],
                        name=item["name"],
                        rel_path=item["rel_path"],
                        source=item["source"],
                        path=path,
                        width=int(item["width"]),
                        height=int(item["height"]),
                        size=int(item["size"]),
                        mtime_ns=int(item["mtime_ns"]),
                    )
                )
                kept_indices.append(idx)
            if kept_entries:
                self._entries = kept_entries
                self._by_id = {e.id: e for e in kept_entries}
                self._vectors = _l2_normalize(vectors[kept_indices])
                logger.info(
                    "[image-search] Loaded cached index: %d images (%d-d) from %s.",
                    len(kept_entries), self._vectors.shape[1], self.index_dir,
                )
        except Exception as exc:
            logger.warning("[image-search] Could not load cached index from %s: %s", self.index_dir, exc)

    def _save_cache_locked(self) -> None:
        if self.index_dir is None:
            return
        self.index_dir.mkdir(parents=True, exist_ok=True)
        meta_path = self.index_dir / META_FILENAME
        vec_path = self.index_dir / VECTORS_FILENAME
        meta = {
            "version": INDEX_VERSION,
            "model_name": self.embedder.model_name,
            "dim": int(self._vectors.shape[1]) if self._vectors.ndim == 2 and self._vectors.size else 0,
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
                for e in self._entries
            ],
        }
        tmp_vec = self.index_dir / f".{VECTORS_FILENAME}.tmp"
        with tmp_vec.open("wb") as fh:
            np.savez_compressed(fh, vectors=self._vectors)
        os.replace(tmp_vec, vec_path)

        tmp_meta = self.index_dir / f".{META_FILENAME}.tmp"
        tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(tmp_meta, meta_path)

    def sync(self, rebuild: bool = False) -> IndexStats:
        """Scan ``image_dir`` and ``upload_dir``, embed any new/changed images, and update cache."""
        started = time.perf_counter()
        disk_files = self._discover_all_files()

        with self._lock:
            prev_count = len(self._entries)
            prev_map: dict[tuple[str, str], tuple[IndexedImage, np.ndarray]] = {}
            if not rebuild and self._entries:
                for entry, vec in zip(self._entries, self._vectors):
                    prev_map[(entry.source, entry.rel_path)] = (entry, vec)

        reused_entries: list[IndexedImage] = []
        reused_vecs: list[np.ndarray] = []
        to_embed: list[tuple[str, str, Path, int, int]] = []

        for source, rel, path in disk_files:
            try:
                st = path.stat()
            except OSError:
                continue
            cached = prev_map.get((source, rel))
            if cached is not None and cached[0].size == st.st_size and cached[0].mtime_ns == st.st_mtime_ns:
                reused_entries.append(cached[0])
                reused_vecs.append(cached[1])
            else:
                to_embed.append((source, rel, path, st.st_size, st.st_mtime_ns))

        new_entries: list[IndexedImage] = []
        new_vecs: list[np.ndarray] = []
        failed = 0

        if to_embed:
            logger.info("[image-search] Embedding %d image(s) with %s ...", len(to_embed), self.embedder.model_name)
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
                    logger.info(
                        "[image-search] Embedded %d / %d images ...",
                        min(start + len(chunk), len(to_embed)), len(to_embed),
                    )

        all_entries = reused_entries + new_entries
        vector_blocks: list[np.ndarray] = []
        if reused_vecs:
            vector_blocks.append(np.stack(reused_vecs, axis=0))
        vector_blocks.extend(new_vecs)
        all_vectors = np.concatenate(vector_blocks, axis=0) if vector_blocks else np.zeros((0, 0), dtype=np.float32)

        # Keep deterministic alphabetical order by rel_path
        if all_entries:
            order = sorted(range(len(all_entries)), key=lambda i: (all_entries[i].source, all_entries[i].rel_path.lower()))
            all_entries = [all_entries[i] for i in order]
            all_vectors = all_vectors[order]

        with self._lock:
            self._entries = all_entries
            self._by_id = {e.id: e for e in all_entries}
            self._vectors = all_vectors
            self._save_cache_locked()

        removed = max(0, prev_count - len(reused_entries))
        elapsed = time.perf_counter() - started
        logger.info(
            "[image-search] Index ready: %d total (%d new, %d reused, %d removed, %d failed) in %.2fs.",
            len(all_entries), len(new_entries), len(reused_entries), removed, failed, elapsed,
        )
        return IndexStats(
            total_indexed=len(all_entries),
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

    def _rank(self, query_vec: np.ndarray, top_k: int, min_score: float, exclude_id: str | None = None) -> list[SearchHit]:
        q = _l2_normalize(query_vec)[0]
        with self._lock:
            if not self._entries or self._vectors.size == 0:
                return []
            entries = list(self._entries)
            scores = self._vectors @ q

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

    def search_text(self, query: str, top_k: int = 12, min_score: float = -1.0) -> list[SearchHit]:
        started = time.perf_counter()
        q_vec = self.embedder.embed_text_query(query)
        hits = self._rank(q_vec, top_k=top_k, min_score=min_score)
        logger.info(
            "[image-search] text %r -> %d hit(s)%s in %.2fs",
            query, len(hits),
            f", top={hits[0].image.name} ({hits[0].score:.3f})" if hits else "",
            time.perf_counter() - started,
        )
        return hits

    def search_image(
        self, image: Image.Image, top_k: int = 12, min_score: float = -1.0, exclude_id: str | None = None
    ) -> list[SearchHit]:
        started = time.perf_counter()
        q_vec = self.embedder.embed_image_query(image)
        hits = self._rank(q_vec, top_k=top_k, min_score=min_score, exclude_id=exclude_id)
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
