"""FastAPI app: REST routes, the tracking WebSocket and the static frontend.

State (videos, targets) lives in memory; uploaded files live in ``UPLOAD_DIR``.
Model inference is blocking, so it always runs in a worker thread, never on the event loop.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import mimetypes
import os
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query as QueryParam, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from .boxes import clamp_box
from .config import Settings, get_settings
from .detector import Detection, Detector, DetectorLike, Query, resolve_device
from .image_search import (
    EmbeddingGemmaEmbedder,
    FrameInterval,
    ImageCorpusIndex,
    ImageEmbedderLike,
    ImageSearchUnavailableError,
    IndexedImage,
    SearchHit,
    parse_extra_image_dirs,
    parse_extra_image_fps,
    parse_frame_name,
    sentence_transformers_available,
)
from .multi_tracker import MultiTrackerLike, YoloMultiTracker, default_classes, find_weights
from .schemas import (
    BoxTargetIn,
    Candidate,
    CorpusImageOut,
    FrameVideoOut,
    ImageCorpusStatusOut,
    ImageDeleteOut,
    ImageIndexIn,
    ImageIndexOut,
    ImageIntervalIn,
    ImagePageOut,
    ImagePendingOut,
    ImageSearchHitOut,
    ImageSearchOut,
    ImageSimilarSearchIn,
    ImageTextSearchIn,
    ImageUploadOut,
    LibraryOpenIn,
    LibraryVideo,
    PublicSettings,
    SelectIn,
    SelectOut,
    TargetOut,
    TextTargetIn,
    VideoOut,
)
from .session import SOURCE_DETECTOR, SOURCE_USER, FrameResult, SessionParams, TrackingSession
from .speech import AudioDecodeError, FfmpegMissingError, Transcriber, ffmpeg_available, to_queries
from .tracker import CSRTTracker
from .video import PrefetchReader, UnsupportedVideoError, VideoInfo, probe, read_frame

logger = logging.getLogger("uvicorn.error")
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
UPLOAD_CHUNK = 1024 * 1024
FRAME_CACHE_SIZE = 4  # decoded frames kept for target picking (about 6 MB each at 1080p)
USER_BOX_LABEL = "user box"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv", ".flv"}


def _objects_summary(objects: list, limit: int = 8) -> str:
    """'#1 car 0.91, #4 person 0.77, ...' for the progress line (at most ``limit`` objects)."""
    if not objects:
        return "nothing"
    parts = [f"#{o.id} {o.label} {o.score:.2f}" for o in objects[:limit]]
    if len(objects) > limit:
        parts.append(f"+{len(objects) - limit} more")
    return ", ".join(parts)


def _count_summary(unique: dict[str, set[int]]) -> str:
    """{"car": {1, 4}, "person": {2}} -> "2 car, 1 person"."""
    return ", ".join(f"{len(ids)} {label}" for label, ids in sorted(unique.items())) or "none"


class TranscriberLike:
    def transcribe(self, audio_bytes: bytes) -> str:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class Video:
    id: str
    path: Path
    info: VideoInfo


@dataclass
class Target:
    id: str
    video: Video
    mode: str  # "text" | "voice" | "box"
    frame_index: int
    candidates: list[Detection]
    selected_index: int | None
    query: Query | None  # cached prompt embedding used for re-detection
    threshold: float | None = None  # text/voice score threshold
    queries: list[str] | None = None
    transcript: str | None = None
    best_score: float | None = None


def create_app(
    settings: Settings | None = None,
    detector: DetectorLike | None = None,
    transcriber: "TranscriberLike | Transcriber | None" = None,
    multi_tracker: MultiTrackerLike | None = None,
    image_embedder: ImageEmbedderLike | None = None,
) -> FastAPI:
    """Build the app. ``detector`` / ``transcriber`` / ``multi_tracker`` / ``image_embedder`` can be
    injected (tests); otherwise the real models are loaded once at startup (Whisper lazily on the first
    voice request, EmbeddingGemma lazily on the first image search/index request). The YOLO model is
    optional: if it is missing or fails to load, only the "People & vehicles" mode is unavailable."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        device = resolve_device(settings.device)
        if app.state.detector is None:
            logger.info("Loading detector %s on %s ...", settings.detector_model, device)
            try:
                app.state.detector = await run_in_threadpool(
                    Detector.load, settings.detector_model, settings.device, settings.nms_iou
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load the detector '{settings.detector_model}'. The first start needs "
                    f"internet access to download it from Hugging Face. Cause: {exc}"
                ) from exc
            logger.info("Detector ready.")
        if app.state.transcriber is None:
            app.state.transcriber = Transcriber(settings.whisper_model, device, settings.whisper_language)
        if not ffmpeg_available():
            logger.warning("ffmpeg not found on PATH: voice mode will return an error until it is installed.")
        if app.state.multi_tracker is None:
            await run_in_threadpool(load_yolo, device)
        if app.state.image_index is None:
            await run_in_threadpool(init_image_index, device)
        yield

    app = FastAPI(
        title="Promptable object tracker",
        description=(
            "Pick an object in a video by text, by a drawn box or by voice, then follow it. "
            "Boxes come only from OWLv2 (detection) and CSRT (tracking), or, in People & vehicles mode, "
            "from your YOLO model with ByteTrack. "
            "All boxes are `[x1, y1, x2, y2]` integer pixels in the original video resolution.\n\n"
            "Tracking results are streamed over the WebSocket `/api/ws/track/{target_id}`: the client sends "
            '`{"action": "start", "from_frame": n, "threshold"?: t}` or `{"action": "stop"}`; the server sends one '
            "`{frame_index, box | null, score | null, state, source}` message per frame (see the `TrackMessage` "
            'schema), then `{"done": true}` at the end of the video, `{"stopped": true}` after a stop, or '
            '`{"error": "..."}`.\n\n'
            "**People & vehicles mode** (optional, needs a YOLO `.pt`): `/api/ws/track-all/{video_id}` tracks every "
            "object of the chosen classes with YOLO + ByteTrack. The client sends "
            '`{"action": "start", "from_frame": n, "conf"?: c, "classes"?: ["person", ...]}`; the server sends one '
            "`{frame_index, objects: [{id, box, score, label}]}` message per frame (see `TrackAllMessage`)."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.detector = detector
    app.state.transcriber = transcriber
    app.state.multi_tracker = multi_tracker
    app.state.yolo_error = None
    app.state.image_embedder = image_embedder
    app.state.image_index = None
    app.state.image_search_available = False
    app.state.image_search_error = None
    videos: dict[str, Video] = {}
    targets: dict[str, Target] = {}

    def init_image_index(device: str) -> None:
        """Blocking. Prepare the ImageCorpusIndex (loads any cached vectors; model weights stay lazy)."""
        embedder: ImageEmbedderLike | None = app.state.image_embedder
        if embedder is not None:
            app.state.image_search_available = True
            app.state.image_search_error = None
        else:
            embedder = EmbeddingGemmaEmbedder(
                model_name=settings.embedding_model,
                device=device,
                batch_size=settings.embedding_batch_size,
                truncate_dim=settings.embedding_dim,
            )
            if sentence_transformers_available():
                app.state.image_search_available = True
                app.state.image_search_error = None
            else:
                app.state.image_search_available = False
                app.state.image_search_error = (
                    "Image Search requires sentence-transformers. Install it with: "
                    'pip install -U "sentence-transformers[image]"'
                )
                logger.info("Image Search is off: %s", app.state.image_search_error)
        extra_dirs = parse_extra_image_dirs(settings.extra_image_dirs)
        app.state.image_index = ImageCorpusIndex(
            embedder=embedder,
            image_dir=settings.image_dir,
            upload_dir=settings.image_upload_dir,
            index_dir=settings.image_index_dir,
            batch_size=settings.embedding_batch_size,
            extra_dirs=extra_dirs,
            checkpoint_every=settings.embedding_checkpoint_every,
            image_dir_ignore_mtime=settings.image_dir_ignore_mtime,
            extra_index_dirs=parse_extra_image_dirs(settings.extra_index_dirs),
        )
        start_embedding_preload(device)

    def start_embedding_preload(device: str) -> None:
        """Load EmbeddingGemma on a background thread; the server is usable meanwhile."""
        idx: ImageCorpusIndex = app.state.image_index
        wanted = settings.embedding_preload
        if wanted is None:
            wanted = device.startswith("cuda") and idx.count > 0
        if not wanted or not app.state.image_search_available:
            return

        def warm_up() -> None:
            try:
                idx.warm_up()
            except Exception as exc:  # the first search retries and reports the error to the user
                logger.warning("[image-search] Could not preload the embedding model: %s", exc)

        threading.Thread(target=warm_up, name="embedding-preload", daemon=True).start()

    def load_yolo(device: str) -> None:
        """Blocking. Load the YOLO .pt for the "People & vehicles" mode; on failure keep the reason."""
        weights = find_weights(settings.yolo_model, settings.yolo_model_dir)
        if weights is None:
            app.state.yolo_error = (
                f"No YOLO model found. Put your .pt file in backend/{settings.yolo_model_dir}/ "
                "or set TRACKER_YOLO_MODEL=path/to/model.pt, then restart the server."
            )
            logger.info("People & vehicles mode is off: %s", app.state.yolo_error)
            return
        logger.info("Loading YOLO model %s on %s ...", weights, device)
        try:
            tracker = YoloMultiTracker(weights, device, settings.yolo_imgsz, settings.yolo_iou, settings.yolo_tracker)
        except Exception as exc:
            app.state.yolo_error = f"Could not load the YOLO model {weights}: {exc}"
            logger.warning("People & vehicles mode is off: %s", app.state.yolo_error)
            return
        app.state.multi_tracker = tracker
        logger.info("YOLO ready: %s, %d classes %s.", tracker.model_name, len(tracker.names), tracker.names)

    # ---- helpers -------------------------------------------------------------

    def get_video(video_id: str) -> Video:
        if video_id not in videos:
            raise HTTPException(404, "Unknown video_id. Upload the video again (state is kept in memory only).")
        return videos[video_id]

    def get_target(target_id: str) -> Target:
        if target_id not in targets:
            raise HTTPException(404, "Unknown target_id.")
        return targets[target_id]

    frame_cache: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
    frame_cache_lock = threading.Lock()

    def load_frame(video: Video, frame_index: int) -> np.ndarray:
        """Blocking: BGR frame (read-only) or HTTP 422.

        The last few frames are kept decoded: picking a target usually hits the same paused frame
        several times (detect, change the threshold, type another name, /frames), and seeking to a
        frame in a long H.264 video means decoding from the previous keyframe each time."""
        key = (video.id, frame_index)
        with frame_cache_lock:
            if key in frame_cache:
                frame_cache.move_to_end(key)
                return frame_cache[key]
        frame = read_frame(video.path, frame_index) if frame_index < video.info.frame_count else None
        if frame is None:
            raise HTTPException(422, f"frame_index {frame_index} is outside the video (0..{video.info.frame_count - 1}).")
        frame.flags.writeable = False  # shared between requests
        with frame_cache_lock:
            frame_cache[key] = frame
            while len(frame_cache) > FRAME_CACHE_SIZE:
                frame_cache.popitem(last=False)
        return frame

    def target_out(target: Target) -> TargetOut:
        return TargetOut(
            target_id=target.id,
            mode=target.mode,  # type: ignore[arg-type]
            frame_index=target.frame_index,
            transcript=target.transcript,
            queries=target.queries,
            candidates=[Candidate(box=d.box, score=d.score, label=d.label) for d in target.candidates],
            selected_index=target.selected_index,
            best_score=target.best_score,
            threshold=target.threshold,
        )

    def make_text_target(
        video: Video, frame_index: int, text: str, threshold: float | None, mode: str, transcript: str | None
    ) -> Target:
        """Blocking: parse the command, embed the queries once, detect on the chosen frame."""
        det: DetectorLike = app.state.detector
        threshold = settings.text_threshold if threshold is None else threshold
        target = Target(
            id=uuid.uuid4().hex, video=video, mode=mode, frame_index=frame_index, candidates=[],
            selected_index=None, query=None, threshold=threshold, queries=to_queries(text), transcript=transcript,
        )
        if not target.queries:
            logger.info("[%s target] no object name found in %r", mode, text)
        if target.queries:
            frame = load_frame(video, frame_index)
            logger.info(
                "[%s target] received: frame %d (%dx%d), queries %s -> running OWLv2 ...",
                mode, frame_index, frame.shape[1], frame.shape[0], target.queries,
            )
            target.query = det.embed_text(target.queries)
            started = time.perf_counter()
            result = det.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), target.query, threshold)
            logger.info(
                "[%s target] frame %d (%dx%d), queries %s, threshold %.2f -> %d box(es), best score %.3f, %.2fs",
                mode, frame_index, frame.shape[1], frame.shape[0], target.queries, threshold,
                len(result.detections), result.best_score, time.perf_counter() - started,
            )
            for det_ in result.detections[: settings.max_candidates]:
                logger.info("    %s  score %.3f  box %s", det_.label, det_.score, det_.box)
            target.candidates = result.detections[: settings.max_candidates]
            target.best_score = result.best_score
            target.selected_index = 0 if target.candidates else None  # highest score by default
        targets[target.id] = target
        return target

    # ---- REST ----------------------------------------------------------------

    @app.get("/api/settings", response_model=PublicSettings, summary="Settings the frontend needs")
    async def public_settings() -> PublicSettings:
        """Defaults for the UI (threshold slider, minimum box size) and environment info."""
        mt: MultiTrackerLike | None = app.state.multi_tracker
        return PublicSettings(
            text_threshold=settings.text_threshold,
            redetect_enabled=settings.redetect_enabled,
            redetect_interval=settings.redetect_interval,
            lost_redetect_interval=settings.lost_redetect_interval,
            min_box_size=settings.min_box_size,
            max_upload_mb=settings.max_upload_mb,
            library_available=settings.video_dir is not None and settings.video_dir.is_dir(),
            device=resolve_device(settings.device),
            detector_model=settings.detector_model,
            whisper_model=settings.whisper_model,
            ffmpeg_available=ffmpeg_available(),
            yolo_available=mt is not None,
            yolo_model=mt.model_name if mt is not None else None,
            yolo_classes=list(mt.names) if mt is not None else [],
            yolo_default_classes=default_classes(list(mt.names), settings.yolo_classes) if mt is not None else [],
            yolo_conf=settings.yolo_conf,
            yolo_tracker=settings.yolo_tracker,
            yolo_error=app.state.yolo_error,
            image_search_available=bool(app.state.image_search_available),
            embedding_model=app.state.image_index.model_name if app.state.image_index is not None else settings.embedding_model,
            image_dir_configured=(
                app.state.image_index.has_configured_dirs
                if app.state.image_index is not None
                else (settings.image_dir is not None and settings.image_dir.is_dir())
            ),
            image_search_top_k=settings.image_search_top_k,
            image_search_error=app.state.image_search_error,
        )

    @app.post("/api/videos", response_model=VideoOut, summary="Upload a video")
    async def upload_video(file: UploadFile = File(description="video file (multipart)")) -> VideoOut:
        """Store the upload on disk and return its metadata. Responds 413 if the file is larger than
        `MAX_UPLOAD_MB` and 415 if OpenCV cannot decode it.

        Files are stored under a hash of their content, so uploading the same video again reuses the
        copy already on disk instead of adding another one."""
        video_id = uuid.uuid4().hex
        suffix = Path(file.filename or "").suffix.lower()
        if not suffix.isascii() or not suffix[1:].isalnum() or len(suffix) > 8:
            suffix = ""
        part = settings.upload_dir / f"{video_id}{suffix}.part"
        path: Path | None = None
        created = False
        limit = settings.max_upload_mb * 1024 * 1024
        size = 0
        digest = hashlib.sha256()
        try:
            with part.open("wb") as out:
                def write(chunk: bytes) -> None:
                    out.write(chunk)
                    digest.update(chunk)

                while chunk := await file.read(UPLOAD_CHUNK):
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, f"The file is larger than the {settings.max_upload_mb} MB upload limit.")
                    await run_in_threadpool(write, chunk)
            path = settings.upload_dir / f"{digest.hexdigest()[:32]}{suffix}"
            if path.is_file() and path.stat().st_size == size:
                part.unlink()  # the same video was uploaded before: keep one copy
                logger.info("Upload %r is already stored as %s; reusing it.", file.filename, path.name)
            else:
                part.replace(path)
                created = True
            info = await run_in_threadpool(probe, path)
        except UnsupportedVideoError as exc:
            if created and path is not None:
                path.unlink(missing_ok=True)
            raise HTTPException(415, f"Unsupported video format: {exc}. Try an MP4 (H.264) or WebM file.") from exc
        except BaseException:
            part.unlink(missing_ok=True)
            if created and path is not None:
                path.unlink(missing_ok=True)
            raise
        videos[video_id] = Video(video_id, path, info)
        return VideoOut(video_id=video_id, **info.__dict__)

    def library_files() -> dict[str, Path]:
        """Blocking. Video files directly inside VIDEO_DIR, by file name (empty if VIDEO_DIR is off)."""
        folder = settings.video_dir
        if folder is None or not folder.is_dir():
            return {}
        return {
            p.name: p
            for p in sorted(folder.iterdir(), key=lambda p: p.name.lower())
            if p.suffix.lower() in VIDEO_EXTENSIONS and p.is_file()
        }

    cache_lock = threading.Lock()  # one copy into VIDEO_CACHE_DIR at a time

    def cached_copy(src: Path) -> Path:
        """Blocking. Copy ``src`` into VIDEO_CACHE_DIR (once) and return the copy. Least recently
        opened copies are removed to stay under VIDEO_CACHE_MAX_GB. Raises OSError if it can't fit."""
        cache = settings.video_cache_dir
        cache.mkdir(parents=True, exist_ok=True)
        dst = cache / src.name
        size = src.stat().st_size
        limit = int(settings.video_cache_max_gb * 1e9)
        with cache_lock:
            if dst.is_file() and dst.stat().st_size == size:
                os.utime(dst)  # mark as recently opened
                logger.info("%s is already in the cache (%s).", src.name, cache)
                return dst
            if size > limit:
                raise OSError(f"the video is {size / 1e9:.1f} GB, more than VIDEO_CACHE_MAX_GB ({settings.video_cache_max_gb} GB)")
            others = sorted((f for f in cache.iterdir() if f.is_file() and f != dst), key=lambda f: f.stat().st_mtime)
            used = sum(f.stat().st_size for f in others)
            while others and (used + size > limit or shutil.disk_usage(cache).free < size + 100_000_000):
                old = others.pop(0)  # least recently opened first
                used -= old.stat().st_size
                for vid in [k for k, v in videos.items() if v.path == old]:
                    del videos[vid]
                old.unlink(missing_ok=True)
                logger.info("Removed %s from the cache to make room.", old.name)
            if shutil.disk_usage(cache).free < size + 100_000_000:
                raise OSError(f"not enough free space in {cache} for {size / 1e9:.1f} GB")
            logger.info("Copying %s (%.0f MB) to %s ...", src.name, size / 1e6, cache)
            started = time.perf_counter()
            part = dst.with_name(dst.name + ".part")
            try:
                shutil.copyfile(src, part)
                part.replace(dst)
            finally:
                part.unlink(missing_ok=True)
            seconds = time.perf_counter() - started
            logger.info("Copied %s in %.1fs (%.0f MB/s).", src.name, seconds, size / 1e6 / max(seconds, 1e-6))
            return dst

    @app.get("/api/library", response_model=list[LibraryVideo], summary="Videos on the server")
    async def list_library() -> list[LibraryVideo]:
        """Videos in `VIDEO_DIR` that can be opened without uploading (empty if `VIDEO_DIR` is not set)."""
        def build() -> list[LibraryVideo]:
            return [LibraryVideo(name=n, size_mb=round(p.stat().st_size / 1e6, 1)) for n, p in library_files().items()]
        return await run_in_threadpool(build)

    @app.post("/api/library/open", response_model=VideoOut, summary="Open a video on the server")
    async def open_library_video(body: LibraryOpenIn) -> VideoOut:
        """Like an upload, but the file comes from `VIDEO_DIR`: read in place, or, if `VIDEO_CACHE_DIR` is
        set, first copied there (e.g. to RAM). Responds 404 for a name not listed by `GET /api/library`,
        415 if OpenCV cannot decode it and 507 if it does not fit in the cache."""
        path = (await run_in_threadpool(library_files)).get(body.name)
        if path is None:  # only names that are really in the folder: no path tricks
            raise HTTPException(404, f"No video named {body.name!r} in the server's video folder.")
        if settings.video_cache_dir is not None:
            try:
                path = await run_in_threadpool(cached_copy, path)
            except OSError as exc:
                raise HTTPException(507, f"Could not copy the video to the cache: {exc}") from exc
        try:
            info = await run_in_threadpool(probe, path)
        except UnsupportedVideoError as exc:
            raise HTTPException(415, f"Unsupported video format: {exc}. Try an MP4 (H.264) or WebM file.") from exc
        video_id = uuid.uuid4().hex
        videos[video_id] = Video(video_id, path, info)
        logger.info("Opened %s (%dx%d, %d frames) from %s.", path.name, info.width, info.height, info.frame_count, path.parent)
        return VideoOut(video_id=video_id, **info.__dict__)

    @app.get("/api/videos/{video_id}", response_model=VideoOut, summary="Video metadata")
    async def video_metadata(video_id: str) -> VideoOut:
        """fps, resolution and frame count of an uploaded video."""
        video = get_video(video_id)
        return VideoOut(video_id=video.id, **video.info.__dict__)

    @app.get(
        "/api/videos/{video_id}/file",
        summary="Download / stream the video",
        response_class=FileResponse,
        responses={200: {"content": {"video/*": {}}}, 206: {"description": "Partial content (Range request)"}},
    )
    async def video_file(video_id: str) -> FileResponse:
        """Serves the original file with HTTP Range support so the browser can seek."""
        video = get_video(video_id)
        media_type = mimetypes.guess_type(video.path.name)[0] or "application/octet-stream"
        return FileResponse(video.path, media_type=media_type)

    @app.get(
        "/api/videos/{video_id}/frames/{frame_index}",
        summary="One frame as JPEG",
        response_class=Response,
        responses={200: {"content": {"image/jpeg": {}}}},
    )
    async def video_frame(video_id: str, frame_index: int) -> Response:
        """The frame exactly as the backend decodes it (useful to check frame alignment with the browser)."""
        video = get_video(video_id)
        frame = await run_in_threadpool(load_frame, video, frame_index)
        ok, jpeg = cv2.imencode(".jpg", frame)
        if not ok:
            raise HTTPException(500, "Could not encode the frame.")
        return Response(jpeg.tobytes(), media_type="image/jpeg")

    @app.post("/api/videos/{video_id}/targets/text", response_model=TargetOut, summary="Pick a target by text")
    async def target_from_text(video_id: str, body: TextTargetIn) -> TargetOut:
        """Parse the text into object names, run OWLv2 on the frame and return scored candidates
        (best first, the first one selected). Nothing found is not an error: `candidates` is empty and
        `best_score` tells how close the best box was."""
        video = get_video(video_id)
        if not to_queries(body.text):
            raise HTTPException(422, "No object name found in the text. Type an object, e.g. 'red car'.")
        target = await run_in_threadpool(make_text_target, video, body.frame_index, body.text, body.threshold, "text", None)
        return target_out(target)

    @app.post("/api/videos/{video_id}/targets/voice", response_model=TargetOut, summary="Pick a target by voice")
    async def target_from_voice(
        video_id: str,
        audio: UploadFile = File(description="recorded command, e.g. WebM/Opus from MediaRecorder"),
        frame_index: int = Form(ge=0, description="frame to detect on"),
        threshold: float | None = Form(None, ge=0.0, le=1.0, description="score threshold; default TEXT_THRESHOLD"),
    ) -> TargetOut:
        """Transcribe the audio with Whisper, then behave exactly like the text route. The response
        includes the `transcript`. Responds 503 if ffmpeg is missing and 400 if the audio cannot be decoded."""
        video = get_video(video_id)
        if frame_index >= video.info.frame_count:
            raise HTTPException(422, f"frame_index {frame_index} is outside the video.")
        data = await audio.read()
        try:
            started = time.perf_counter()
            logger.info("[voice] received %.1f KB of audio, transcribing ...", len(data) / 1024)
            transcript = await run_in_threadpool(app.state.transcriber.transcribe, data)
            logger.info("[voice] heard %r in %.2fs", transcript, time.perf_counter() - started)
        except FfmpegMissingError as exc:
            raise HTTPException(503, str(exc)) from exc
        except AudioDecodeError as exc:
            raise HTTPException(400, str(exc)) from exc
        target = await run_in_threadpool(make_text_target, video, frame_index, transcript, threshold, "voice", transcript)
        return target_out(target)

    @app.post("/api/videos/{video_id}/targets/box", response_model=TargetOut, summary="Pick a target by drawing a box")
    async def target_from_box(video_id: str, body: BoxTargetIn) -> TargetOut:
        """The drawn box is the initial box (no detection is run for it). The region is cropped and kept
        as the template used for re-detection during tracking."""
        video = get_video(video_id)
        box = clamp_box(body.box, video.info.width, video.info.height)
        if box[2] - box[0] < settings.min_box_size or box[3] - box[1] < settings.min_box_size:
            raise HTTPException(422, f"The box is too small: draw at least {settings.min_box_size}x{settings.min_box_size} pixels.")

        def build() -> Target:
            frame = load_frame(video, body.frame_index)
            template = cv2.cvtColor(frame[box[1] : box[3], box[0] : box[2]], cv2.COLOR_BGR2RGB)
            logger.info("[box target] received: frame %d, box %s -> embedding the template with OWLv2 ...", body.frame_index, box)
            started = time.perf_counter()
            query = app.state.detector.embed_template(np.ascontiguousarray(template))
            logger.info(
                "[box target] frame %d, box %s (%dx%d px) -> template embedded in %.2fs",
                body.frame_index, box, box[2] - box[0], box[3] - box[1], time.perf_counter() - started,
            )
            return Target(
                id=uuid.uuid4().hex, video=video, mode="box", frame_index=body.frame_index,
                candidates=[Detection(box, 1.0, USER_BOX_LABEL)], selected_index=0, query=query,
            )

        target = await run_in_threadpool(build)
        targets[target.id] = target
        return target_out(target)

    @app.post("/api/targets/{target_id}/select", response_model=SelectOut, summary="Choose a different candidate")
    async def select_candidate(target_id: str, body: SelectIn) -> SelectOut:
        """Select which candidate box tracking will start from."""
        target = get_target(target_id)
        if body.candidate_index >= len(target.candidates):
            raise HTTPException(422, f"candidate_index must be below {len(target.candidates)}.")
        target.selected_index = body.candidate_index
        return SelectOut(target_id=target.id, selected_index=target.selected_index)

    # ---- tracking WebSocket ----------------------------------------------------

    def build_session(target: Target, threshold: float | None, stats: dict) -> TrackingSession:
        """``stats`` is shared with run_tracking: current frame index in, detector call count/time out."""
        det: DetectorLike = app.state.detector
        query = target.query
        assert query is not None
        if target.mode == "box":
            drift_min_score = settings.template_drift_min_score
            min_score, rel_threshold = settings.template_min_score, settings.template_rel_threshold
        else:
            drift_min_score = settings.drift_min_score
            min_score = threshold if threshold is not None else target.threshold
            if min_score is None:
                min_score = settings.text_threshold
            rel_threshold = 0.0

        def redetect(frame_bgr: np.ndarray) -> list[Detection]:
            logger.info("[track] frame %d: running detector ...", stats["frame"])
            started = time.perf_counter()
            result = det.detect(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), query, min_score, rel_threshold)
            elapsed = time.perf_counter() - started
            stats["detector_calls"] += 1
            stats["detector_seconds"] += elapsed
            top = result.detections[0] if result.detections else None
            logger.info(
                "[track] frame %d: detector -> %d box(es), best score %.3f%s, %.2fs",
                stats["frame"], len(result.detections), result.best_score,
                f", top box {top.box}" if top else "", elapsed,
            )
            return result.detections

        params = SessionParams(
            redetect_interval=settings.redetect_interval,
            lost_redetect_interval=settings.lost_redetect_interval,
            drift_iou=settings.drift_iou,
            drift_min_score=drift_min_score,
            max_misses=settings.max_misses,
            redetect_enabled=settings.redetect_enabled,
        )
        return TrackingSession(CSRTTracker, redetect, params)

    async def run_tracking(ws: WebSocket, target: Target, from_frame: int, threshold: float | None, stop: asyncio.Event) -> None:
        """Read frames with OpenCV, run the session, send one JSON message per frame."""
        stats = {"frame": from_frame, "detector_calls": 0, "detector_seconds": 0.0}
        session = build_session(target, threshold, stats)
        started = time.perf_counter()
        frames_done = 0
        last_state: str | None = None
        last_progress = started
        logger.info(
            "[track] start: %s target, frames %d..%d, %s, %s", target.mode, from_frame,
            target.video.info.frame_count - 1, target.queries or "template from drawn box",
            f"re-detection every {settings.redetect_interval} frames" if settings.redetect_enabled
            else "tracker only (REDETECT_ENABLED is off: OWLv2 will not run again)",
        )
        selected = target.candidates[target.selected_index or 0]
        # Frames are decoded ahead on their own thread, so decoding overlaps with CSRT/OWLv2.
        reader = PrefetchReader(target.video.path, from_frame, target.video.info.frame_count)

        def process() -> tuple[int, FrameResult] | None:  # blocking; runs in a worker thread
            item = reader.next()
            if item is None:
                return None
            index, frame = item
            stats["frame"] = index
            if index != from_frame:
                return index, session.step(frame)
            if from_frame == target.frame_index:  # the frame the box was chosen on
                if target.mode == "box":
                    return index, session.begin(frame, selected.box, None, SOURCE_USER)
                return index, session.begin(frame, selected.box, selected.score, SOURCE_DETECTOR)
            return index, session.begin_lost(frame)  # box unknown on this frame: detect first

        try:
            while not stop.is_set():
                item = await asyncio.to_thread(process)
                if item is None:  # end of the video (or more frames reported than can be decoded)
                    break
                index, result = item
                frames_done += 1
                now = time.perf_counter()
                if now - last_progress >= settings.log_interval:
                    logger.info(
                        "[track] frame %d of %d, %.1f fps | %s, box %s, score %s",
                        index, target.video.info.frame_count - 1, frames_done / (now - started),
                        result.state, result.box, "-" if result.score is None else f"{result.score:.2f}",
                    )
                    last_progress = now
                if result.state != last_state:
                    logger.info("[track] frame %d: state -> %s", index, result.state.upper())
                    last_state = result.state
                elif result.source == SOURCE_DETECTOR:
                    logger.info("[track] frame %d: tracker re-initialised on detector box %s", index, result.box)
                await ws.send_json({
                    "frame_index": index, "box": result.box, "score": result.score,
                    "state": result.state, "source": result.source,
                })
            if not stop.is_set():
                await ws.send_json({"done": True})
        except (WebSocketDisconnect, RuntimeError) as exc:  # client went away mid-send
            logger.info("tracking stream ended: %s", exc or type(exc).__name__)
        except Exception as exc:
            logger.exception("tracking failed")
            try:
                await ws.send_json({"error": f"Tracking failed: {exc}"})
            except Exception:
                pass
        finally:
            reader.close()
            elapsed = time.perf_counter() - started
            logger.info(
                "[track] %s: %d frames in %.1fs (%.1f fps), %d detector calls taking %.1fs",
                "stopped" if stop.is_set() else "finished", frames_done, elapsed,
                frames_done / elapsed if elapsed > 0 else 0.0, stats["detector_calls"], stats["detector_seconds"],
            )

    async def control_loop(ws: WebSocket, on_start: Callable[[dict, asyncio.Event], "str | Awaitable[None]"]) -> None:
        """Shared start/stop protocol of both tracking WebSockets.

        ``on_start(message, stop)`` validates a start message and returns either an error string
        (sent back to the client) or the coroutine that streams the results."""
        task: asyncio.Task[None] | None = None
        stop = asyncio.Event()

        async def reply(message: dict) -> bool:
            """Send to the client; False if it has already closed the connection (the browser
            sends "stop" and closes right away, so the "stopped" reply often has nobody to go to)."""
            try:
                await ws.send_json(message)
                return True
            except (WebSocketDisconnect, RuntimeError):  # starlette's WebSocketDisconnected is a RuntimeError
                return False

        async def halt() -> None:
            nonlocal task
            if task is not None:
                stop.set()
                await task  # the worker finishes its current frame, then exits
                task = None

        try:
            while True:
                message = await ws.receive_json()
                action = message.get("action") if isinstance(message, dict) else None
                if action == "start":
                    await halt()
                    stop = asyncio.Event()
                    job = on_start(message, stop)
                    if isinstance(job, str):
                        if not await reply({"error": job}):
                            return
                        continue
                    task = asyncio.create_task(job)
                elif action == "stop":
                    await halt()
                    if not await reply({"stopped": True}):
                        return
                elif not await reply({"error": 'Unknown action. Use {"action": "start", "from_frame": n} or {"action": "stop"}.'}):
                    return
        except WebSocketDisconnect:
            pass
        except Exception:  # malformed JSON etc.
            logger.exception("websocket error")
        finally:
            await halt()

    @app.websocket("/api/ws/track/{target_id}")
    async def track(ws: WebSocket, target_id: str) -> None:
        await ws.accept()
        target = targets.get(target_id)
        if target is None or target.selected_index is None or target.query is None:
            await ws.send_json({"error": "Unknown target_id, or the target has no selected candidate."})
            await ws.close(code=1008)
            return

        def on_start(message: dict, stop: asyncio.Event) -> "str | Awaitable[None]":
            from_frame = message.get("from_frame", target.frame_index)
            threshold = message.get("threshold")
            if not isinstance(from_frame, int) or not 0 <= from_frame < target.video.info.frame_count:
                return "from_frame is outside the video."
            if threshold is not None and not (isinstance(threshold, (int, float)) and 0 <= threshold <= 1):
                return "threshold must be a number between 0 and 1."
            return run_tracking(ws, target, from_frame, threshold, stop)

        await control_loop(ws, on_start)

    # ---- multi-object tracking (YOLO + ByteTrack, "People & vehicles" mode) --------

    async def run_multi_tracking(
        ws: WebSocket, video: Video, from_frame: int, conf: float, classes: list[str], stop: asyncio.Event
    ) -> None:
        """Track every object of ``classes`` from ``from_frame`` to the end; one message per frame."""
        mt: MultiTrackerLike = app.state.multi_tracker
        class_ids = [mt.names.index(c) for c in classes]
        started = time.perf_counter()
        frames_done = 0
        last_progress = started
        unique: dict[str, set[int]] = {}
        logger.info(
            "[track-all] start: %s, frames %d..%d, classes %s, confidence >= %.2f, tracker %s",
            mt.model_name, from_frame, video.info.frame_count - 1, classes, conf, settings.yolo_tracker,
        )
        # Frames are decoded ahead on their own thread (also while the model loads), so decoding
        # overlaps with YOLO + ByteTrack.
        reader = PrefetchReader(video.path, from_frame, video.info.frame_count)
        try:
            run = await asyncio.to_thread(mt.new_run, conf, class_ids)

            def process():  # blocking; runs in a worker thread
                item = reader.next()
                return None if item is None else (item[0], run.update(item[1]))

            while not stop.is_set():
                item = await asyncio.to_thread(process)
                if item is None:  # end of the video (or more frames reported than can be decoded)
                    break
                index, objects = item
                frames_done += 1
                for obj in objects:
                    unique.setdefault(obj.label, set()).add(obj.id)
                now = time.perf_counter()
                if now - last_progress >= settings.log_interval:
                    logger.info(
                        "[track-all] frame %d of %d, %.1f fps | in frame: %s | unique so far: %s",
                        index, video.info.frame_count - 1, frames_done / (now - started),
                        _objects_summary(objects), _count_summary(unique),
                    )
                    last_progress = now
                await ws.send_json({
                    "frame_index": index,
                    "objects": [{"id": o.id, "box": o.box, "score": round(o.score, 4), "label": o.label} for o in objects],
                })
            if not stop.is_set():
                await ws.send_json({"done": True})
        except (WebSocketDisconnect, RuntimeError) as exc:  # client went away mid-send
            logger.info("tracking stream ended: %s", exc or type(exc).__name__)
        except Exception as exc:
            logger.exception("multi-object tracking failed")
            try:
                await ws.send_json({"error": f"Tracking failed: {exc}"})
            except Exception:
                pass
        finally:
            reader.close()
            elapsed = time.perf_counter() - started
            logger.info(
                "[track-all] %s: %d frames in %.1fs (%.1f fps), unique objects: %s",
                "stopped" if stop.is_set() else "finished", frames_done, elapsed,
                frames_done / elapsed if elapsed > 0 else 0.0, _count_summary(unique),
            )

    @app.websocket("/api/ws/track-all/{video_id}")
    async def track_all(ws: WebSocket, video_id: str) -> None:
        """People & vehicles mode: client sends {"action": "start", "from_frame": n, "conf"?: c,
        "classes"?: [names]} or {"action": "stop"}; server sends one
        {frame_index, objects: [{id, box, score, label}]} message per frame, then {"done": true}."""
        await ws.accept()
        video = videos.get(video_id)
        mt: MultiTrackerLike | None = app.state.multi_tracker
        if video is None or mt is None:
            error = "Unknown video_id. Upload the video again." if video is None else (
                app.state.yolo_error or "No YOLO model is loaded.")
            await ws.send_json({"error": error})
            await ws.close(code=1008)
            return

        def on_start(message: dict, stop: asyncio.Event) -> "str | Awaitable[None]":
            from_frame = message.get("from_frame", 0)
            conf = message.get("conf", settings.yolo_conf)
            classes = message.get("classes")
            if not isinstance(from_frame, int) or not 0 <= from_frame < video.info.frame_count:
                return "from_frame is outside the video."
            if not (isinstance(conf, (int, float)) and not isinstance(conf, bool) and 0 <= conf <= 1):
                return "conf must be a number between 0 and 1."
            if classes is None:
                classes = default_classes(list(mt.names), settings.yolo_classes)
            if not isinstance(classes, list) or not all(isinstance(c, str) for c in classes):
                return "classes must be a list of class names."
            if not classes:
                return "Tick at least one class to track."
            unknown = [c for c in classes if c not in mt.names]
            if unknown:
                return f"Unknown class name(s) {unknown}. The model has: {', '.join(mt.names)}."
            return run_multi_tracking(ws, video, from_frame, float(conf), list(dict.fromkeys(classes)), stop)

        await control_loop(ws, on_start)

    # ---- multimodal image corpus search (EmbeddingGemma 2) ---------------------

    def get_image_index() -> ImageCorpusIndex:
        idx: ImageCorpusIndex | None = app.state.image_index
        if idx is None:
            raise HTTPException(503, "Image Search index is not initialised.")
        return idx

    def frame_fps() -> dict[str, float]:
        """Frame rate of every source in the corpus."""
        extra = parse_extra_image_fps(settings.extra_image_fps)
        return {source: extra.get(source, settings.image_frame_fps) for source in get_image_index().source_counts()}

    def make_interval(body: ImageIntervalIn | None) -> FrameInterval | None:
        if body is None or not body.model_dump(exclude_none=True, exclude={"fps"}):
            return None
        for start, end in ((body.frame_from, body.frame_to), (body.time_from, body.time_to)):
            if start is not None and end is not None and end < start:
                raise HTTPException(422, "The interval ends before it starts.")
        if any(not fps > 0 for fps in body.fps.values()):
            raise HTTPException(422, "Frames per second must be more than 0.")
        return FrameInterval(
            source=body.source, video=body.video, first=body.frame_from, last=body.frame_to,
            first_time=body.time_from, last_time=body.time_to, fps={**frame_fps(), **body.fps},
        )

    def form_interval(
        interval: str | None = Form(None, description="part of the corpus to search, as JSON (see ImageIntervalIn)"),
    ) -> FrameInterval | None:
        if not interval:
            return None
        try:
            return make_interval(ImageIntervalIn.model_validate_json(interval))
        except ValidationError as exc:
            raise HTTPException(422, f"Invalid interval: {exc.errors()[0]['msg']}") from exc

    def corpus_image_out(entry: IndexedImage) -> CorpusImageOut:
        video, frame = parse_frame_name(entry.rel_path) or (None, None)
        return CorpusImageOut(
            image_id=entry.id,
            name=entry.name,
            rel_path=entry.rel_path,
            source=entry.source,  # type: ignore[arg-type]
            width=entry.width,
            height=entry.height,
            size_kb=round(entry.size / 1024, 1),
            url=f"/api/images/{entry.id}/file",
            thumb_url=f"/api/images/{entry.id}/thumb?v={entry.mtime_ns}",  # changes with the file: safe to cache
            video=video,
            frame=frame,
        )

    def hits_out(hits: list[SearchHit]) -> list[ImageSearchHitOut]:
        return [ImageSearchHitOut(image=corpus_image_out(h.image), score=round(h.score, 4)) for h in hits]

    @app.get("/api/images/status", response_model=ImageCorpusStatusOut, summary="Image corpus status")
    async def image_corpus_status(
        offset: int = QueryParam(0, ge=0, description="start index into the indexed image list"),
        limit: int = QueryParam(60, ge=1, le=500, description="maximum images returned in this page"),
        check_pending: bool = QueryParam(True, description="false = skip scanning the image folders (much faster)"),
    ) -> ImageCorpusStatusOut:
        """Return EmbeddingGemma availability, indexed image count, pending unindexed files, source counts,
        and one page of indexed images."""
        idx = get_image_index()
        pending = await run_in_threadpool(idx.pending_folder_count) if check_pending else None
        videos_in_corpus = await run_in_threadpool(idx.frame_videos)
        page, total = idx.list_images_page(offset=offset, limit=limit)
        return ImageCorpusStatusOut(
            available=bool(app.state.image_search_available),
            model=idx.model_name,
            model_loaded=idx.model_loaded,
            indexed_count=total,
            pending_count=pending,
            embedding_dim=idx.dim,
            image_dir_configured=idx.has_configured_dirs,
            error=app.state.image_search_error,
            sources=idx.source_counts(),
            has_more=offset + len(page) < total,
            videos=[
                FrameVideoOut(
                    source=v.source, name=v.name, frame_count=v.frame_count, first_frame=v.first_frame, last_frame=v.last_frame
                )
                for v in videos_in_corpus
            ],
            frame_fps=frame_fps(),
            images=[corpus_image_out(e) for e in page],
        )

    @app.get("/api/images/pending", response_model=ImagePendingOut, summary="Count images not indexed yet")
    async def pending_corpus_images() -> ImagePendingOut:
        """Scan the image folders for files that are not in the index. Slow on Google Drive, so the UI asks
        for it separately, after the gallery is already on screen."""
        return ImagePendingOut(pending_count=await run_in_threadpool(get_image_index().pending_folder_count))

    @app.get("/api/images/list", response_model=ImagePageOut, summary="List indexed corpus images")
    async def list_corpus_images(
        offset: int = QueryParam(0, ge=0, description="start index into the indexed image list"),
        limit: int = QueryParam(60, ge=1, le=500, description="maximum images returned in this page"),
        source: str | None = QueryParam(None, description="optional corpus source filter (e.g. 'folder', 'coco', 'upload')"),
    ) -> ImagePageOut:
        """Return a paginated slice of indexed corpus images without re-scanning disk folders."""
        idx = get_image_index()
        page, total = idx.list_images_page(offset=offset, limit=limit, source=source)
        return ImagePageOut(
            total=total,
            offset=offset,
            limit=limit,
            has_more=offset + len(page) < total,
            images=[corpus_image_out(e) for e in page],
        )

    @app.post("/api/images/index", response_model=ImageIndexOut, summary="Index corpus images")
    async def index_image_corpus(body: ImageIndexIn | None = None) -> ImageIndexOut:
        """Scan `IMAGE_DIR` and `IMAGE_UPLOAD_DIR`, compute EmbeddingGemma vectors for any new or changed images,
        and persist the vector cache to `IMAGE_INDEX_DIR`. Pass `rebuild: true` to re-embed all images."""
        idx = get_image_index()
        rebuild = bool(body.rebuild) if body is not None else False
        try:
            stats = await run_in_threadpool(idx.sync, rebuild)
        except ImageSearchUnavailableError as exc:
            raise HTTPException(503, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(500, str(exc)) from exc
        return ImageIndexOut(
            total_indexed=stats.total_indexed,
            newly_indexed=stats.newly_indexed,
            reused=stats.reused,
            removed=stats.removed,
            failed=stats.failed,
            elapsed_seconds=stats.elapsed_seconds,
            embedding_dim=idx.dim,
        )

    @app.post("/api/images/upload", response_model=ImageUploadOut, summary="Upload and index images")
    async def upload_corpus_images(
        files: list[UploadFile] = File(description="one or more image files to add to the searchable corpus"),
    ) -> ImageUploadOut:
        """Upload one or more images to `IMAGE_UPLOAD_DIR`, embed them immediately with EmbeddingGemma,
        and add them to the searchable corpus."""
        idx = get_image_index()
        if not files:
            raise HTTPException(422, "Upload at least one image file.")
        limit = settings.max_upload_mb * 1024 * 1024
        payload: list[tuple[str, bytes]] = []
        total_bytes = 0
        for upload in files:
            data = await upload.read()
            total_bytes += len(data)
            if total_bytes > limit:
                raise HTTPException(413, f"Uploaded images exceed the {settings.max_upload_mb} MB limit.")
            payload.append((upload.filename or "image.jpg", data))
        try:
            added, skipped = await run_in_threadpool(idx.add_uploads, payload)
        except ImageSearchUnavailableError as exc:
            raise HTTPException(503, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(500, str(exc)) from exc
        if not added and skipped:
            raise HTTPException(415, "No valid images could be added: " + "; ".join(skipped[:5]))
        return ImageUploadOut(
            added=[corpus_image_out(e) for e in added],
            skipped=skipped,
            total_indexed=idx.count,
        )

    @app.delete("/api/images/{image_id}", response_model=ImageDeleteOut, summary="Remove an uploaded image")
    async def delete_corpus_image(image_id: str) -> ImageDeleteOut:
        """Delete a browser-uploaded image from disk and the vector index. Server-folder images are read-only."""
        idx = get_image_index()
        try:
            removed = await run_in_threadpool(idx.delete_upload, image_id)
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        if not removed:
            raise HTTPException(404, "Unknown image_id.")
        return ImageDeleteOut(deleted=True, image_id=image_id, total_indexed=idx.count)

    @app.get(
        "/api/images/{image_id}/file",
        summary="Download full-resolution corpus image",
        response_class=FileResponse,
        responses={200: {"content": {"image/*": {}}}},
    )
    async def corpus_image_file(image_id: str) -> FileResponse:
        """Serve the original full-resolution image file for an indexed corpus image."""
        entry = get_image_index().get_image(image_id)
        if entry is None or not entry.path.is_file():
            raise HTTPException(404, "Unknown image_id.")
        media_type = mimetypes.guess_type(entry.path.name)[0] or "application/octet-stream"
        return FileResponse(entry.path, media_type=media_type)

    @app.get(
        "/api/images/{image_id}/thumb",
        summary="Corpus image thumbnail (JPEG)",
        response_class=Response,
        responses={200: {"content": {"image/jpeg": {}}}},
    )
    async def corpus_image_thumb(image_id: str) -> Response:
        """Serve a resized JPEG thumbnail for snappy gallery rendering."""
        jpeg = await run_in_threadpool(get_image_index().render_thumbnail, image_id)
        if jpeg is None:
            raise HTTPException(404, "Unknown image_id.")
        # thumb_url carries the file's mtime, so the browser may keep it: the gallery does not
        # re-download every thumbnail after each search.
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

    @app.post("/api/images/search/text", response_model=ImageSearchOut, summary="Search image corpus by text")
    async def search_images_by_text(body: ImageTextSearchIn) -> ImageSearchOut:
        """Embed a natural-language text query with EmbeddingGemma and return the top matching corpus images."""
        idx = get_image_index()
        query = body.query.strip()
        if not query:
            raise HTTPException(422, "Type a search query first.")
        interval = make_interval(body.interval)
        top_k = body.top_k if body.top_k is not None else settings.image_search_top_k
        started = time.perf_counter()
        try:
            hits = await run_in_threadpool(idx.search_text, query, top_k, body.min_score, interval)
        except ImageSearchUnavailableError as exc:
            raise HTTPException(503, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(500, str(exc)) from exc
        return ImageSearchOut(
            mode="text",
            query=query,
            indexed_count=idx.count,
            searched_count=idx.count_in(interval),
            elapsed_seconds=round(time.perf_counter() - started, 3),
            hits=hits_out(hits),
        )

    @app.post("/api/images/search/image", response_model=ImageSearchOut, summary="Search image corpus by image")
    async def search_images_by_image(
        file: UploadFile = File(description="reference image to match against the corpus"),
        top_k: int | None = Form(None, ge=1, le=200, description="maximum matches to return"),
        min_score: float = Form(-1.0, ge=-1.0, le=1.0, description="minimum cosine similarity score"),
        interval: FrameInterval | None = Depends(form_interval),
    ) -> ImageSearchOut:
        """Embed an uploaded reference image with EmbeddingGemma and return visually similar corpus images."""
        idx = get_image_index()
        raw = await file.read()
        try:
            with Image.open(io.BytesIO(raw)) as img:
                pil_img = img.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(415, f"Unsupported or unreadable image file: {exc}") from exc
        limit = top_k if top_k is not None else settings.image_search_top_k
        started = time.perf_counter()
        try:
            hits = await run_in_threadpool(idx.search_image, pil_img, limit, min_score, None, interval)
        except ImageSearchUnavailableError as exc:
            raise HTTPException(503, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(500, str(exc)) from exc
        return ImageSearchOut(
            mode="image",
            query=file.filename or "reference image",
            indexed_count=idx.count,
            searched_count=idx.count_in(interval),
            elapsed_seconds=round(time.perf_counter() - started, 3),
            hits=hits_out(hits),
        )

    @app.post(
        "/api/images/search/similar/{image_id}",
        response_model=ImageSearchOut,
        summary="Find corpus images similar to an existing corpus image",
    )
    async def search_images_similar(image_id: str, body: ImageSimilarSearchIn | None = None) -> ImageSearchOut:
        """Use an indexed corpus image as the query to retrieve other visually similar images. Its stored
        vector is the query, so neither the model nor the image file is needed."""
        idx = get_image_index()
        entry = idx.get_image(image_id)
        if entry is None:
            raise HTTPException(404, "Unknown image_id.")
        top_k = body.top_k if body is not None and body.top_k is not None else settings.image_search_top_k
        min_score = body.min_score if body is not None else -1.0
        interval = make_interval(body.interval if body is not None else None)

        started = time.perf_counter()
        hits = await run_in_threadpool(idx.search_similar, image_id, top_k, min_score, interval)
        if hits is None:  # removed since the lookup above
            raise HTTPException(404, "Unknown image_id.")
        return ImageSearchOut(
            mode="image",
            query=entry.name,
            indexed_count=idx.count,
            searched_count=idx.count_in(interval),
            elapsed_seconds=round(time.perf_counter() - started, 3),
            hits=hits_out(hits),
        )

    @app.post("/api/images/search/voice", response_model=ImageSearchOut, summary="Search image corpus by voice")
    async def search_images_by_voice(
        audio: UploadFile = File(description="recorded voice search query, e.g. WebM/Opus from MediaRecorder"),
        top_k: int | None = Form(None, ge=1, le=200, description="maximum matches to return"),
        min_score: float = Form(-1.0, ge=-1.0, le=1.0, description="minimum cosine similarity score"),
        interval: FrameInterval | None = Depends(form_interval),
    ) -> ImageSearchOut:
        """Transcribe the recorded speech with Whisper, then run EmbeddingGemma text search over the image corpus."""
        idx = get_image_index()
        data = await audio.read()
        try:
            started = time.perf_counter()
            logger.info("[image-search/voice] received %.1f KB of audio, transcribing ...", len(data) / 1024)
            transcript = await run_in_threadpool(app.state.transcriber.transcribe, data)
            logger.info("[image-search/voice] heard %r in %.2fs", transcript, time.perf_counter() - started)
        except FfmpegMissingError as exc:
            raise HTTPException(503, str(exc)) from exc
        except AudioDecodeError as exc:
            raise HTTPException(400, str(exc)) from exc
        query = transcript.strip()
        if not query:
            raise HTTPException(422, "Could not hear a search query in the recording. Try again.")
        limit = top_k if top_k is not None else settings.image_search_top_k
        try:
            hits = await run_in_threadpool(idx.search_text, query, limit, min_score, interval)
        except ImageSearchUnavailableError as exc:
            raise HTTPException(503, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(500, str(exc)) from exc
        return ImageSearchOut(
            mode="voice",
            query=query,
            transcript=transcript,
            indexed_count=idx.count,
            searched_count=idx.count_in(interval),
            elapsed_seconds=round(time.perf_counter() - started, 3),
            hits=hits_out(hits),
        )

    # ---- static frontend (last, so /api routes win) ------------------------------

    if FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

    return app


app = create_app()
