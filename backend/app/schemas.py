"""Request / response models. Boxes are always [x1, y1, x2, y2] integer pixels in the
original video resolution."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

BoxField = Annotated[
    list[int],
    Field(min_length=4, max_length=4, description="[x1, y1, x2, y2] integer pixels, original video resolution"),
]


class VideoOut(BaseModel):
    video_id: str
    fps: float
    width: int
    height: int
    frame_count: int


class LibraryVideo(BaseModel):
    name: str = Field(description="file name inside VIDEO_DIR")
    size_mb: float


class LibraryOpenIn(BaseModel):
    name: str = Field(min_length=1, max_length=500, description="file name from GET /api/library")


class TextTargetIn(BaseModel):
    frame_index: int = Field(ge=0, description="frame to detect on")
    text: str = Field(min_length=1, max_length=300, description='object name or command, e.g. "find the red car"')
    threshold: float | None = Field(None, ge=0.0, le=1.0, description="score threshold; default TEXT_THRESHOLD")


class BoxTargetIn(BaseModel):
    frame_index: int = Field(ge=0, description="frame the box was drawn on")
    box: BoxField


class Candidate(BaseModel):
    box: BoxField
    score: float = Field(description="detector confidence 0..1 (1.0 for a user-drawn box)")
    label: str


class TargetOut(BaseModel):
    target_id: str
    mode: Literal["text", "voice", "box"]
    frame_index: int
    transcript: str | None = Field(None, description="voice mode: what Whisper heard")
    queries: list[str] | None = Field(None, description="text/voice mode: object names parsed from the command")
    candidates: list[Candidate]
    selected_index: int | None = Field(description="index into candidates; null when nothing was found")
    best_score: float | None = Field(
        None, description="best raw detector score in the frame, also reported when nothing passed the threshold"
    )
    threshold: float | None = Field(None, description="score threshold that was applied")


class SelectIn(BaseModel):
    candidate_index: int = Field(ge=0)


class SelectOut(BaseModel):
    target_id: str
    selected_index: int


class TrackMessage(BaseModel):
    """One WebSocket message per processed frame (documentation of the stream format)."""

    frame_index: int
    box: BoxField | None
    score: float | None
    state: Literal["tracking", "lost"]
    source: Literal["tracker", "detector", "user"] | None


class PublicSettings(BaseModel):
    text_threshold: float
    redetect_enabled: bool
    redetect_interval: int
    lost_redetect_interval: int
    min_box_size: int
    max_upload_mb: int
    library_available: bool = Field(False, description="VIDEO_DIR is set: videos can be opened from the server")
    device: str
    detector_model: str
    whisper_model: str
    ffmpeg_available: bool
    yolo_available: bool = Field(description="a YOLO .pt is loaded: the People & vehicles mode can be used")
    yolo_model: str | None = Field(None, description="file name of the loaded YOLO model")
    yolo_classes: list[str] = Field(default_factory=list, description="all class names of the YOLO model")
    yolo_default_classes: list[str] = Field(default_factory=list, description="classes ticked by default")
    yolo_conf: float
    yolo_tracker: str
    yolo_error: str | None = Field(None, description="why the People & vehicles mode is unavailable")
    image_search_available: bool = Field(
        False, description="EmbeddingGemma image corpus search is ready to use"
    )
    embedding_model: str = Field("google/embeddinggemma-2", description="multimodal embedding model for Image Search")
    image_dir_configured: bool = Field(False, description="IMAGE_DIR is set and exists on the server")
    image_search_top_k: int = Field(12, description="default top-k results for Image Search")
    image_search_error: str | None = Field(None, description="why Image Search is unavailable")


class TrackedObjectOut(BaseModel):
    id: int = Field(description="tracker ID, the same for one object across frames")
    box: BoxField
    score: float = Field(description="YOLO confidence 0..1 on this frame")
    label: str = Field(description="class name from the YOLO model")


class TrackAllMessage(BaseModel):
    """People & vehicles mode: one WebSocket message per processed frame (documentation of the stream format)."""

    frame_index: int
    objects: list[TrackedObjectOut]


# ---- multimodal image corpus search ------------------------------------------


class CorpusImageOut(BaseModel):
    image_id: str
    name: str
    rel_path: str
    source: str = Field(description="corpus source: 'folder', 'upload', or extra dataset label (e.g. 'coco')")
    width: int
    height: int
    size_kb: float
    url: str
    thumb_url: str
    video: str | None = Field(None, description="video this frame came from, read from the file name")
    frame: int | None = Field(None, description="frame number, read from the file name")


class FrameVideoOut(BaseModel):
    source: str
    name: str
    frame_count: int
    first_frame: int
    last_frame: int


class ImageSearchHitOut(BaseModel):
    image: CorpusImageOut
    score: float = Field(description="cosine similarity between query and image embedding (-1..1)")


class ImageCorpusStatusOut(BaseModel):
    available: bool
    model: str
    model_loaded: bool
    indexed_count: int
    pending_count: int | None = Field(description="files on disk not indexed yet; null when check_pending=false")
    embedding_dim: int
    image_dir_configured: bool
    error: str | None = None
    sources: dict[str, int] = Field(default_factory=dict, description="indexed image count per corpus source")
    has_more: bool = Field(False, description="true when more indexed images exist beyond this page")
    videos: list[FrameVideoOut] = Field(default_factory=list, description="videos the corpus frames came from")
    frame_fps: dict[str, float] = Field(
        default_factory=dict, description="frames per second of each source, to convert frame numbers to time"
    )
    images: list[CorpusImageOut]


class ImagePendingOut(BaseModel):
    pending_count: int


class ImagePageOut(BaseModel):
    total: int
    offset: int
    limit: int
    has_more: bool
    images: list[CorpusImageOut]


class ImageIndexIn(BaseModel):
    rebuild: bool = Field(False, description="if true, ignore cached embeddings and re-embed every image")


class ImageIndexOut(BaseModel):
    total_indexed: int
    newly_indexed: int
    reused: int
    removed: int
    failed: int
    elapsed_seconds: float
    embedding_dim: int


class ImageUploadOut(BaseModel):
    added: list[CorpusImageOut]
    skipped: list[str]
    total_indexed: int


class ImageDeleteOut(BaseModel):
    deleted: bool
    image_id: str
    total_indexed: int


class ImageIntervalIn(BaseModel):
    """Part of the corpus to search; every field is optional. A video, frame or time limit leaves out images
    that are not video frames."""

    source: str | None = Field(None, description="only search this collection, e.g. 'folder' or 'uav123'")
    video: str | None = Field(None, description="only search this video's frames (a name from `videos` in the status)")
    frame_from: int | None = Field(None, ge=0, description="first frame number to search (inclusive)")
    frame_to: int | None = Field(None, ge=0, description="last frame number to search (inclusive)")
    time_from: float | None = Field(None, ge=0, description="start time in seconds (inclusive)")
    time_to: float | None = Field(None, ge=0, description="end time in seconds (inclusive)")
    fps: dict[str, float] = Field(default_factory=dict, description="frame rates per source that replace the defaults")


class ImageTextSearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=500, description="text query to search the image corpus")
    top_k: int | None = Field(None, ge=1, le=200, description="maximum matches to return")
    min_score: float = Field(-1.0, ge=-1.0, le=1.0, description="minimum cosine similarity score")
    interval: ImageIntervalIn | None = None


class ImageSimilarSearchIn(BaseModel):
    top_k: int | None = Field(None, ge=1, le=200, description="maximum matches to return")
    min_score: float = Field(-1.0, ge=-1.0, le=1.0, description="minimum cosine similarity score")
    interval: ImageIntervalIn | None = None


class ImageSearchOut(BaseModel):
    mode: Literal["text", "image", "voice"]
    query: str | None = Field(None, description="text query or source image name")
    transcript: str | None = Field(None, description="voice mode: what Whisper heard")
    indexed_count: int
    searched_count: int = Field(description="images looked at: fewer than indexed_count when an interval is set")
    elapsed_seconds: float
    hits: list[ImageSearchHitOut]
