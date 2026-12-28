"""All settings in one place. Every field can be overridden by an environment
variable with the ``TRACKER_`` prefix (e.g. ``TRACKER_TEXT_THRESHOLD=0.3``) or
in a ``.env`` file in the directory the server is started from.

The numeric defaults are starting points, not tuned values.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TRACKER_", env_file=".env", extra="ignore")

    # models
    detector_model: str = "google/owlv2-base-patch16-ensemble"
    whisper_model: str = "openai/whisper-small"
    device: str = Field("auto", description="'auto' (CUDA if available, else CPU), 'cuda', 'cuda:0', 'cpu'")
    whisper_language: str | None = Field(None, description="e.g. 'english'; None lets Whisper auto-detect")

    # detector
    text_threshold: float = Field(0.2, ge=0.0, le=1.0, description="min score for text detections")
    template_rel_threshold: float = Field(
        0.9, ge=0.0, le=1.0, description="template boxes must score >= this fraction of the frame's best score"
    )
    template_min_score: float = Field(
        0.0, ge=0.0, le=1.0, description="absolute min score for template boxes; 0 = always return the best match"
    )
    nms_iou: float = Field(0.3, ge=0.0, le=1.0)
    max_candidates: int = Field(20, ge=1, description="max candidate boxes returned by a target route")

    # tracking state machine
    redetect_enabled: bool = Field(
        False,
        description="False: OWLv2 runs only once to pick the target, then CSRT alone follows it. "
        "True: OWLv2 also runs periodically to correct drift and to re-find a lost target.",
    )
    redetect_interval: int = Field(15, ge=1, description="frames between detector checks while TRACKING")
    lost_redetect_interval: int = Field(5, ge=1, description="frames between detector checks while LOST")
    drift_iou: float = Field(0.5, ge=0.0, le=1.0, description="tracker/detector IoU below this counts as drift")
    drift_min_score: float = Field(
        0.3, ge=0.0, le=1.0, description="text mode: detection score needed to re-initialize a drifted tracker"
    )
    template_drift_min_score: float = Field(
        0.0, ge=0.0, le=1.0, description="template mode: detection score needed to re-initialize a drifted tracker"
    )
    max_misses: int = Field(3, ge=1, description="consecutive empty detector checks before going LOST")

    # YOLO multi-object tracking ("People & vehicles" mode). Optional: the rest of the app works
    # without it. The weights are an Ultralytics .pt file (e.g. a model you trained yourself).
    yolo_model: Path | None = Field(
        None,
        description="path to an Ultralytics YOLO .pt file; None = the first *.pt found in yolo_model_dir",
    )
    yolo_model_dir: Path = Field(Path("models"), description="folder searched for a .pt when yolo_model is not set")
    yolo_conf: float = Field(0.25, ge=0.0, le=1.0, description="default min confidence of a YOLO detection")
    yolo_iou: float = Field(0.5, ge=0.0, le=1.0, description="YOLO non-maximum-suppression IoU")
    yolo_imgsz: int = Field(640, ge=32, description="YOLO inference size (use the size the model was trained at)")
    yolo_tracker: str = Field(
        "bytetrack.yaml", description="Ultralytics tracker config: 'bytetrack.yaml', 'botsort.yaml' or a path to a .yaml"
    )
    yolo_classes: str | None = Field(
        None,
        description="comma-separated class names ticked by default in the UI; None = people and vehicle classes "
        "found in the model (all classes if none match)",
    )

    # terminal output
    log_interval: float = Field(
        5.0, ge=0.0, description="seconds between progress lines in the terminal while tracking; 0 = every frame"
    )

    # uploads / input validation
    upload_dir: Path = Path("uploads")
    video_dir: Path | None = Field(
        None,
        description="folder of videos the UI can open straight from the server, without uploading "
        "(e.g. a mounted Google Drive folder on Colab); None = off. Read in place unless video_cache_dir is set.",
    )
    video_cache_dir: Path | None = Field(
        None,
        description="if set, a video opened from video_dir is first copied here (e.g. /dev/shm = RAM) and played "
        "and tracked from the copy; useful when video_dir is slow (Google Drive). None = read in place.",
    )
    video_cache_max_gb: float = Field(
        4.0, gt=0, description="max total size of video_cache_dir; the least recently opened copies are removed first"
    )
    max_upload_mb: int = Field(2000, ge=1, description="largest accepted video upload, in MB")
    min_box_size: int = Field(8, ge=2, description="min width/height in pixels of a user-drawn box")

    # multimodal image corpus search (EmbeddingGemma 2 / Gemma 4 architecture). Optional: lazy-loaded on first use.
    embedding_model: str = Field(
        "google/embeddinggemma-2",
        description="multimodal embedding model checkpoint for Image Search",
    )
    embedding_batch_size: int = Field(16, ge=1, description="batch size when embedding corpus images")
    embedding_dim: int | None = Field(
        None,
        ge=64,
        le=768,
        description="optional Matryoshka truncation dimension (e.g. 512, 256, 128); None = full 768",
    )
    image_dir: Path | None = Field(
        None,
        description="folder of corpus images on the server (e.g. a Google Drive folder on Colab); None = uploads only",
    )
    image_dir_ignore_mtime: bool = Field(
        False,
        description="recognise already-indexed images in image_dir by name and size only, ignoring file dates; "
        "needed when image_dir is a copy (e.g. unpacked from a zip on Colab), because copying changes the dates",
    )
    extra_image_dirs: str | None = Field(
        None,
        description="optional comma-separated extra corpus folders (e.g. 'coco=/content/coco/val2017'); "
        "scanned recursively alongside image_dir as read-only datasets",
    )
    extra_index_dirs: str | None = Field(
        None,
        description="optional comma-separated 'label=folder' entries: extra datasets whose vectors live in their own "
        "index folder instead of image_index_dir (e.g. 'uav123=/content/drive/MyDrive/.../image_index_uav123')",
    )
    extra_image_fps: str | None = Field(
        None,
        description="optional comma-separated 'label=fps' entries: frame rates of extra datasets made of video "
        "frames (e.g. 'uav123=30'); others use image_frame_fps",
    )
    embedding_preload: bool | None = Field(
        None,
        description="load the embedding model in the background at startup so the first search does not wait for it; "
        "None = only when running on a GPU and the corpus is already indexed",
    )
    embedding_checkpoint_every: int = Field(
        256,
        ge=0,
        description="save cached embeddings to disk every N newly embedded images during sync (0 = only at end)",
    )
    image_upload_dir: Path = Field(
        Path("image_uploads"),
        description="where images uploaded via the Image Search UI are stored (relative to backend/)",
    )
    image_index_dir: Path = Field(
        Path("image_index"),
        description="where cached image embeddings (index_meta.json + index_vectors.npz) are stored",
    )
    image_frame_fps: float = Field(
        7.5,
        gt=0,
        description="frames per second of the videos the corpus frames came from; only used to show and enter "
        "intervals as time (file names carry frame numbers, not times). Can also be changed in the UI",
    )
    image_search_top_k: int = Field(12, ge=1, le=200, description="default number of top matches returned by Image Search")


@lru_cache
def get_settings() -> Settings:
    return Settings()
