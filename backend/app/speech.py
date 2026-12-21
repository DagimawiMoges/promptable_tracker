"""Whisper wrapper and command-to-query parsing.

``to_queries`` is pure string processing (no model) and is shared by the typed-text mode.
Whisper only produces text; it never produces coordinates.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import threading

import numpy as np

SAMPLE_RATE = 16_000

# Longest phrases first so "show me" wins over "show".
LEADING_PHRASES = sorted(
    [
        "can you", "could you", "would you", "i want you to", "i want to", "i want", "i need",
        "please", "find me", "find", "show me", "show", "where is", "where are", "where's",
        "what is", "is there", "are there", "look for", "search for", "locate", "detect",
        "track", "follow", "select", "highlight", "point to", "point at", "give me", "get me",
        "let's", "now", "okay", "ok", "hey",
        "all of the", "all the", "all", "every", "each", "any", "some",
        "the", "a", "an", "this", "that", "these", "those", "my", "me", "to", "for", "there",
    ],
    key=len,
    reverse=True,
)
TRAILING_PHRASES = sorted(
    [
        "please", "for me", "now", "thanks", "thank you",
        "in the image", "in the picture", "in the photo", "in the video", "in the frame", "in the scene",
        "in this image", "in this picture", "in this photo", "in this video", "in this frame", "in this scene",
        "on the screen", "on screen", "here",
    ],
    key=len,
    reverse=True,
)
_SPLIT = re.compile(r"[,;&/\n]|\band\b|\bor\b")  # \b keeps "candle" and "orange" intact
_EDGE_PUNCT = " \t.,!?;:\"'()[]"


def _strip_phrases(text: str, phrases: list[str], leading: bool) -> str:
    changed = True
    while changed and text:
        changed = False
        for phrase in phrases:
            if text == phrase:
                return ""
            if leading and text.startswith(phrase + " "):
                text, changed = text[len(phrase):].strip(_EDGE_PUNCT), True
            elif not leading and text.endswith(" " + phrase):
                text, changed = text[: -len(phrase)].strip(_EDGE_PUNCT), True
    return text


def to_queries(text: str) -> list[str]:
    """Turn a typed or spoken command into object names.

    "Find the cat." -> ["cat"];  "Where is the red cup and the dog?" -> ["red cup", "dog"].
    """
    queries: list[str] = []
    for part in _SPLIT.split(text.lower()):
        part = re.sub(r"\s+", " ", part).strip(_EDGE_PUNCT)
        part = _strip_phrases(part, TRAILING_PHRASES, leading=False)
        part = _strip_phrases(part, LEADING_PHRASES, leading=True)
        if part and part not in queries:
            queries.append(part)
    return queries


class FfmpegMissingError(RuntimeError):
    """ffmpeg is not installed or not on PATH."""


class AudioDecodeError(ValueError):
    """The uploaded audio could not be decoded."""


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def decode_audio(audio_bytes: bytes, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any ffmpeg-readable audio (browser WebM/Opus, wav, mp3, ...) to mono float32."""
    if not ffmpeg_available():
        raise FfmpegMissingError(
            "ffmpeg was not found on PATH. It is required to decode browser audio (WebM/Opus). "
            "Install it (e.g. 'sudo apt install ffmpeg', 'brew install ffmpeg', 'winget install ffmpeg') "
            "and restart the server."
        )
    if not audio_bytes:
        raise AudioDecodeError("the audio upload is empty")
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", "pipe:0", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "pipe:1",
    ]
    proc = subprocess.run(command, input=audio_bytes, capture_output=True)
    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    if proc.returncode != 0 or audio.size == 0:
        detail = proc.stderr.decode(errors="replace").strip().splitlines()[-1:] or ["no audio stream"]
        raise AudioDecodeError(f"could not decode the audio: {detail[0]}")
    return audio


class Transcriber:
    """Whisper speech-to-text. The model is loaded lazily on the first call, then kept."""

    def __init__(self, model_id: str, device: str = "cpu", language: str | None = None) -> None:
        self.model_id = model_id
        self.device = device
        self.language = language
        self._pipeline = None
        self._lock = threading.Lock()  # guards loading and inference

    def _load(self):
        if self._pipeline is None:
            from transformers import pipeline

            # Local cache first (no network); download only when Whisper is not on disk yet.
            try:
                self._pipeline = pipeline(
                    "automatic-speech-recognition", model=self.model_id, device=self.device, local_files_only=True
                )
            except Exception:
                self._pipeline = pipeline("automatic-speech-recognition", model=self.model_id, device=self.device)
        return self._pipeline

    def transcribe(self, audio_bytes: bytes) -> str:
        audio = decode_audio(audio_bytes)
        generate_kwargs: dict[str, str] = {"task": "transcribe"}
        if self.language:
            generate_kwargs["language"] = self.language
        with self._lock:
            asr = self._load()
            result = asr({"raw": audio, "sampling_rate": SAMPLE_RATE}, generate_kwargs=generate_kwargs)
        return str(result["text"]).strip()
