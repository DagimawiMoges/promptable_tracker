import shutil
import subprocess

import pytest

from app.speech import AudioDecodeError, decode_audio, to_queries


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Find the cat.", ["cat"]),
        ("Where is the red cup and the dog?", ["red cup", "dog"]),
        ("red car", ["red car"]),
        ("candle and orange", ["candle", "orange"]),  # words containing and/or stay whole
        ("oranges or candles", ["oranges", "candles"]),
        ("sand", ["sand"]),
        ("", []),
        ("   ", []),
        ("find the", []),  # only command words
        ("Show me all the", []),
        ("please", []),
        ("?!.", []),
        ("show me all the people, please", ["people"]),
        ("Track the person in the image", ["person"]),
        ("Can you find me a dog or a cat please?", ["dog", "cat"]),
        ("Find  the   RED car!!", ["red car"]),
        ("cat, cat and the cat", ["cat"]),  # duplicates removed
        ("the theatre", ["theatre"]),  # prefix of a word is not a command word
        ("find the remote control, the cup and a book", ["remote control", "cup", "book"]),
    ],
)
def test_to_queries(text: str, expected: list[str]) -> None:
    assert to_queries(text) == expected


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@needs_ffmpeg
def test_decode_webm_opus_to_16k_mono() -> None:
    """Browser recordings are WebM/Opus: make one with ffmpeg and decode it back."""
    webm = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
         "-c:a", "libopus", "-f", "webm", "pipe:1"],
        capture_output=True, check=True,
    ).stdout
    audio = decode_audio(webm)
    assert audio.dtype.name == "float32"
    assert abs(audio.size - 16_000) < 1_600  # ~1 s at 16 kHz
    assert float(abs(audio).max()) > 0.01


@needs_ffmpeg
def test_decode_garbage_raises_clear_error() -> None:
    with pytest.raises(AudioDecodeError):
        decode_audio(b"this is not audio")
    with pytest.raises(AudioDecodeError):
        decode_audio(b"")
