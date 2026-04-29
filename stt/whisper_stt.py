"""Whisper speech-to-text wrapper optimized for CPU usage."""

from __future__ import annotations

import os
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

import whisper

from config import WHISPER_MODEL_SIZE


def _ensure_ffmpeg_available() -> str:
    """
    Resolve ffmpeg on Windows and ensure its directory is visible to subprocesses.
    """
    candidates: list[str] = []

    env_ffmpeg = os.getenv("FFMPEG_EXE", "").strip()
    if env_ffmpeg:
        candidates.append(env_ffmpeg)

    for name in ("ffmpeg", "ffmpeg.exe"):
        resolved = shutil.which(name)
        if resolved:
            candidates.append(resolved)

    user_profile = Path(os.getenv("USERPROFILE", ""))
    local_app_data = Path(os.getenv("LOCALAPPDATA", ""))
    candidates.extend(
        [
            str(Path(r"C:\Program Files\FFmpeg\bin\ffmpeg.exe")),
            str(Path(r"C:\ffmpeg\bin\ffmpeg.exe")),
            str(local_app_data / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"),
            str(user_profile / "scoop" / "apps" / "ffmpeg" / "current" / "bin" / "ffmpeg.exe"),
        ]
    )

    for candidate in candidates:
        if not candidate:
            continue
        path_obj = Path(candidate)
        if path_obj.exists():
            ffmpeg_dir = str(path_obj.parent)
            current_path = os.environ.get("PATH", "")
            if ffmpeg_dir.lower() not in current_path.lower():
                os.environ["PATH"] = f"{ffmpeg_dir};{current_path}"
            return str(path_obj)

    raise RuntimeError(
        "FFmpeg is not installed or not on PATH. Set FFMPEG_EXE to full ffmpeg.exe path "
        "or add FFmpeg/bin to PATH, then restart Streamlit."
    )


@lru_cache(maxsize=1)
def get_whisper_model() -> whisper.Whisper:
    """Load Whisper model once and reuse it."""
    return whisper.load_model(WHISPER_MODEL_SIZE, device="cpu")


def transcribe_audio(audio_bytes: bytes, suffix: str = ".wav", language: str = "ar") -> dict:
    """Transcribe raw audio bytes and return text + confidence hints."""
    _ensure_ffmpeg_available()

    model = get_whisper_model()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(audio_bytes)
        temp_path = Path(temp_file.name)

    try:
        result = model.transcribe(
            str(temp_path),
            language=language,
            task="transcribe",
            fp16=False,
            verbose=False,
        )
    finally:
        temp_path.unlink(missing_ok=True)

    segments = result.get("segments") or []
    if not segments:
        avg_logprob = -2.0
    else:
        avg_logprob = sum(seg.get("avg_logprob", -2.0) for seg in segments) / len(segments)

    # Map Whisper avg_logprob to a simple 0-1 confidence indicator.
    confidence = max(0.0, min(1.0, (avg_logprob + 2.0) / 2.0))

    return {
        "text": result.get("text", "").strip(),
        "language": result.get("language", language),
        "confidence": round(confidence, 3),
    }
