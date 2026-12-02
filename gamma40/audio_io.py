"""Reading and writing audio files.

``read_audio`` tries soundfile (libsndfile) first and falls back to decoding through the
``ffmpeg`` executable for formats libsndfile cannot read (e.g. AAC/M4A).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf


class AudioDecodeError(RuntimeError):
    """Raised when an audio file cannot be decoded (unsupported format, missing ffmpeg)."""


def read_audio(path: str | os.PathLike) -> tuple[np.ndarray, int]:
    """Read an audio file as float64 ``(n,)`` (mono) or ``(n, channels)`` plus its sample rate.

    Raises ``FileNotFoundError`` if ``path`` is not an existing file, and ``AudioDecodeError``
    if neither soundfile nor ffmpeg can decode it (including when ffmpeg is not installed).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"audio file not found: {path}")

    try:
        data, sr = sf.read(path, dtype="float64", always_2d=False)
        return data, int(sr)
    except (sf.SoundFileError, RuntimeError) as exc:
        soundfile_error = exc

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioDecodeError(
            f"cannot read {path}: this format is not supported by libsndfile "
            f"({soundfile_error}), and ffmpeg, which is required to decode it, was not found "
            "on PATH. Install ffmpeg or convert the file to WAV/FLAC."
        )
    return _read_via_ffmpeg(ffmpeg, path)


def _read_via_ffmpeg(ffmpeg: str, path: Path) -> tuple[np.ndarray, int]:
    with tempfile.TemporaryDirectory(prefix="gamma40-") as tmp:
        wav = Path(tmp) / "decoded.wav"
        cmd = [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(path), "-map", "0:a:0", "-vn", "-c:a", "pcm_f32le", "-f", "wav", str(wav),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True)
        except OSError as exc:
            raise AudioDecodeError(f"cannot read {path}: failed to run ffmpeg ({exc})") from exc
        if proc.returncode != 0 or not wav.is_file():
            detail = proc.stderr.strip().splitlines()[-1:] or ["no error output"]
            raise AudioDecodeError(f"cannot read {path}: ffmpeg could not decode it ({detail[0]})")
        try:
            data, sr = sf.read(wav, dtype="float64", always_2d=False)
        except (sf.SoundFileError, RuntimeError) as exc:
            raise AudioDecodeError(f"cannot read {path}: ffmpeg output unreadable ({exc})") from exc
    return data, int(sr)


def write_audio(path: str | os.PathLike, x: np.ndarray, sr: int, subtype: str = "PCM_24") -> None:
    """Write ``x`` (``(n,)`` or ``(n, channels)``) to ``path``, creating parent directories.

    The container format follows the file extension; sample rate and channel count are kept.
    For integer PCM subtypes, samples outside [-1, 1] raise ``ValueError`` rather than being
    silently hard-clipped by libsndfile.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (1, 2):
        raise ValueError(f"audio must have shape (n,) or (n, channels); got {x.shape}")
    if int(sr) != sr or sr <= 0:
        raise ValueError(f"sr must be a positive integer, got {sr!r}")
    if not np.all(np.isfinite(x)):
        raise ValueError("audio contains NaN or infinite samples")
    if subtype.upper() not in ("FLOAT", "DOUBLE") and x.size and np.max(np.abs(x)) > 1.0:
        raise ValueError(
            f"peak {np.max(np.abs(x)):.4f} exceeds full scale; writing it as {subtype} would "
            "hard-clip. Reduce the level first (e.g. loudness.protect_peak) or use subtype='FLOAT'."
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, x, int(sr), subtype=subtype)
