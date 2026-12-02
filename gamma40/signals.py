"""Synthetic test signals: pink noise, pure tones and chords.

All functions return float64 arrays following the package convention: shape ``(n,)`` for
mono and ``(n, channels)`` for multichannel.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

#: Below this frequency the pink-noise spectrum is held flat instead of continuing to rise
#: as 1/f. Without it most of the noise power for long signals would sit in inaudible
#: sub-20 Hz drift, which distorts RMS and loudness-based tests.
PINK_FLOOR_HZ = 20.0


def pink_noise(
    n: int, sr: int = 44100, *, seed: int = 0, channels: int = 1, rms: float = 0.1
) -> np.ndarray:
    """Pink (1/f power) noise made by FFT-shaping white Gaussian noise.

    The power spectrum falls at about -3 dB/octave from ``PINK_FLOOR_HZ`` up to Nyquist and
    is flat below it. Each channel is independent, exactly zero-mean (DC bin removed and the
    mean subtracted) and scaled to the requested RMS.

    Returns shape ``(n,)`` for ``channels == 1`` and ``(n, channels)`` otherwise.
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if channels < 1:
        raise ValueError(f"channels must be >= 1, got {channels}")
    if sr <= 0:
        raise ValueError(f"sr must be > 0, got {sr}")
    if rms < 0:
        raise ValueError(f"rms must be >= 0, got {rms}")

    if n == 0:
        return np.zeros(0) if channels == 1 else np.zeros((0, channels))

    rng = np.random.default_rng(seed)
    white = rng.standard_normal((n, channels))

    spectrum = np.fft.rfft(white, axis=0)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    shaping = np.zeros_like(freqs)  # DC bin stays 0
    positive = freqs > 0
    shaping[positive] = 1.0 / np.sqrt(np.maximum(freqs[positive], PINK_FLOOR_HZ))
    noise = np.fft.irfft(spectrum * shaping[:, None], n=n, axis=0)

    noise -= noise.mean(axis=0, keepdims=True)
    current = np.sqrt(np.mean(noise**2, axis=0))
    scale = np.divide(rms, current, out=np.zeros_like(current), where=current > 0)
    noise *= scale

    return noise[:, 0] if channels == 1 else noise


def tone(freq: float, duration: float, sr: int = 44100, *, amp: float = 0.5) -> np.ndarray:
    """Mono sine ``amp * sin(2*pi*freq*t)`` lasting ``round(duration * sr)`` samples."""
    n = _n_samples(duration, sr)
    t = np.arange(n) / sr
    return amp * np.sin(2.0 * np.pi * freq * t)


def chord(freqs: Sequence[float], duration: float, sr: int = 44100, *, amp: float = 0.5) -> np.ndarray:
    """Mono sum of equal-amplitude sines at ``freqs``, peak-normalised to ``amp``."""
    freqs = list(freqs)
    if not freqs:
        raise ValueError("chord needs at least one frequency")
    n = _n_samples(duration, sr)
    t = np.arange(n) / sr
    y = np.zeros(n)
    for f in freqs:
        y += np.sin(2.0 * np.pi * f * t)
    peak = np.max(np.abs(y)) if n else 0.0
    return y * (amp / peak) if peak > 0 else y


def _n_samples(duration: float, sr: int) -> int:
    if duration < 0:
        raise ValueError(f"duration must be >= 0, got {duration}")
    if sr <= 0:
        raise ValueError(f"sr must be > 0, got {sr}")
    return int(round(duration * sr))
