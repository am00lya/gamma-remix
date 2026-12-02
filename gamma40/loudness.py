"""Loudness (ITU-R BS.1770 / LUFS), true peak, loudness matching and peak protection.

Every gain applied here is a single scalar for the whole array, so the waveform shape is
never altered: nothing is limited, compressed or clipped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyloudnorm
from scipy import fft

#: pyloudnorm's gating block length in seconds; shorter input cannot be measured.
BLOCK_S = 0.4

#: Most channels pyloudnorm's BS.1770 channel weighting supports.
MAX_LOUDNESS_CHANNELS = 5

# True peak: each chunk of _TP_CHUNK samples is band-limited-interpolated together with
# _TP_CONTEXT samples of real signal on each side (and at least that many zeros of FFT
# padding, so the circular wrap brings in only silence). This is ideal sinc interpolation
# truncated at +-_TP_CONTEXT input samples; the neglected tails change the result by
# about 0.01 dB even on pathological, heavily clipped broadband noise.
_TP_CHUNK = 1 << 16
_TP_CONTEXT = 4096

# protect_peak lands a hair under the ceiling so floating-point rounding can never leave the
# result a few ulps above it (8.7e-9 dB, far below anything measurable).
_CEILING_MARGIN = 1.0 - 1e-9


def integrated_lufs(x: np.ndarray, sr: int) -> float:
    """ITU-R BS.1770 integrated loudness of ``x`` in LUFS (``-inf`` for silence).

    Raises ``ValueError`` if ``x`` is shorter than one 0.4 s gating block.
    """
    x = _as_audio(x)
    channels = 1 if x.ndim == 1 else x.shape[1]
    if channels > MAX_LOUDNESS_CHANNELS:
        raise ValueError(
            f"loudness measurement (ITU-R BS.1770 via pyloudnorm) supports at most "
            f"{MAX_LOUDNESS_CHANNELS} channels; got {channels}"
        )
    if x.shape[0] < BLOCK_S * sr:
        raise ValueError(
            f"signal too short for a loudness measurement: {x.shape[0]} samples "
            f"({x.shape[0] / sr:.3f} s) at {sr} Hz; need at least {BLOCK_S} s"
        )
    return float(pyloudnorm.Meter(sr, block_size=BLOCK_S).integrated_loudness(x))


def true_peak_dbfs(x: np.ndarray, sr: int, oversample: int = 4) -> float:
    """True peak of ``x`` across all channels, in dBFS.

    Estimates the peak of the band-limited (ideal sinc) reconstruction of ``x``, so it
    catches inter-sample peaks above the largest sample value. The signal is interpolated
    ``oversample`` times by FFT zero-padding in overlapping chunks (band edge exactly at the
    original Nyquist frequency, i.e. an interpolating sinc kernel), and each local maximum
    on that grid is refined with a three-point sinusoidal fit, which is exact for a pure
    tone at any frequency. Never reports less than the sample peak. Returns ``-inf`` for
    silent or empty input; ``oversample=1`` returns the sample peak. ``sr`` is accepted for
    API consistency; the measurement does not depend on it.
    """
    if oversample < 1:
        raise ValueError(f"oversample must be >= 1, got {oversample}")
    x = _as_audio(x)
    if x.size == 0:
        return float("-inf")
    x2 = x[:, None] if x.ndim == 1 else x
    n = x2.shape[0]
    peak = float(np.max(np.abs(x2)))
    if oversample > 1 and peak > 0:
        for start in range(0, n, _TP_CHUNK):
            stop = min(n, start + _TP_CHUNK)
            peak = max(peak, _chunk_true_peak(x2, start, stop, oversample))
    return _to_db(peak)


def _chunk_true_peak(x: np.ndarray, start: int, stop: int, os: int) -> float:
    """Peak of the band-limited interpolation of ``x[start:stop]`` (``x`` is 2-D)."""
    n = x.shape[0]
    lo, hi = max(0, start - _TP_CONTEXT), min(n, stop + _TP_CONTEXT)
    # Room for the real context plus >= _TP_CONTEXT zeros on each side of the chunk.
    nfft = fft.next_fast_len((stop - start) + 4 * _TP_CONTEXT, real=True)
    nfft += nfft % 2
    offset = 2 * _TP_CONTEXT  # where x[start] lands in the FFT buffer
    buf = np.zeros((nfft, x.shape[1]))
    buf[offset - (start - lo) : offset + (hi - start)] = x[lo:hi]

    spec = fft.rfft(buf, axis=0)
    spec[-1] *= 0.5  # split the Nyquist bin between +fs/2 and -fs/2
    padded = np.zeros((nfft * os // 2 + 1, x.shape[1]), dtype=complex)
    padded[: spec.shape[0]] = spec
    up = fft.irfft(padded, nfft * os, axis=0) * os
    # One extra grid point each side, so a peak straddling a chunk boundary is still refined.
    u = np.abs(up[offset * os - 1 : (offset + stop - start) * os + 1])
    return max(float(u.max()), _refine_peaks(u, os))


def _refine_peaks(u: np.ndarray, os: int) -> float:
    """Largest sinusoid-fitted peak over the local maxima of ``u`` (grid values, axis 0).

    Three equally spaced samples a, b, c of A*cos(w*t + phi) satisfy cos(w) = (a + c) / (2b)
    and A^2 = b^2 + (c - a)^2 / (4 sin^2 w). Only maxima that could hide a higher true peak
    are refined: a grid of ``os`` points per sample misses a peak by at most cos(pi / (2 os)).
    """
    a, b, c = u[:-2], u[1:-1], u[2:]
    floor = u.max() * np.cos(np.pi / (2 * os)) * 0.95
    mask = (b > a) & (b >= c) & (b >= floor)
    a, b, c = a[mask], b[mask], c[mask]
    if b.size == 0:
        return 0.0
    cos_w = np.minimum((a + c) / (2 * b), 1.0)
    sin2 = 1.0 - cos_w**2
    extra = np.divide((c - a) ** 2, 4 * sin2, out=np.zeros_like(b), where=sin2 > 0)
    return float(np.sqrt(b**2 + extra).max())


def protect_peak(y: np.ndarray, sr: int, ceiling_dbtp: float = -1.0) -> tuple[np.ndarray, float]:
    """Scale ``y`` down by one scalar so its true peak is at most ``ceiling_dbtp``.

    Returns ``(y_out, gain_db)`` with ``gain_db <= 0``. If the true peak is already at or below
    the ceiling, ``y_out`` is an unchanged copy and ``gain_db == 0``. Never clips and never
    raises the level.
    """
    y = _as_audio(y)
    tp = true_peak_dbfs(y, sr)
    if not tp > ceiling_dbtp:
        return y.copy(), 0.0
    gain = 10.0 ** ((ceiling_dbtp - tp) / 20.0) * _CEILING_MARGIN
    return y * gain, _to_db(gain)


@dataclass(frozen=True)
class LoudnessInfo:
    """What ``match_loudness`` did. If ``peak_gain_db < 0`` the target was not reached and
    ``output_lufs`` (measured) shows by how much."""

    input_lufs: float
    target_lufs: float
    makeup_gain_db: float
    peak_gain_db: float
    total_gain_db: float
    output_lufs: float
    output_true_peak_dbfs: float


def match_loudness(
    y: np.ndarray, sr: int, target_lufs: float, ceiling_dbtp: float = -1.0
) -> tuple[np.ndarray, LoudnessInfo]:
    """Scale ``y`` by one scalar to reach ``target_lufs``, then apply ``protect_peak``.

    Silent input (``-inf`` LUFS) gets 0 dB makeup. When the makeup gain would push the true
    peak over ``ceiling_dbtp``, the peak protection wins: the output stays an exact scalar
    multiple of ``y`` and ends up quieter than the target, as reported in the returned
    ``LoudnessInfo``.
    """
    y = _as_audio(y)
    input_lufs = integrated_lufs(y, sr)
    makeup_db = float(target_lufs - input_lufs) if np.isfinite(input_lufs) else 0.0
    out, peak_db = protect_peak(y * 10.0 ** (makeup_db / 20.0), sr, ceiling_dbtp)
    info = LoudnessInfo(
        input_lufs=input_lufs,
        target_lufs=float(target_lufs),
        makeup_gain_db=makeup_db,
        peak_gain_db=peak_db,
        total_gain_db=makeup_db + peak_db,
        output_lufs=integrated_lufs(out, sr),
        output_true_peak_dbfs=true_peak_dbfs(out, sr),
    )
    return out, info


def _as_audio(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (1, 2):
        raise ValueError(f"audio must have shape (n,) or (n, channels); got {x.shape}")
    return x


def _to_db(linear: float) -> float:
    with np.errstate(divide="ignore"):
        return float(20.0 * np.log10(linear))
