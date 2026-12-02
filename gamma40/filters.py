"""Zero-phase Butterworth filtering and band splitting.

All filters run forwards and backwards (``scipy.signal.sosfiltfilt``) along axis 0, so they
add no phase shift and work on both ``(n,)`` and ``(n, channels)`` arrays. Because the filter
is applied twice, the magnitude response is the square of the designed Butterworth response
(-6 dB rather than -3 dB at the band edges, and twice the roll-off slope).
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def butter_bandpass_sos(low: float, high: float, sr: int, order: int = 4) -> np.ndarray:
    """Second-order-sections Butterworth band-pass between ``low`` and ``high`` Hz."""
    _check_order(order)
    nyquist = sr / 2.0
    if not 0 < low < high < nyquist:
        raise ValueError(
            f"band edges must satisfy 0 < low < high < sr/2 ({nyquist:g} Hz); "
            f"got low={low!r}, high={high!r}"
        )
    return signal.butter(order, [low, high], btype="bandpass", fs=sr, output="sos")


def bandpass(x: np.ndarray, sr: int, low: float, high: float, order: int = 4) -> np.ndarray:
    """Zero-phase band-pass of ``x`` along axis 0; returns the same shape as ``x``."""
    sos = butter_bandpass_sos(low, high, sr, order)
    return signal.sosfiltfilt(sos, _as_float(x), axis=0)


def lowpass(x: np.ndarray, sr: int, cutoff: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth low-pass of ``x`` along axis 0; returns the same shape."""
    _check_order(order)
    nyquist = sr / 2.0
    if not 0 < cutoff < nyquist:
        raise ValueError(f"cutoff must satisfy 0 < cutoff < sr/2 ({nyquist:g} Hz); got {cutoff!r}")
    sos = signal.butter(order, cutoff, btype="lowpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, _as_float(x), axis=0)


def split_band(
    x: np.ndarray, sr: int, low: float, high: float, order: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Split ``x`` into ``(band, rest)`` with ``rest = x - band``.

    ``band + rest`` reproduces ``x`` up to floating-point rounding (one ulp per sample).
    """
    xf = _as_float(x)
    band = bandpass(xf, sr, low, high, order)
    return band, xf - band


def _as_float(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (1, 2):
        raise ValueError(f"audio must have shape (n,) or (n, channels); got {x.shape}")
    return x


def _check_order(order: int) -> None:
    if order < 1:
        raise ValueError(f"filter order must be >= 1, got {order}")
