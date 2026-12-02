"""Gain envelopes and the ways of applying them to audio.

Every mode builds one 1-D gain vector ``g`` from the sample index (so the modulation phase is
continuous across the file) and multiplies it into the audio, identically on every channel.
The gain never exceeds 1, so modulation alone never makes a signal louder.

Modes:

- ``modulate_full``: the whole signal is multiplied by ``g``.
- ``modulate_band``: only a band-passed part of the signal is multiplied by ``g``; the rest is
  added back unchanged.
- ``modulate_stems``: selected, already-separated stems are multiplied by ``g`` before mixing.
- ``layer_noise``: the music is left alone and a fully modulated, band-limited pink-noise bed
  is mixed in at a level relative to the music.

Audio follows the package convention: float64, shape ``(n,)`` or ``(n, channels)``. Other
dtypes (including integers) are converted to float64 values unchanged (no rescaling). Inputs
are never mutated; every function returns a new array with the input's shape.
"""

from __future__ import annotations

import operator
from collections.abc import Iterable, Mapping
from typing import NamedTuple

import numpy as np
from scipy import ndimage

from gamma40 import filters, loudness, signals

WAVEFORMS = ("sine", "square")

#: dynamic_depth: level floor in dB (power floor 1e-12), so digital silence stays finite.
_LEVEL_FLOOR_DB = -120.0
#: dynamic_depth: percentiles of the track's own level that anchor the depth mapping.
_LEVEL_PERCENTILES = (10.0, 90.0)
#: dynamic_depth: minimum dB span of the mapping, so small level wobbles in a steady track
#: do not get stretched into full depth swings.
_MIN_SPAN_DB = 6.0


# --------------------------------------------------------------------------- gain envelope


def gain_envelope(
    n_samples: int,
    sr: int,
    depth: float | np.ndarray,
    freq: float = 40.0,
    waveform: str = "sine",
    *,
    duty: float = 0.5,
    ramp_ms: float = 1.0,
    start_sample: int = 0,
) -> np.ndarray:
    """Gain vector of shape ``(n_samples,)`` with values in ``[1 - depth, 1]``.

    Sample ``i`` sits at ``t = (start_sample + i) / sr``, so envelopes computed chunk by chunk
    with matching ``start_sample`` are identical to one computed in one go.

    - ``"sine"``: ``g = 1 - d * (1 - cos(2*pi*freq*t)) / 2``; swings between ``1 - d`` and 1,
      with ``g(0) = 1``.
    - ``"square"``: ``g = 1 - d * s(t)`` with ``s`` in ``[0, 1]``. Each period starts with the
      full-level part (nominal length ``duty`` of the period), followed by the dipped part
      (``s = 1``). Both edges are raised-cosine ramps of ``ramp_ms`` centred on the nominal
      edge, so the time spent above the half-way level is still ``duty`` of the period and
      the mean gain is exactly ``1 - d * (1 - duty)``. Because the ramp is centred,
      ``g(0) = 1 - d/2`` when ``ramp_ms > 0``. The ramp is shortened if needed so both ramps
      fit: ramp <= ``min(duty, 1 - duty)`` of a period. ``ramp_ms = 0`` gives a hard square.

    ``depth`` is a scalar in ``[0, 1]`` or a 1-D array of ``n_samples`` such values
    (per-sample depth). ``depth == 0`` gives exactly 1.0 everywhere.
    """
    n = _check_index("n_samples", n_samples)
    if n < 0:
        raise ValueError(f"n_samples must be >= 0, got {n}")
    start = _check_index("start_sample", start_sample)
    params = _check_params(sr, freq, waveform, duty, ramp_ms)
    d = _check_depth(depth, n)

    # Phase in [0, 1) of t = idx / sr, as (idx * freq mod sr) / sr: for integer freq this is
    # exact, so every period gets bit-identical samples (no edge jitter in a hard square).
    idx = np.arange(start, start + n, dtype=np.float64)
    phase = np.mod(idx * params.freq, float(sr)) / sr
    if params.waveform == "sine":
        s = 0.5 * (1.0 - np.cos(2.0 * np.pi * phase))
    else:
        s = _square_shape(phase, params.duty, params.ramp_ms * 1e-3 * params.freq)
    return 1.0 - d * s


def _square_shape(phase: np.ndarray, duty: float, ramp: float) -> np.ndarray:
    """Square dip shape ``s`` in [0, 1] (0 = full level) with raised-cosine edges.

    ``ramp`` is the ramp length as a fraction of the period. Work in a phase ``w`` shifted by
    half a ramp so the rising-gain ramp occupies ``w in [0, r)``, the full-level plateau
    ``[r, duty)``, the falling-gain ramp ``[duty, duty + r)`` and the dipped plateau
    ``[duty + r, 1)``. With ``r = 0`` this is exactly: full level for phase in ``[0, duty)``.
    """
    r = min(ramp, duty, 1.0 - duty)
    w = np.mod(phase + 0.5 * r, 1.0)
    s = (w >= duty + r).astype(np.float64)
    if r > 0:
        rise = w < r
        s[rise] = 0.5 * (1.0 + np.cos(np.pi * w[rise] / r))
        fall = (w >= duty) & (w < duty + r)
        s[fall] = 0.5 * (1.0 - np.cos(np.pi * (w[fall] - duty) / r))
    return s


# ------------------------------------------------------------------------------ modes


def modulate_full(
    x: np.ndarray,
    sr: int,
    depth: float | np.ndarray,
    freq: float = 40.0,
    waveform: str = "sine",
    *,
    duty: float = 0.5,
    ramp_ms: float = 1.0,
) -> np.ndarray:
    """Multiply the whole signal by the gain envelope: ``y = x * g`` (same ``g`` per channel)."""
    xf = _as_audio(x)
    g = gain_envelope(xf.shape[0], sr, depth, freq, waveform, duty=duty, ramp_ms=ramp_ms)
    return _apply(xf, g)


def modulate_band(
    x: np.ndarray,
    sr: int,
    depth: float | np.ndarray,
    band: tuple[float, float] = (300.0, 2000.0),
    freq: float = 40.0,
    waveform: str = "sine",
    *,
    duty: float = 0.5,
    ramp_ms: float = 1.0,
    order: int = 4,
) -> np.ndarray:
    """Modulate only the band-passed part of ``x``: ``y = (x - b) + b * g``.

    ``b`` is the zero-phase Butterworth band-pass of ``x`` (``filters.split_band``), so content
    outside ``band`` passes through essentially untouched. At depth 0, ``y`` equals ``x`` up to
    floating-point rounding.
    """
    xf = _as_audio(x)
    low, high = band
    g = gain_envelope(xf.shape[0], sr, depth, freq, waveform, duty=duty, ramp_ms=ramp_ms)
    b, rest = filters.split_band(xf, sr, low, high, order)
    return rest + _apply(b, g)


def modulate_stems(
    stems: Mapping[str, np.ndarray],
    sr: int,
    depth: float | np.ndarray,
    targets: Iterable[str] | str = ("other",),
    freq: float = 40.0,
    waveform: str = "sine",
    *,
    duty: float = 0.5,
    ramp_ms: float = 1.0,
) -> np.ndarray:
    """Full-modulate the stems named in ``targets``, leave the others, and sum all of them.

    All stems must share one shape. Stems are summed in mapping order; untargeted stems enter
    the sum unchanged, and at depth 0 the result is exactly the plain stem sum. A single
    string is accepted as one target name. Unknown targets raise ``ValueError`` listing the
    available stem names.
    """
    if not stems:
        raise ValueError("stems is empty; need at least one stem")
    names = list(stems)
    target_set = {targets} if isinstance(targets, str) else set(targets)
    unknown = sorted(target_set.difference(names))
    if unknown:
        raise ValueError(f"unknown stem target(s) {unknown}; available stems: {names}")

    arrays = {name: _as_audio(stems[name]) for name in names}
    shape = arrays[names[0]].shape
    mismatched = {name: a.shape for name, a in arrays.items() if a.shape != shape}
    if mismatched:
        raise ValueError(f"all stems must have the same shape {shape}; got {mismatched}")

    g = gain_envelope(shape[0], sr, depth, freq, waveform, duty=duty, ramp_ms=ramp_ms)
    out = np.zeros(shape)
    for name in names:
        out += _apply(arrays[name], g) if name in target_set else arrays[name]
    return out


def layer_noise(
    x: np.ndarray,
    sr: int,
    layer_db: float = -20.0,
    band: tuple[float, float] = (300.0, 2000.0),
    freq: float = 40.0,
    waveform: str = "sine",
    *,
    duty: float = 0.5,
    ramp_ms: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Mix a modulated noise bed under the music: ``y = x + bed``; ``x`` itself is unchanged.

    The bed is pink noise (``signals.pink_noise`` with ``seed``), zero-phase band-passed to
    ``band``, then multiplied by the gain envelope at depth 1.0 (always fully modulated,
    whatever the other settings). One mono bed is added identically to every channel.

    Level: the bed is scaled so its integrated loudness, measured in the same channel layout
    as ``x`` (i.e. the array ``y - x``), equals ``integrated_lufs(x) + layer_db``.

    Raises ``ValueError`` if ``x`` is too short for a loudness measurement (< 0.4 s) or has
    no measurable loudness (silent, or entirely below the BS.1770 -70 LUFS gate), because
    the bed level is defined relative to it.
    """
    xf = _as_audio(x)
    if not np.isfinite(layer_db):
        raise ValueError(f"layer_db must be finite, got {layer_db!r}")
    low, high = band
    n = xf.shape[0]
    g = gain_envelope(n, sr, 1.0, freq, waveform, duty=duty, ramp_ms=ramp_ms)

    music_lufs = loudness.integrated_lufs(xf, sr)
    if not np.isfinite(music_lufs):
        raise ValueError(
            "x has no measurable loudness (silent or below the -70 LUFS gate); "
            "layer_noise sets the bed level relative to the music, so it needs audible input"
        )

    bed = filters.bandpass(signals.pink_noise(n, sr, seed=seed), sr, low, high) * g
    if xf.ndim == 2:
        bed = np.repeat(bed[:, None], xf.shape[1], axis=1)
    bed_lufs = loudness.integrated_lufs(bed, sr)
    bed *= 10.0 ** ((music_lufs + layer_db - bed_lufs) / 20.0)
    return xf + bed


def dynamic_depth(
    x: np.ndarray,
    sr: int,
    depth_min: float,
    depth_max: float,
    *,
    window_s: float = 0.4,
    smooth_s: float = 1.0,
) -> np.ndarray:
    """Per-sample depth, shape ``(n,)``, following the short-term level of ``x``.

    Steps:

    1. Power ``p`` = mean of ``x**2`` across channels.
    2. Short-term level ``L = 10*log10(max(movmean(p, window_s), 1e-12))`` dB, where
       ``movmean`` is a centred moving average (the signal is mirrored at the edges).
    3. ``L`` is smoothed with a centred moving average of ``smooth_s`` (0 disables).
    4. With ``hi`` and ``lo`` the 90th and 10th percentiles of ``L`` over the whole track and
       ``span = max(hi - lo, 6 dB)``:
       ``depth = depth_min + clip(1 - (hi - L) / span, 0, 1) * (depth_max - depth_min)``.

    So passages at or above the track's 90th-percentile level get ``depth_max``, those at or
    below ``hi - span`` get ``depth_min``, and levels in between are interpolated linearly in
    dB. A track with no level variation (including silence) gets ``depth_max`` everywhere.
    The result always lies in ``[depth_min, depth_max]`` and can be passed as ``depth`` to
    any ``modulate_*`` function.
    """
    xf = _as_audio(x)
    for name, value in (("depth_min", depth_min), ("depth_max", depth_max)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    if depth_min > depth_max:
        raise ValueError(f"depth_min ({depth_min}) must be <= depth_max ({depth_max})")
    if not window_s > 0:
        raise ValueError(f"window_s must be > 0, got {window_s!r}")
    if not smooth_s >= 0:
        raise ValueError(f"smooth_s must be >= 0, got {smooth_s!r}")
    if sr <= 0:
        raise ValueError(f"sr must be > 0, got {sr!r}")

    n = xf.shape[0]
    if n == 0:
        return np.zeros(0)
    power = xf**2 if xf.ndim == 1 else np.mean(xf**2, axis=1)
    power = ndimage.uniform_filter1d(power, size=max(1, round(window_s * sr)), mode="reflect")
    level = 10.0 * np.log10(np.maximum(power, 10.0 ** (_LEVEL_FLOOR_DB / 10.0)))
    if smooth_s > 0:
        level = ndimage.uniform_filter1d(level, size=max(1, round(smooth_s * sr)), mode="reflect")

    lo, hi = np.percentile(level, _LEVEL_PERCENTILES)
    span = max(hi - lo, _MIN_SPAN_DB)
    frac = np.clip(1.0 - (hi - level) / span, 0.0, 1.0)
    return np.clip(depth_min + frac * (depth_max - depth_min), depth_min, depth_max)


# ---------------------------------------------------------------------------- helpers


class _Params(NamedTuple):
    freq: float
    waveform: str
    duty: float
    ramp_ms: float


def _check_params(sr: int, freq: float, waveform: str, duty: float, ramp_ms: float) -> _Params:
    if not sr > 0:
        raise ValueError(f"sr must be > 0, got {sr!r}")
    if not (np.isfinite(freq) and 0 < freq < sr / 2):
        raise ValueError(f"freq must satisfy 0 < freq < sr/2 ({sr / 2:g} Hz), got {freq!r}")
    if waveform not in WAVEFORMS:
        raise ValueError(f"waveform must be one of {WAVEFORMS}, got {waveform!r}")
    if not 0.0 < duty < 1.0:
        raise ValueError(f"duty must satisfy 0 < duty < 1, got {duty!r}")
    if not (np.isfinite(ramp_ms) and ramp_ms >= 0):
        raise ValueError(f"ramp_ms must be finite and >= 0, got {ramp_ms!r}")
    return _Params(float(freq), waveform, float(duty), float(ramp_ms))


def _check_depth(depth: float | np.ndarray, n: int) -> float | np.ndarray:
    d = np.asarray(depth, dtype=np.float64)
    if d.ndim == 0:
        if not 0.0 <= float(d) <= 1.0:
            raise ValueError(f"depth must be in [0, 1], got {float(d)!r}")
        return float(d)
    if d.shape != (n,):
        raise ValueError(f"per-sample depth must have shape ({n},), got {d.shape}")
    if not np.all((d >= 0.0) & (d <= 1.0)):
        raise ValueError("per-sample depth values must all be in [0, 1] (and not NaN)")
    return d


def _check_index(name: str, value: int) -> int:
    try:
        return operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer, got {value!r}") from None


def _as_audio(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (1, 2):
        raise ValueError(f"audio must have shape (n,) or (n, channels); got {x.shape}")
    return x


def _apply(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    """``x * g`` with ``g`` broadcast over channels; always returns a new array."""
    return x * g if x.ndim == 1 else x * g[:, None]
