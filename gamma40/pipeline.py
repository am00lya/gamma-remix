"""The full processing chain: modulation by mode, then loudness matching and peak protection.

``process`` is what the command line runs for every output file:

1. Validate every parameter (before any slow step such as stem separation).
2. Modulate according to ``mode`` (``full``, ``band``, ``stems`` or ``layer``), optionally with
   a per-sample depth that follows the input's level (``depth_min``).
3. If ``match_loudness`` (the default), scale the result by one scalar gain so its integrated
   loudness equals the INPUT's, then apply peak protection; otherwise apply peak protection
   only. Peak protection (one scalar gain so the true peak is at most ``peak_ceiling``) is
   always the last stage, so nothing is ever hard-clipped.

Level rules: with matching on, the loudness target is the input's own loudness, so the output
is never louder than the input. With matching off, ``full``, ``band`` and ``stems`` modes only
multiply audio by gains of at most 1; ``layer`` mode adds a noise bed, so with matching off
its output is louder than the input by the bed's contribution (about +0.04 LU at
``layer_db=-20``).

Input must be at least 0.4 s long (one BS.1770 loudness block); shorter input raises
``ValueError`` in every mode, because the loudness target cannot be measured.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

import numpy as np

from gamma40 import filters, loudness, modulate, stems as stems_mod

MODES = ("full", "band", "stems", "layer")

#: A shortfall smaller than this (LU) is rounding, not a missed loudness target.
_MISSED_TOLERANCE_LU = 0.01

Separator = Callable[[np.ndarray, int], Mapping[str, np.ndarray]]


def process(
    x: np.ndarray,
    sr: int,
    *,
    mode: str = "full",
    depth: float = 0.5,
    freq: float = 40.0,
    waveform: str = "sine",
    duty: float = 0.5,
    ramp_ms: float = 1.0,
    band: tuple[float, float] = (300.0, 2000.0),
    stems: Iterable[str] | str = ("other",),
    layer_db: float = -20.0,
    depth_min: float | None = None,
    match_loudness: bool = True,
    peak_ceiling: float = -1.0,
    seed: int = 0,
    separator: Separator | None = None,
    separated: Mapping[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict]:
    """Modulate ``x`` and return ``(y, info)``; ``y`` has the same shape as ``x``.

    ``mode`` selects how the gain envelope is applied (see ``gamma40.modulate``):

    - ``"full"``: the whole signal, ``y = x * g``.
    - ``"band"``: only the ``band`` (Hz) part of the signal.
    - ``"stems"``: only the stems named in ``stems`` (a sequence or a comma-separated string
      of names from ``stems.STEM_NAMES``). Stems come from ``separated`` if given (a mapping
      of stem name to array shaped like ``x``, so a sweep can separate once and reuse it),
      otherwise from ``separator(x, sr)`` (default ``stems.separate``).
    - ``"layer"``: ``x`` is left unchanged and a band-limited pink-noise bed modulated at
      depth 1.0 is added ``layer_db`` dB relative to the input's loudness. ``depth`` is
      ignored in this mode and ``depth_min`` is rejected.

    ``depth_min`` (not None) switches on dynamic depth: per-sample depth between ``depth_min``
    (quiet passages) and ``depth`` (loud passages), from ``modulate.dynamic_depth`` on ``x``.

    ``info`` is a plain JSON-serialisable dict: the parameters used, ``input_lufs``,
    ``output_lufs``, ``target_lufs``, ``makeup_gain_db``, ``peak_gain_db`` (<= 0),
    ``total_gain_db``, ``input_true_peak_dbfs``, ``output_true_peak_dbfs``,
    ``loudness_shortfall_db`` and ``loudness_target_missed`` (True when peak protection
    stopped the output reaching the input's loudness). Loudness values that are ``-inf``
    (silence) are reported as ``None``.

    ``x`` must be floating-point audio scaled to [-1, 1]; integer or bool arrays raise
    ``ValueError`` rather than being read as raw sample values.

    Raises ``ValueError`` for invalid parameters, input shorter than 0.4 s, or silent input in
    layer mode; ``stems.StemsUnavailableError`` if stems mode needs Demucs and it is missing.
    """
    xf = _check_audio(x, sr)
    targets = _validate(
        xf, sr, mode=mode, depth=depth, freq=freq, waveform=waveform, duty=duty,
        ramp_ms=ramp_ms, band=band, stems=stems, layer_db=layer_db, depth_min=depth_min,
        peak_ceiling=peak_ceiling,
    )
    input_lufs = loudness.integrated_lufs(xf, sr)
    if mode == "layer" and not np.isfinite(input_lufs):
        raise ValueError(
            "layer mode needs audible input: the noise bed's level is set relative to the "
            "input's loudness, and this input is silent (below the -70 LUFS gate)"
        )

    d: float | np.ndarray = float(depth)
    if depth_min is not None:
        d = modulate.dynamic_depth(xf, sr, float(depth_min), float(depth))
    env = dict(freq=freq, waveform=waveform, duty=duty, ramp_ms=ramp_ms)

    if mode == "full":
        y = modulate.modulate_full(xf, sr, d, **env)
    elif mode == "band":
        y = modulate.modulate_band(xf, sr, d, band=tuple(band), **env)
    elif mode == "stems":
        parts = _get_stems(xf, sr, separator, separated)
        y = modulate.modulate_stems(parts, sr, d, targets=targets, **env)
    else:
        y = modulate.layer_noise(xf, sr, layer_db, band=tuple(band), seed=seed, **env)

    if match_loudness and np.isfinite(input_lufs):
        out, li = loudness.match_loudness(y, sr, input_lufs, peak_ceiling)
        target: float | None = input_lufs
        makeup_db, peak_db = li.makeup_gain_db, li.peak_gain_db
        output_lufs, output_tp = li.output_lufs, li.output_true_peak_dbfs
    else:
        out, peak_db = loudness.protect_peak(y, sr, peak_ceiling)
        target, makeup_db = None, 0.0
        output_lufs = loudness.integrated_lufs(out, sr)
        output_tp = loudness.true_peak_dbfs(out, sr)

    shortfall = None
    missed = False
    if target is not None and np.isfinite(output_lufs):
        shortfall = max(0.0, target - output_lufs)
        missed = bool(peak_db < 0.0 and shortfall > _MISSED_TOLERANCE_LU)

    info = {
        **_params(mode, depth, depth_min, freq, waveform, duty, ramp_ms, band, targets,
                  layer_db, seed),
        "match_loudness": bool(match_loudness),
        "peak_ceiling_dbtp": float(peak_ceiling),
        "sr": int(sr),
        "channels": 1 if xf.ndim == 1 else int(xf.shape[1]),
        "duration_s": xf.shape[0] / sr,
        "input_lufs": _finite(input_lufs),
        "target_lufs": _finite(target),
        "output_lufs": _finite(output_lufs),
        "makeup_gain_db": float(makeup_db),
        "peak_gain_db": float(peak_db),
        "total_gain_db": float(makeup_db + peak_db),
        "input_true_peak_dbfs": _finite(loudness.true_peak_dbfs(xf, sr)),
        "output_true_peak_dbfs": _finite(output_tp),
        "loudness_shortfall_db": shortfall,
        "loudness_target_missed": missed,
    }
    return out, info


def parse_stem_names(stems: Iterable[str] | str) -> tuple[str, ...]:
    """Normalise ``stems`` (sequence or ``"other,bass"``) to a tuple of valid stem names.

    Raises ``ValueError`` for an empty selection or a name not in ``stems.STEM_NAMES``.
    """
    raw = stems.split(",") if isinstance(stems, str) else list(stems)
    names = tuple(dict.fromkeys(str(s).strip() for s in raw if str(s).strip()))
    if not names:
        raise ValueError(f"choose at least one stem from {', '.join(stems_mod.STEM_NAMES)}")
    unknown = [s for s in names if s not in stems_mod.STEM_NAMES]
    if unknown:
        raise ValueError(
            f"unknown stem name(s) {', '.join(unknown)}; choose from "
            f"{', '.join(stems_mod.STEM_NAMES)}"
        )
    return names


def _validate(
    x: np.ndarray, sr: int, *, mode: str, depth: float, freq: float, waveform: str,
    duty: float, ramp_ms: float, band: tuple[float, float], stems: Iterable[str] | str,
    layer_db: float, depth_min: float | None, peak_ceiling: float,
) -> tuple[str, ...]:
    """Check every parameter up front; returns the parsed stem names (empty unless stems)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}; got {mode!r}")
    if not (np.isfinite(depth) and 0.0 <= depth <= 1.0):
        raise ValueError(f"depth must be between 0 and 1, got {depth!r}")
    if depth_min is not None:
        if mode == "layer":
            raise ValueError(
                "depth_min has no effect in layer mode: the noise bed is always fully modulated"
            )
        if not (np.isfinite(depth_min) and 0.0 <= depth_min <= depth):
            raise ValueError(
                f"depth_min must be between 0 and depth ({depth:g}), got {depth_min!r}"
            )
    if not np.isfinite(peak_ceiling):
        raise ValueError(f"peak_ceiling must be a finite dBTP value, got {peak_ceiling!r}")
    # A one-sample envelope runs all of modulate's checks on freq, waveform, duty and ramp_ms.
    modulate.gain_envelope(1, sr, 0.0, freq, waveform, duty=duty, ramp_ms=ramp_ms)
    if mode in ("band", "layer"):
        try:
            low, high = (float(v) for v in band)
        except (TypeError, ValueError):
            raise ValueError(f"band must be a (low, high) pair in Hz, got {band!r}") from None
        filters.butter_bandpass_sos(low, high, sr)
    if mode == "layer" and not np.isfinite(layer_db):
        raise ValueError(f"layer_db must be a finite dB value, got {layer_db!r}")
    if mode != "stems":
        return ()
    if x.ndim == 2 and x.shape[1] > 2:
        raise ValueError(f"stems mode supports mono or stereo audio, got {x.shape[1]} channels")
    return parse_stem_names(stems)


def _get_stems(
    x: np.ndarray, sr: int, separator: Separator | None,
    separated: Mapping[str, np.ndarray] | None,
) -> dict[str, np.ndarray]:
    if separated is None:
        sep = separator if separator is not None else stems_mod.separate
        separated = sep(x, sr)
    parts = {name: np.asarray(a, dtype=np.float64) for name, a in separated.items()}
    wrong = {name: a.shape for name, a in parts.items() if a.shape != x.shape}
    if wrong:
        raise ValueError(f"separated stems must match the input shape {x.shape}; got {wrong}")
    return parts


def _params(
    mode: str, depth: float, depth_min: float | None, freq: float, waveform: str, duty: float,
    ramp_ms: float, band: tuple[float, float], targets: tuple[str, ...], layer_db: float,
    seed: int,
) -> dict:
    """The parameters that actually shaped the output, as plain Python values."""
    p: dict = {"mode": mode, "freq": float(freq), "waveform": waveform}
    if waveform == "square":
        p.update(duty=float(duty), ramp_ms=float(ramp_ms))
    if mode == "layer":
        p.update(depth=1.0, depth_min=None, layer_db=float(layer_db), seed=int(seed))
    else:
        p.update(depth=float(depth), depth_min=None if depth_min is None else float(depth_min))
    if mode in ("band", "layer"):
        p["band"] = [float(band[0]), float(band[1])]
    if mode == "stems":
        p["stems"] = list(targets)
    return p


def _check_audio(x: np.ndarray, sr: int) -> np.ndarray:
    raw = np.asarray(x)
    if raw.dtype.kind in "biu":
        raise ValueError(
            f"audio has integer dtype {raw.dtype}; process() expects float audio scaled to "
            "[-1, 1] (e.g. soundfile.read(path, dtype='float64') or audio_io.read_audio)"
        )
    xf = np.asarray(raw, dtype=np.float64)
    if xf.ndim not in (1, 2) or (xf.ndim == 2 and xf.shape[1] < 1):
        raise ValueError(f"audio must have shape (n,) or (n, channels); got {xf.shape}")
    if int(sr) != sr or sr <= 0:
        raise ValueError(f"sr must be a positive integer, got {sr!r}")
    if not np.all(np.isfinite(xf)):
        raise ValueError("input contains NaN or infinite samples")
    if xf.shape[0] < loudness.BLOCK_S * sr:
        raise ValueError(
            f"input is {xf.shape[0] / sr:.3f} s long; at least {loudness.BLOCK_S:g} s is needed "
            "to measure its loudness"
        )
    return xf


def _finite(v: float | None) -> float | None:
    return None if v is None or not np.isfinite(v) else float(v)
