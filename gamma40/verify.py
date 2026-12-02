"""Measure the strength of a periodic amplitude modulation (40 Hz by default) in audio.

This module measures a property of the audio signal only: how much of the audio's amplitude
envelope fluctuates at the target frequency. It says nothing about any listener.

Method (see ``score``): mix to mono, optionally band-pass, take the Hilbert envelope, low-pass
it at 150 Hz, resample it to 1 kHz, trim 50 ms at each edge, and estimate its power spectral
density with Welch's method (Hann window, 4 s segments, 50 % overlap -> 0.25 Hz resolution).

Definitions (``P(f)`` is that PSD; integrals are trapezoidal over the Welch bins, with ``P``
linearly interpolated at band edges that fall between bins, so a bin exactly on an edge counts
with half weight and the result does not jump with bin counts):

* Signal band ``S = [freq - h, freq + h]`` with ``h = 0.5 Hz`` (1 Hz wide). Reference band
  ``R = [freq - 10, freq - 2] ∪ [freq + 2, freq + 10]`` (16 Hz wide in total). For 40 Hz: S is
  39.5-40.5 Hz and R is 30-38 Hz plus 42-50 Hz.
* ``P_S = ∫_S P df``, ``P_R = ∫_R P df``; mean densities ``D_S = P_S / (2h)`` and
  ``D_R = P_R / 16``.
* ``snr_db = 10*log10(D_S / D_R)``. Flat (unmodulated) noise scores about 0 dB. A pure line at
  ``freq`` on the 0.25 Hz grid puts all of its power inside S (Hann main lobe, the bins at
  ``freq ± 0.5`` are its nulls), so ``D_S`` is that line power per Hz of the 1 Hz band.
  For reference, sine AM at depth 0.5 (60 s) scores about 19 dB on full-band pink noise at
  16 kHz, about 20.4 dB on pink noise at 44.1 kHz, and about 29-33 dB on white noise.
* ``mod_index = sqrt(2 * max(P_S - D_R * 2h, 0)) / mean(envelope)``: the amplitude of the
  envelope's sinusoidal component at ``freq`` (its line power with the expected noise share
  removed) relative to the envelope mean. For sine AM of depth ``d`` (gain
  ``1 - d*(1 - cos(2*pi*f*t))/2``) on a steady carrier it equals ``d / (2 - d)``
  (d=0.5 -> 0.333, d=1 -> 1.0); measured on a steady 1 kHz tone within 0.1 % for frequencies
  on the 0.25 Hz grid and within 0.3 % low for frequencies between grid points.
* Short input: with less than 4 s of envelope a single shorter Welch segment is used, the bin
  spacing ``r`` exceeds 0.25 Hz, and ``h`` widens to ``max(0.5, 2*r)`` (the Hann main lobe)
  so the line power is still captured. ``r <= 1 Hz`` is guaranteed by the 1.1 s minimum, so S
  always stays inside the excluded ``freq ± 2 Hz`` zone.

The PSD is divided by the known power response of the 150 Hz zero-phase low-pass before any
band is evaluated, so readings are not biased low near the 140 Hz upper limit (uncorrected,
mod_index read 4 % low at 100 Hz and 36 % low at 140 Hz). The envelope is resampled with a
Kaiser(beta=10) polyphase filter whose passband ripple is below 1e-5 (SciPy's default window
biased mod_index 0.13 % high at 40 Hz). Both corrections leave the definitions above unchanged;
they only remove processing artefacts from ``P``.

How much audio is needed: ``snr_db`` is a statistical estimate (the resolution is fixed at
0.25 Hz, so longer audio lowers the variance but does not raise the expected value). Over 20
seeds of unmodulated pink noise it spread with a standard deviation of 1.7 dB at 10 s (range
-3.6 to +2.4 dB), 0.8 dB at 30 s (-2.0 to +1.4) and 0.5 dB at 60 s (-1.1 to +0.9). Use at
least 30 s, preferably 60 s, for a stable reading. Below 4 s of envelope the frequency
resolution is degraded (a warning is issued) and below 1.1 s of input no result is returned.

Carrier limits: ``snr_db`` depends strongly on the carrier's spectrum, in two ways. (1)
Envelope distortion: carrier energy near or below the modulation frequency does not carry a
clean Hilbert envelope, so the measured component is weaker; sine AM at depth 0.5 gives
``mod_index`` 0.333 on white noise but about 0.29 on ``signals.pink_noise`` and about 0.24 on
true 1/f pink noise. (2) Envelope background: the carrier's own random envelope fluctuation
near ``freq`` sets the reference level ``D_R``; relative to the squared envelope mean it is
about -46 dB/Hz for white noise but -36 to -33 dB/Hz for pink noise (44.1 kHz). The second
effect is the larger one. Measured ``snr_db`` for sine AM at depth 0.5, 60 s, full band:
white noise 29 dB (16 kHz) / 33 dB (44.1 kHz); audio-band pink noise (``signals.pink_noise``
high-passed at 20 Hz) 21 / 22.4 dB; ``signals.pink_noise`` itself (spectrum held flat below
20 Hz) 19.1 / 20.4 dB; true 1/f pink noise (shaped down to the lowest bin) 15.9 / 16.4 dB.
Passing ``band`` measures only that band of the audio, which removes most of effect (1) and
changes the background in (2) to that of the band.

Silence (all-zero input, or a level so low that the squared envelope mean underflows) returns
``snr_db = 0.0`` and ``mod_index = 0.0`` with a warning, so a result is always finite and
JSON-safe. A noise-free modulated signal gives a large but finite ``snr_db`` (~270 dB),
because PSD values are floored at 1e-30 of the squared envelope mean.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy import fft as sp_fft
from scipy import signal

from gamma40 import audio_io, filters

#: Envelope low-pass cutoff (Hz) and order of the Butterworth used for it.
LOWPASS_HZ = 150.0
LOWPASS_ORDER = 4
#: Sample rate (Hz) of the analysed envelope.
ENV_SR = 1000
#: Seconds trimmed from each end of the envelope to drop Hilbert/filter edge transients.
EDGE_TRIM_S = 0.05
#: Welch segment length in seconds (0.25 Hz resolution).
SEGMENT_S = 4.0
#: Half-width (Hz) of the signal band at full resolution.
SIGNAL_HALF_WIDTH_HZ = 0.5
#: Reference band: [freq - 10, freq - 2] and [freq + 2, freq + 10] Hz (16 Hz in total).
REFERENCE_HALF_WIDTH_HZ = 10.0
EXCLUDE_HALF_WIDTH_HZ = 2.0
#: Minimum analysable envelope length (s). At 1 s the Hann main lobe is +/-2 Hz, which still
#: fits inside the excluded zone, so the reference band never contains signal-lobe bins.
MIN_ENVELOPE_S = 1.0
#: Minimum input duration (s): MIN_ENVELOPE_S plus the two trimmed edges.
MIN_DURATION_S = MIN_ENVELOPE_S + 2 * EDGE_TRIM_S
#: PSD values are floored at this fraction of (envelope mean)^2 per Hz, so a perfectly clean
#: or constant envelope yields a large but finite snr_db instead of inf/NaN.
_DENSITY_FLOOR_REL = 1e-30
#: Anti-aliasing window for resample_poly. SciPy's default (Kaiser beta=5) has ~0.13 %
#: passband ripple at 40 Hz, which biased mod_index high by that much; beta=10 keeps the
#: ripple below 1e-5 across 0-150 Hz.
_RESAMPLE_WINDOW = ("kaiser", 10.0)
#: Tolerance for comparing Welch bin frequencies against band edges.
_EDGE_EPS_HZ = 1e-9


@dataclass(frozen=True)
class VerifyResult:
    """Envelope-modulation measurement for one signal.

    ``freq`` target frequency (Hz); ``snr_db`` signal-band vs reference-band mean PSD (dB);
    ``mod_index`` envelope component amplitude at ``freq`` / envelope mean; ``envelope_mean``
    mean Hilbert envelope (input units); ``band`` the pre-filter band or None;
    ``duration_s`` input duration; ``resolution_hz`` Welch bin spacing.
    """

    freq: float
    snr_db: float
    mod_index: float
    envelope_mean: float
    band: tuple[float, float] | None
    duration_s: float
    resolution_hz: float

    def to_dict(self) -> dict:
        """Plain-Python, JSON-serialisable dict (band as a two-element list or None)."""
        return {
            "freq": float(self.freq),
            "snr_db": float(self.snr_db),
            "mod_index": float(self.mod_index),
            "envelope_mean": float(self.envelope_mean),
            "band": None if self.band is None else [float(self.band[0]), float(self.band[1])],
            "duration_s": float(self.duration_s),
            "resolution_hz": float(self.resolution_hz),
        }


def extract_envelope(
    x: np.ndarray,
    sr: int,
    band: tuple[float, float] | None = None,
    *,
    lowpass_hz: float = LOWPASS_HZ,
    env_sr: int = ENV_SR,
) -> np.ndarray:
    """Amplitude envelope of ``x`` as a 1-D array sampled at ``env_sr``.

    Steps: mix to mono (mean across channels), optional zero-phase band-pass to ``band``,
    ``|hilbert(x)|`` (FFT padded to a fast length, then trimmed back), zero-phase low-pass at
    ``lowpass_hz``, polyphase resampling to ``env_sr``, and removal of ``EDGE_TRIM_S`` seconds
    at each end. Integer input is cast to float64 without rescaling.
    """
    mono = _to_mono(x)
    sr = _check_sr(sr)
    if int(env_sr) != env_sr or env_sr <= 0:
        raise ValueError(f"env_sr must be a positive integer, got {env_sr!r}")
    if mono.size / sr <= 2 * EDGE_TRIM_S:
        raise ValueError(
            f"signal too short for envelope extraction ({mono.size / sr:.3f} s); "
            f"need more than {2 * EDGE_TRIM_S:g} s"
        )
    if band is not None:
        low, high = _check_band(band)
        mono = filters.bandpass(mono, sr, low, high)

    n = mono.size
    analytic = signal.hilbert(mono, N=sp_fft.next_fast_len(n))
    env = np.abs(analytic[:n])
    env = filters.lowpass(env, sr, lowpass_hz, order=LOWPASS_ORDER)

    ratio = Fraction(int(env_sr), sr)
    if ratio != 1:
        env = signal.resample_poly(
            env, ratio.numerator, ratio.denominator, window=_RESAMPLE_WINDOW
        )
    trim = int(round(EDGE_TRIM_S * env_sr))
    return env[trim : env.size - trim]


def score(
    x: np.ndarray, sr: int, freq: float = 40.0, band: tuple[float, float] | None = None
) -> VerifyResult:
    """Measure the envelope modulation of ``x`` at ``freq`` Hz.

    ``freq`` must satisfy ``freq - 10 > 0`` and ``freq + 10 <= 150``. ``band`` (low, high) Hz
    restricts the measurement to that band of the audio. ``x`` is ``(n,)`` or
    ``(n, channels)``; channels are averaged. Inputs shorter than 4.1 s (4 s of envelope after
    edge trimming) warn about degraded resolution; shorter than 1.1 s raise ``ValueError``.

    For sine AM of depth ``d`` on a steady carrier, ``mod_index`` is ``d / (2 - d)``.
    """
    freq = _check_freq(freq)
    sr = _check_sr(sr)
    band_t = None if band is None else _check_band(band)
    mono = _to_mono(x)
    duration_s = mono.size / sr
    if duration_s < MIN_DURATION_S:
        raise ValueError(
            f"signal is {duration_s:.3f} s long; at least {MIN_DURATION_S:g} s is needed "
            f"({MIN_ENVELOPE_S:g} s of envelope plus {EDGE_TRIM_S:g} s trimmed at each end)"
        )

    env = extract_envelope(mono, sr, band_t, lowpass_hz=LOWPASS_HZ, env_sr=ENV_SR)
    full_nperseg = int(round(SEGMENT_S * ENV_SR))
    if env.size < full_nperseg:
        warnings.warn(
            f"only {env.size / ENV_SR:.2f} s of envelope available (< {SEGMENT_S:g} s); "
            f"using one {env.size / ENV_SR:.2f} s segment, so frequency resolution is degraded "
            f"({ENV_SR / env.size:.3f} Hz instead of {ENV_SR / full_nperseg:.3f} Hz) and the "
            "estimate is noisy",
            stacklevel=2,
        )
    nperseg = min(full_nperseg, env.size)
    resolution_hz = ENV_SR / nperseg

    envelope_mean = float(np.mean(env))
    floor = _DENSITY_FLOOR_REL * envelope_mean**2
    if not floor > 0.0:
        warnings.warn("signal is silent; reporting snr_db = 0.0 and mod_index = 0.0", stacklevel=2)
        return VerifyResult(freq, 0.0, 0.0, envelope_mean, band_t, duration_s, resolution_hz)

    freqs, psd = signal.welch(
        env, fs=ENV_SR, window="hann", nperseg=nperseg, noverlap=nperseg // 2,
        detrend="constant", scaling="density",
    )
    psd = np.maximum(psd / _lowpass_power_response(freqs, sr), floor)

    half_width = max(SIGNAL_HALF_WIDTH_HZ, 2.0 * resolution_hz)
    signal_width = 2.0 * half_width
    signal_power = _band_integral(freqs, psd, freq - half_width, freq + half_width)
    reference_power = _band_integral(
        freqs, psd, freq - REFERENCE_HALF_WIDTH_HZ, freq - EXCLUDE_HALF_WIDTH_HZ
    ) + _band_integral(freqs, psd, freq + EXCLUDE_HALF_WIDTH_HZ, freq + REFERENCE_HALF_WIDTH_HZ)
    reference_width = 2.0 * (REFERENCE_HALF_WIDTH_HZ - EXCLUDE_HALF_WIDTH_HZ)
    signal_density = signal_power / signal_width
    noise_density = reference_power / reference_width
    snr_db = 10.0 * np.log10(signal_density / noise_density)

    excess_power = max(signal_power - noise_density * signal_width, 0.0)
    mod_index = np.sqrt(2.0 * excess_power) / envelope_mean

    return VerifyResult(
        freq=freq,
        snr_db=float(snr_db),
        mod_index=float(mod_index),
        envelope_mean=envelope_mean,
        band=band_t,
        duration_s=float(duration_s),
        resolution_hz=float(resolution_hz),
    )


def score_file(
    path: str | os.PathLike, freq: float = 40.0, band: tuple[float, float] | None = None
) -> VerifyResult:
    """Read ``path`` with ``audio_io.read_audio`` and ``score`` it."""
    x, sr = audio_io.read_audio(path)
    return score(x, sr, freq=freq, band=band)


def _band_integral(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> float:
    """Trapezoidal integral of ``psd`` over ``[low, high]`` Hz.

    The PSD is linearly interpolated at ``low`` and ``high`` and those points are added to the
    bins strictly inside the interval, so a bin lying exactly on an edge gets half weight and
    the result varies continuously with the edges and the bin spacing.
    """
    inside = (freqs > low + _EDGE_EPS_HZ) & (freqs < high - _EDGE_EPS_HZ)
    f = np.concatenate(([low], freqs[inside], [high]))
    p = np.concatenate(([np.interp(low, freqs, psd)], psd[inside], [np.interp(high, freqs, psd)]))
    return float(np.trapezoid(p, f))


def _lowpass_power_response(freqs: np.ndarray, sr: int) -> np.ndarray:
    """Power response of the zero-phase envelope low-pass (|H|^2 applied twice -> |H|^4)."""
    sos = signal.butter(LOWPASS_ORDER, LOWPASS_HZ, btype="lowpass", fs=sr, output="sos")
    _, h = signal.sosfreqz(sos, worN=freqs, fs=sr)
    # Far above the cutoff the response underflows; those bins are never used by a band
    # (freq + 10 <= LOWPASS_HZ), so clamp to keep the division finite.
    return np.maximum(np.abs(h) ** 4, 1e-12)


def _to_mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        if x.shape[1] < 1:
            raise ValueError(f"audio has no channels; shape {x.shape}")
        x = x.mean(axis=1)
    elif x.ndim != 1:
        raise ValueError(f"audio must have shape (n,) or (n, channels); got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("audio contains NaN or infinite samples")
    return x


def _check_sr(sr: int) -> int:
    if int(sr) != sr or sr <= 0:
        raise ValueError(f"sr must be a positive integer, got {sr!r}")
    if sr / 2.0 <= LOWPASS_HZ:
        raise ValueError(f"sr must exceed {2 * LOWPASS_HZ:g} Hz for envelope analysis, got {sr}")
    return int(sr)


def _check_freq(freq: float) -> float:
    freq = float(freq)
    lo, hi = REFERENCE_HALF_WIDTH_HZ, LOWPASS_HZ - REFERENCE_HALF_WIDTH_HZ
    if not (np.isfinite(freq) and freq - REFERENCE_HALF_WIDTH_HZ > 0 and freq <= hi):
        raise ValueError(f"freq must satisfy {lo:g} < freq <= {hi:g} Hz, got {freq!r}")
    return freq


def _check_band(band: tuple[float, float]) -> tuple[float, float]:
    try:
        low, high = (float(v) for v in band)
    except (TypeError, ValueError):
        raise ValueError(f"band must be a (low, high) pair in Hz, got {band!r}") from None
    if not 0 < low < high:
        raise ValueError(f"band must satisfy 0 < low < high, got {band!r}")
    return low, high
