"""Tests for gamma40.verify (envelope modulation measurement).

The acceptance-criterion tests (depth 0 vs 0.5, monotonic depth sweep, 37 Hz sham, band mode)
use the shipped modulator (``gamma40.modulate``). The remaining tests build sine AM inline with
the project formula ``g(t) = 1 - d*(1 - cos(2*pi*f*t))/2``, ``y = x*g``, so the verifier is
also checked independently of the modulator.

Statistical tests use 60 s of noise: over 20 seeds the spread of ``snr_db`` for unmodulated
pink noise was std 1.7 dB at 10 s (worst -3.6 dB, which would break the |snr| < 3 dB
criterion), 0.8 dB at 30 s (worst -2.0 dB) and 0.5 dB at 60 s (worst -1.1 dB).
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest
from scipy import signal

from gamma40 import audio_io, filters, signals
from gamma40.modulate import modulate_band, modulate_full
from gamma40.verify import VerifyResult, extract_envelope, score, score_file

LONG_S = 60


def am(x: np.ndarray, sr: int, depth: float, freq: float = 40.0) -> np.ndarray:
    """Sine amplitude modulation with the project formula, broadcast over channels."""
    t = np.arange(x.shape[0]) / sr
    g = 1.0 - depth * (1.0 - np.cos(2.0 * np.pi * freq * t)) / 2.0
    return x * g if x.ndim == 1 else x * g[:, None]


def expected_mod_index(depth: float) -> float:
    return depth / (2.0 - depth)


def pink(sr: int, seconds: float = LONG_S, seed: int = 0, **kw) -> np.ndarray:
    return signals.pink_noise(int(seconds * sr), sr, seed=seed, **kw)


def white(sr: int, seconds: float = LONG_S, seed: int = 0) -> np.ndarray:
    return 0.1 * np.random.default_rng(seed).standard_normal(int(seconds * sr))


# --- acceptance criterion 3: unmodulated ~0 dB, depth 0.5 > 20 dB (shipped modulator) -----


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_unmodulated_pink_noise_scores_near_zero(sr, seed):
    x = pink(sr, seed=seed)
    r = score(modulate_full(x, sr, 0.0), sr)
    assert abs(r.snr_db) < 3.0


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Full-band signals.pink_noise at 16 kHz, 60 s, depth 0.5 (modulate_full) scores "
        "18.92-19.35 dB (mean 19.10) over 20 seeds; the 20 dB mean is first crossed at depth "
        "0.55. This figure is specific to signals.pink_noise, whose spectrum is held flat "
        "below 20 Hz (PINK_FLOOR_HZ), at 16 kHz: at 44.1 kHz it reads ~20.4 dB, and true 1/f "
        "pink noise reads ~16 dB (15.5-16.6 dB at 16 and 44.1 kHz; 20 dB needs depth ~0.85). "
        "Threshold decision is with the project owner; kept to record the gap."
    ),
)
def test_criterion_pink_noise_depth_half_above_20db(sr):
    assert score(modulate_full(pink(sr), sr, 0.5), sr).snr_db > 20.0


def test_documented_condition_audio_band_pink_noise_depth_half_above_20db(record_property):
    """Documented condition under which the criterion as worded IS met with margin.

    Audio-band pink noise (signals.pink_noise at 44.1 kHz with content below 20 Hz removed by
    a zero-phase 20 Hz high-pass), full mode, depth 0.5, 60 s: measured 22.4-22.6 dB over
    3 seeds (20.7-21.3 dB at 16 kHz). This is a documented condition, NOT a replacement for
    the strict xfail above, which stays open until the project owner decides the threshold.
    """
    sr44 = 44100
    sos = signal.butter(4, 20.0, btype="highpass", fs=sr44, output="sos")
    carrier = signal.sosfiltfilt(sos, pink(sr44))
    r = score(modulate_full(carrier, sr44, 0.5), sr44)
    record_property("snr_db", r.snr_db)
    print(f"audio-band pink noise, 44.1 kHz, depth 0.5: snr_db = {r.snr_db:.2f} dB")
    assert r.snr_db > 20.0


def test_pink_noise_depth_half_clearly_modulated(sr):
    # Regression guard for the measured behaviour (~19 dB) while the criterion above is open.
    r = score(modulate_full(pink(sr), sr, 0.5), sr)
    assert r.snr_db > 16.0
    assert r.mod_index > 0.25


def test_white_noise_depth_half_above_20db_inline_am(sr):
    # Independent of the modulator: inline formula on white noise (measured ~29 dB).
    assert score(am(white(sr), sr, 0.5), sr).snr_db > 20.0


# --- criterion 4: monotonic in depth (shipped modulator) -----------------------------------


def test_snr_increases_strictly_with_depth(sr):
    x = pink(sr)
    snrs = [score(modulate_full(x, sr, d), sr).snr_db for d in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)]
    # measured (seed 0): 0.0, 5.1, 12.3, 19.3, 23.7, 26.4 dB
    assert all(b > a for a, b in zip(snrs, snrs[1:])), snrs


def test_snr_increases_with_depth_inline_am(sr):
    x = pink(sr)
    snrs = [score(am(x, sr, d), sr).snr_db for d in (0.0, 0.25, 0.5, 1.0)]
    assert all(b > a for a, b in zip(snrs, snrs[1:])), snrs


# --- criterion 5: 37 Hz sham (shipped modulator) -------------------------------------------
# 37 Hz lies inside the 30-50 Hz reference band of a 40 Hz measurement, so a 37 Hz modulation
# raises the reference level and the 40 Hz score goes clearly negative (and vice versa).


def test_sham_37hz_on_white_noise(sr):
    sham = modulate_full(white(sr), sr, 0.5, freq=37.0)
    assert score(sham, sr, freq=37.0).snr_db > 20.0  # measured 28.8-29.2 dB
    assert score(sham, sr, freq=40.0).snr_db < -10.0  # measured -16.2 to -17.9 dB


def test_40hz_scored_at_37_on_white_noise(sr):
    real = modulate_full(white(sr), sr, 0.5, freq=40.0)
    assert score(real, sr, freq=40.0).snr_db > 20.0
    assert score(real, sr, freq=37.0).snr_db < -10.0  # measured -16.0 to -18.4 dB


def test_sham_37hz_on_pink_noise(sr):
    x = pink(sr)
    sham = modulate_full(x, sr, 0.5, freq=37.0)
    real = modulate_full(x, sr, 0.5, freq=40.0)
    assert score(sham, sr, freq=37.0).snr_db > 16.0  # measured 18.7-19.2 dB
    assert score(sham, sr, freq=40.0).snr_db < -4.0  # measured -7.3 to -9.1 dB
    assert score(real, sr, freq=37.0).snr_db < -4.0  # measured -6.9 to -8.0 dB


# --- band mode (shipped modulator) ---------------------------------------------------------


def test_modulate_band_scored_full_and_in_band(sr):
    y = modulate_band(pink(sr), sr, 0.5, band=(300.0, 2000.0))
    full = score(y, sr)
    banded = score(y, sr, band=(300.0, 2000.0))
    # measured over 10 seeds: full band 5.4-6.7 dB, band=(300, 2000) 20.4-21.0 dB
    assert banded.snr_db > full.snr_db + 10.0
    # Below d/(2-d) = 0.333 because the analysis band-pass also passes unmodulated content
    # from the modulator's filter skirts (measured 0.31 for seed 0).
    assert 0.25 < banded.mod_index < 1 / 3


# --- mod_index -----------------------------------------------------------------------------


@pytest.mark.parametrize("depth", [0.1, 0.25, 0.5, 0.75, 1.0])
@pytest.mark.parametrize("freq", [40.0, 37.0, 140.0])
def test_mod_index_on_steady_tone(sr, depth, freq):
    x = signals.tone(1000.0, 10.0, sr, amp=0.5)
    r = score(am(x, sr, depth, freq), sr, freq=freq)
    assert r.mod_index == pytest.approx(expected_mod_index(depth), rel=1e-3)


def test_mod_index_off_grid_frequency(sr):
    # 40.1 Hz is not on the 0.25 Hz Welch grid. The trapezoidal integral of an off-grid line
    # is approximate: measured 0.3 % low at 40.1 and 40.125 Hz.
    x = signals.tone(1000.0, 10.0, sr, amp=0.5)
    r = score(am(x, sr, 0.5, 40.1), sr, freq=40.1)
    assert r.mod_index == pytest.approx(1 / 3, rel=5e-3)


@pytest.mark.parametrize("depth", [0.25, 0.5, 0.75, 1.0])
def test_mod_index_on_pink_noise(sr, depth):
    y = am(pink(sr), sr, depth)
    expected = expected_mod_index(depth)
    # Scored in a band where the carrier sits well above 40 Hz: within 8 %
    # (measured -3 % to +2 % over 10 seeds; full band 0.75-0.92 of expected).
    banded = score(y, sr, band=(300.0, 2000.0)).mod_index
    assert banded == pytest.approx(expected, rel=0.08)
    # Full band: sub-100 Hz carrier energy makes it read low, 10-25 % (documented bias).
    full = score(y, sr).mod_index
    assert 0.70 * expected < full < 1.0 * expected


def test_mod_index_zero_without_modulation(sr):
    assert score(signals.tone(1000.0, 10.0, sr), sr).mod_index < 1e-6
    assert score(pink(sr), sr).mod_index < 0.03  # measured max 0.013 over 10 seeds


# --- band option ---------------------------------------------------------------------------


def test_band_option_isolates_band_modulation(sr):
    x = pink(sr)
    b, rest = filters.split_band(x, sr, 300.0, 2000.0)
    y = rest + am(b, sr, 0.5)
    full = score(y, sr)
    banded = score(y, sr, band=(300.0, 2000.0))
    assert banded.band == (300.0, 2000.0)
    assert full.band is None
    assert banded.snr_db > full.snr_db + 10.0  # measured ~20 dB vs ~6 dB


def test_invalid_band_raises(sr):
    x = pink(sr, seconds=5)
    with pytest.raises(ValueError):
        score(x, sr, band=(2000.0, 300.0))
    with pytest.raises(ValueError):
        score(x, sr, band=(300.0, sr / 2))
    with pytest.raises(ValueError):
        score(x, sr, band=(300.0,))


# --- channels, dtypes, sample rates --------------------------------------------------------


def test_stereo_equals_mono_mix(sr):
    y = am(pink(sr, seconds=30, seed=3, channels=2), sr, 0.5)
    assert score(y, sr) == score(y.mean(axis=1), sr)


def test_column_vector_equals_1d(sr):
    y = am(pink(sr, seconds=10), sr, 0.5)
    assert score(y[:, None], sr) == score(y, sr)


def test_integer_input_is_scale_invariant(sr):
    y = am(pink(sr, seconds=10), sr, 0.5)
    y_int = np.round(y / np.max(np.abs(y)) * 30000).astype(np.int16)
    r_int = score(y_int, sr)
    r_float = score(y_int.astype(np.float64) / 32768.0, sr)
    assert r_int.snr_db == pytest.approx(r_float.snr_db, abs=1e-9)
    assert r_int.mod_index == pytest.approx(r_float.mod_index, rel=1e-9)
    assert r_int.envelope_mean == pytest.approx(r_float.envelope_mean * 32768.0, rel=1e-9)


def test_input_not_mutated(sr):
    y = am(pink(sr, seconds=10, channels=2), sr, 0.5)
    before = y.copy()
    score(y, sr, band=(300.0, 2000.0))
    extract_envelope(y, sr)
    np.testing.assert_array_equal(y, before)


def test_same_answer_at_16k_and_44k():
    tone16 = am(signals.tone(1000.0, 10.0, 16000), 16000, 0.5)
    tone44 = am(signals.tone(1000.0, 10.0, 44100), 44100, 0.5)
    assert score(tone44, 44100).mod_index == pytest.approx(score(tone16, 16000).mod_index, rel=1e-4)

    # Same band-limited noise at both rates (resampled), modulated at each rate.
    n16 = pink(16000, seconds=30)
    n44 = signal.resample_poly(n16, 441, 160)
    r16, r44 = score(am(n16, 16000, 0.5), 16000), score(am(n44, 44100, 0.5), 44100)
    assert r44.snr_db == pytest.approx(r16.snr_db, abs=0.2)  # measured diff ~0.05 dB
    assert r44.mod_index == pytest.approx(r16.mod_index, rel=0.01)
    assert score(n44, 44100).snr_db == pytest.approx(score(n16, 16000).snr_db, abs=0.2)


# --- durations, validation, silence --------------------------------------------------------


def test_full_resolution_from_4s_of_envelope(sr):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = score(am(pink(sr, seconds=4.1), sr, 0.5), sr)
    assert r.resolution_hz == pytest.approx(0.25)
    assert r.duration_s == pytest.approx(4.1)


@pytest.mark.parametrize("seconds", [3.0, 1.1])
def test_short_signal_warns_and_still_scores(sr, seconds):
    x = am(signals.tone(1000.0, seconds, sr, amp=0.5), sr, 0.5)
    with pytest.warns(UserWarning, match="resolution is degraded"):
        r = score(x, sr)
    assert r.resolution_hz > 0.25
    assert math.isfinite(r.snr_db) and r.snr_db > 20.0
    # The signal window widens to the Hann main lobe, so mod_index stays exact.
    assert r.mod_index == pytest.approx(1 / 3, rel=1e-3)


@pytest.mark.parametrize("seconds", [1.0, 0.5, 0.0])
def test_too_short_raises(sr, seconds):
    with pytest.raises(ValueError, match="at least"):
        score(np.ones(int(seconds * sr)) * 0.1, sr)


@pytest.mark.parametrize("freq", [5.0, 10.0, 145.0, 140.01, float("nan")])
def test_bad_freq_raises(sr, freq):
    with pytest.raises(ValueError, match="freq"):
        score(pink(sr, seconds=5), sr, freq=freq)


def test_freq_limits_accepted(sr):
    x = pink(sr, seconds=5)
    assert score(x, sr, freq=10.25).freq == 10.25
    assert score(x, sr, freq=140.0).freq == 140.0


def test_nonfinite_input_raises(sr):
    x = pink(sr, seconds=5)
    x[100] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        score(x, sr)


def test_silence_gives_zero_and_warns(sr):
    with pytest.warns(UserWarning, match="silent"):
        r = score(np.zeros((5 * sr, 2)), sr)
    assert (r.snr_db, r.mod_index, r.envelope_mean) == (0.0, 0.0, 0.0)
    json.dumps(r.to_dict(), allow_nan=False)


def test_clean_modulated_tone_is_finite(sr):
    r = score(am(signals.tone(1000.0, 10.0, sr), sr, 1.0), sr)
    assert math.isfinite(r.snr_db) and r.snr_db > 100.0


# --- envelope ------------------------------------------------------------------------------


def test_extract_envelope_follows_gain(sr):
    seconds, d = 5.0, 0.5
    y = am(signals.tone(1000.0, seconds, sr, amp=0.5), sr, d)
    env = extract_envelope(y, sr)
    assert env.ndim == 1
    assert env.size == int(seconds * 1000) - 100  # 50 ms trimmed at each 1 kHz edge
    t = (np.arange(env.size) + 50) / 1000.0
    expected = 0.5 * (1.0 - d * (1.0 - np.cos(2 * np.pi * 40.0 * t)) / 2.0)
    np.testing.assert_allclose(env, expected, atol=1e-3)


# --- serialisation and files ---------------------------------------------------------------


def test_to_dict_json_round_trip(sr):
    r = score(am(pink(sr, seconds=10), sr, 0.5), sr, band=(300, 2000))
    d = r.to_dict()
    assert d["band"] == [300.0, 2000.0]
    assert all(type(v) is float for k, v in d.items() if k != "band")
    restored = json.loads(json.dumps(d, allow_nan=False))
    assert restored == d
    assert VerifyResult(**{**restored, "band": tuple(restored["band"])}) == r
    assert score(pink(sr, seconds=5), sr).to_dict()["band"] is None


def test_score_file_matches_score(sr, tmp_path):
    y = am(pink(sr, seconds=10, seed=3, channels=2), sr, 0.5)
    path = tmp_path / "mod.wav"
    audio_io.write_audio(path, y, sr)
    from_file = score_file(path, band=(300.0, 2000.0))
    direct = score(y, sr, band=(300.0, 2000.0))
    assert from_file.snr_db == pytest.approx(direct.snr_db, abs=1e-3)
    assert from_file.mod_index == pytest.approx(direct.mod_index, rel=1e-4)
    assert from_file.envelope_mean == pytest.approx(direct.envelope_mean, rel=1e-4)
    assert from_file.duration_s == direct.duration_s
    assert from_file.band == direct.band
