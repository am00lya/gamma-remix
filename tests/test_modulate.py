"""Tests for gamma40.modulate."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal

from gamma40 import filters, loudness, signals
from gamma40.modulate import (
    WAVEFORMS,
    dynamic_depth,
    gain_envelope,
    layer_noise,
    modulate_band,
    modulate_full,
    modulate_stems,
)


def _env_mod_index(x: np.ndarray, sr: int, freq: float, band=None) -> float:
    """Amplitude of the ``freq`` component of the Hilbert envelope divided by its mean.

    ``len(x)`` must hold an integer number of ``freq`` cycles so the component sits on one
    FFT bin. For sine AM of depth d on a steady carrier this is ``d / (2 - d)``. The Hilbert
    envelope only equals the AM envelope when the carrier has no content near or below
    ``freq``, so broadband (pink) signals are band-passed to ``band`` first.
    """
    if band is not None:
        x = filters.bandpass(x, sr, *band)
    env = np.abs(signal.hilbert(x))
    spec = np.fft.rfft(env)
    k = freq * len(x) / sr
    assert k == int(k), "window must hold an integer number of cycles"
    return float(2 * np.abs(spec[int(k)]) / np.abs(spec[0]))


#: measurement band for envelope checks on broadband pink noise (see _env_mod_index)
BROAD = (500.0, 4000.0)


def _tone_amplitude(x: np.ndarray, sr: int, freq: float) -> float:
    """Amplitude of a sinusoid at ``freq`` that sits exactly on an FFT bin."""
    k = freq * len(x) / sr
    assert k == int(k)
    return float(2 * np.abs(np.fft.rfft(x)[int(k)]) / len(x))


# ------------------------------------------------------------------------- gain_envelope


def test_waveforms_constant():
    assert WAVEFORMS == ("sine", "square")


def test_sine_envelope_formula_and_range(sr):
    d = 0.7
    n = sr  # 1 s = 40 full cycles
    g = gain_envelope(n, sr, d)
    t = np.arange(n) / sr
    assert g.shape == (n,)
    assert g.dtype == np.float64
    np.testing.assert_allclose(g, 1 - d * (1 - np.cos(2 * np.pi * 40 * t)) / 2, atol=1e-12)
    assert g[0] == 1.0
    assert g.max() == pytest.approx(1.0, abs=1e-12)
    assert g.min() == pytest.approx(1 - d, abs=1e-12)
    # 40 Hz at 16 kHz: 400 samples per period, minimum half way through
    assert g[200] == pytest.approx(1 - d, abs=1e-12)
    assert g[400] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("waveform", WAVEFORMS)
@pytest.mark.parametrize("depth", [0.1, 0.5, 1.0])
@pytest.mark.parametrize("ramp_ms", [0.0, 1.0, 5.0])
def test_envelope_never_leaves_bounds(sr, waveform, depth, ramp_ms):
    g = gain_envelope(3 * sr, sr, depth, 37.3, waveform, duty=0.3, ramp_ms=ramp_ms)
    assert g.max() <= 1.0
    assert g.min() >= 1.0 - depth
    assert g.max() == pytest.approx(1.0, abs=1e-6)
    assert g.min() == pytest.approx(1.0 - depth, abs=1e-6)


@pytest.mark.parametrize("waveform", WAVEFORMS)
def test_depth_zero_is_exactly_ones(sr, waveform):
    g = gain_envelope(sr, sr, 0.0, waveform=waveform)
    assert np.array_equal(g, np.ones(sr))


def test_empty_envelope(sr):
    assert gain_envelope(0, sr, 0.5).shape == (0,)


@pytest.mark.parametrize("waveform", WAVEFORMS)
@pytest.mark.parametrize("freq", [40.0, 37.0, 41.3])
def test_phase_continuity_across_chunks(sr, waveform, freq):
    n, split = 12345, 4567
    whole = gain_envelope(n, sr, 0.8, freq, waveform, duty=0.4, ramp_ms=2.0)
    a = gain_envelope(split, sr, 0.8, freq, waveform, duty=0.4, ramp_ms=2.0)
    b = gain_envelope(n - split, sr, 0.8, freq, waveform, duty=0.4, ramp_ms=2.0, start_sample=split)
    assert np.array_equal(np.concatenate([a, b]), whole)


def test_start_sample_offsets_time(sr):
    g = gain_envelope(1000, sr, 0.6, 37.0, start_sample=777)
    t = (777 + np.arange(1000)) / sr
    np.testing.assert_allclose(g, 1 - 0.6 * (1 - np.cos(2 * np.pi * 37 * t)) / 2, atol=1e-12)


@pytest.mark.parametrize("waveform", WAVEFORMS)
@pytest.mark.parametrize("freq", [37.0, 40.5, 43.25])
def test_non_default_freq_has_right_period(sr, waveform, freq):
    # 4 s window: 0.25 Hz resolution, every freq above lands on a bin
    n = 4 * sr
    g = gain_envelope(n, sr, 1.0, freq, waveform, ramp_ms=1.0)
    spec = np.abs(np.fft.rfft(g - g.mean()))
    peak_hz = np.argmax(spec) * sr / n
    assert peak_hz == freq


def test_sine_37hz_matches_formula(sr):
    g = gain_envelope(2 * sr, sr, 1.0, 37.0)
    t = np.arange(2 * sr) / sr
    np.testing.assert_allclose(g, (1 + np.cos(2 * np.pi * 37 * t)) / 2, atol=1e-12)


@pytest.mark.parametrize("duty", [0.2, 0.3, 0.5, 0.75])
def test_hard_square_duty_exact(sr, duty):
    # 40 Hz at 16 kHz = 400 samples per period; 10 periods
    d = 0.6
    g = gain_envelope(4000, sr, d, 40.0, "square", duty=duty, ramp_ms=0.0)
    assert set(np.unique(g)) == {1.0 - d, 1.0}
    period = g[:400]
    n_high = int(round(duty * 400))
    # period starts at full level and stays there for exactly duty of the period
    assert np.all(period[:n_high] == 1.0)
    assert np.all(period[n_high:] == 1.0 - d)
    assert np.array_equal(g.reshape(10, 400), np.tile(period, (10, 1)))
    # hard edges: a full-depth jump
    assert np.max(np.abs(np.diff(g))) == pytest.approx(d)


@pytest.mark.parametrize("duty", [0.2, 0.5, 0.8])
def test_square_with_ramp_honours_duty(sr, duty):
    d = 1.0
    n = 10 * 400  # integer number of periods
    g = gain_envelope(n, sr, d, 40.0, "square", duty=duty, ramp_ms=1.0)
    # time above the half-way level is duty (ramps are centred on the nominal edges)
    assert np.mean(g > 1 - d / 2) == pytest.approx(duty, abs=1.5 / 400)
    # symmetric ramps preserve the mean of the hard square exactly
    assert g.mean() == pytest.approx(1 - d * (1 - duty), abs=1e-9)
    # samples sitting exactly at full level: duty minus one ramp length (16 samples)
    assert np.mean(g == 1.0) == pytest.approx(duty - 16 / 400, abs=1.5 / 400)


def test_square_ramp_is_smooth_raised_cosine(sr):
    d = 1.0
    ramp_ms = 1.0
    ramp_n = ramp_ms * 1e-3 * sr  # 16 samples
    g = gain_envelope(4000, sr, d, 40.0, "square", duty=0.5, ramp_ms=ramp_ms)
    step = np.max(np.abs(np.diff(g)))
    # raised cosine over N samples: max step = d*sin(pi/(2N)) ~ d*pi/(2N) ~ 0.098 d
    assert step == pytest.approx(d * np.sin(np.pi / (2 * ramp_n)), rel=0.05)
    assert step < 0.15 * d
    # in-transition samples per edge ~ ramp length; two edges per period, 10 periods
    in_ramp = np.sum((g > 1 - d + 1e-12) & (g < 1 - 1e-12))
    assert in_ramp / 20 == pytest.approx(ramp_n, abs=1.0)
    # one falling edge, checked against the raised-cosine formula: centred on sample 200
    edge = g[192:209]
    expected = 1 - d * 0.5 * (1 - np.cos(np.pi * (np.arange(192, 209) - 192) / ramp_n))
    np.testing.assert_allclose(edge, expected, atol=1e-9)


def test_square_ramp_zero_is_hard_edge(sr):
    g = gain_envelope(4000, sr, 1.0, 40.0, "square", ramp_ms=0.0)
    assert np.max(np.abs(np.diff(g))) == 1.0


def test_square_starts_period_at_full_level_mid_ramp(sr):
    # ramp is centred on the nominal edge at t=0, so g(0) is half way up the ramp
    g = gain_envelope(400, sr, 1.0, 40.0, "square", ramp_ms=1.0)
    assert g[0] == pytest.approx(0.5)
    assert g[8] == pytest.approx(1.0)  # half a ramp later: full level


@pytest.mark.parametrize(
    "duty,ramp_ms", [(0.05, 10.0), (0.95, 10.0), (0.5, 100.0), (0.01, 25.0), (0.99, 1e6)]
)
def test_square_ramp_clamped_for_extreme_settings(sr, duty, ramp_ms):
    d = 0.8
    n = 10 * 400
    g = gain_envelope(n, sr, d, 40.0, "square", duty=duty, ramp_ms=ramp_ms)
    assert np.all(np.isfinite(g))
    assert g.max() <= 1.0 and g.min() >= 1 - d
    # area preserved even with the ramp clamped to min(duty, 1 - duty) of a period
    assert g.mean() == pytest.approx(1 - d * (1 - duty), abs=1e-3)
    assert np.mean(g > 1 - d / 2) == pytest.approx(duty, abs=2 / 400)
    # still reaches both levels
    assert g.max() == pytest.approx(1.0, abs=0.01)
    assert g.min() == pytest.approx(1 - d, abs=0.01)


@pytest.mark.parametrize("waveform", WAVEFORMS)
def test_per_sample_depth_array(sr, waveform):
    n = 2 * sr
    depth = np.linspace(0.0, 1.0, n)
    g = gain_envelope(n, sr, depth, waveform=waveform)
    full = gain_envelope(n, sr, 1.0, waveform=waveform)
    # g = 1 - d*s, and s = 1 - full at depth 1
    np.testing.assert_allclose(g, 1 - depth * (1 - full), atol=1e-12)
    assert np.all(g <= 1.0) and np.all(g >= 1 - depth)
    zero = gain_envelope(n, sr, np.zeros(n), waveform=waveform)
    assert np.array_equal(zero, np.ones(n))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"depth": -0.1},
        {"depth": 1.01},
        {"depth": float("nan")},
        {"depth": np.full(100, 0.5)},  # wrong length
        {"depth": np.array([0.5] * 999 + [1.5])},
        {"depth": np.array([0.5] * 999 + [np.nan])},
        {"depth": np.full((1000, 1), 0.5)},
        {"depth": 0.5, "waveform": "triangle"},
        {"depth": 0.5, "waveform": "square", "duty": 0.0},
        {"depth": 0.5, "waveform": "square", "duty": 1.0},
        {"depth": 0.5, "waveform": "square", "duty": 1.5},
        {"depth": 0.5, "ramp_ms": -1.0},
        {"depth": 0.5, "freq": 0.0},
        {"depth": 0.5, "freq": -40.0},
        {"depth": 0.5, "freq": 9000.0},
    ],
)
def test_invalid_params_raise(sr, kwargs):
    with pytest.raises(ValueError):
        gain_envelope(1000, sr, **kwargs)


def test_invalid_n_samples_raise(sr):
    with pytest.raises(ValueError):
        gain_envelope(-1, sr, 0.5)
    with pytest.raises(ValueError):
        gain_envelope(10.5, sr, 0.5)


def test_invalid_depth_raises_in_modes(sr, pink_mono):
    with pytest.raises(ValueError):
        modulate_full(pink_mono, sr, 1.5)
    with pytest.raises(ValueError):
        modulate_band(pink_mono, sr, -0.5)
    with pytest.raises(ValueError):
        modulate_full(pink_mono, sr, 0.5, waveform="saw")


# --------------------------------------------------------------- full / band, depth 0


@pytest.mark.parametrize("waveform", WAVEFORMS)
def test_depth_zero_full_returns_input(sr, pink_mono, pink_stereo, waveform):
    for x in (pink_mono, pink_stereo):
        y = modulate_full(x, sr, 0.0, waveform=waveform)
        assert y.shape == x.shape
        assert np.max(np.abs(y - x)) <= 1e-6
        assert np.array_equal(y, x)  # in fact exact: x * 1.0


@pytest.mark.parametrize("waveform", WAVEFORMS)
def test_depth_zero_band_returns_input(sr, pink_mono, pink_stereo, waveform):
    for x in (pink_mono, pink_stereo):
        y = modulate_band(x, sr, 0.0, waveform=waveform)
        assert y.shape == x.shape
        assert np.max(np.abs(y - x)) <= 1e-6


# ------------------------------------------------------------------ full: sidebands


def test_full_1k_tone_sidebands(sr, tone_1k):
    # tone_1k: 2 s, amplitude 0.5. 2 s holds whole cycles of 960, 1000 and 1040 Hz.
    a = 0.5
    y = modulate_full(tone_1k, sr, 1.0)
    carrier = _tone_amplitude(y, sr, 1000.0)
    lower = _tone_amplitude(y, sr, 960.0)
    upper = _tone_amplitude(y, sr, 1040.0)
    assert carrier == pytest.approx(0.5 * a, rel=1e-9)
    assert lower == pytest.approx(0.25 * a, rel=1e-9)
    assert upper == pytest.approx(0.25 * a, rel=1e-9)
    assert 20 * np.log10(lower / carrier) == pytest.approx(-6.0206, abs=1e-4)
    assert 20 * np.log10(upper / carrier) == pytest.approx(-6.0206, abs=1e-4)
    # nothing else in the spectrum
    spec = 2 * np.abs(np.fft.rfft(y)) / len(y)
    spec[[1920, 2000, 2080]] = 0.0
    assert spec.max() < 1e-9


@pytest.mark.parametrize("depth", [0.25, 0.5])
def test_full_1k_tone_sidebands_partial_depth(sr, tone_1k, depth):
    # g = (1 - d/2) + (d/2) cos -> carrier a(1 - d/2), sidebands a*d/4 each
    a = 0.5
    y = modulate_full(tone_1k, sr, depth)
    assert _tone_amplitude(y, sr, 1000.0) == pytest.approx(a * (1 - depth / 2), rel=1e-9)
    assert _tone_amplitude(y, sr, 960.0) == pytest.approx(a * depth / 4, rel=1e-9)
    assert _tone_amplitude(y, sr, 1040.0) == pytest.approx(a * depth / 4, rel=1e-9)


@pytest.mark.parametrize("depth", [0.3, 0.5, 1.0])
def test_full_envelope_mod_index(sr, pink_mono, depth):
    y = modulate_full(pink_mono, sr, depth)
    assert _env_mod_index(y, sr, 40.0, BROAD) == pytest.approx(depth / (2 - depth), abs=0.05)
    assert _env_mod_index(pink_mono, sr, 40.0, BROAD) < 0.05


# ------------------------------------------------------------------------ band mode


def test_band_mode_leaves_out_of_band_spectrum_unchanged(sr, pink_mono):
    y = modulate_band(pink_mono, sr, 1.0)
    f, p_in = signal.welch(pink_mono, sr, nperseg=4096)
    _, p_out = signal.welch(y, sr, nperseg=4096)
    diff_db = 10 * np.log10(p_out / p_in)
    low = (f > 0) & (f < 150)
    high = f > 4000
    # observed: max |diff| ~0.008 dB below 150 Hz and ~0.0015 dB above 4 kHz
    assert np.max(np.abs(diff_db[low])) < 0.5
    assert np.max(np.abs(diff_db[high])) < 0.5


def test_band_mode_modulates_in_band(sr, pink_mono):
    y = modulate_band(pink_mono, sr, 1.0)
    f, p_in = signal.welch(pink_mono, sr, nperseg=4096)
    _, p_out = signal.welch(y, sr, nperseg=4096)
    mid = (f > 500) & (f < 1500)
    # mean(g^2) at depth 1 sine = 3/8 -> -4.26 dB in the band centre (observed ~-4.16 dB)
    assert 10 * np.log10(p_out[mid].sum() / p_in[mid].sum()) == pytest.approx(-4.26, abs=0.3)
    # the band's envelope carries the full 40 Hz modulation, the original's does not
    # (measured well inside the band, where the band-pass passes ~everything)
    assert _env_mod_index(y, sr, 40.0, (600.0, 1200.0)) == pytest.approx(1.0, abs=0.1)
    assert _env_mod_index(pink_mono, sr, 40.0, (600.0, 1200.0)) < 0.05
    # outside the band the envelope stays unmodulated
    assert _env_mod_index(y, sr, 40.0, (4000.0, 7000.0)) < 0.05


def test_band_mode_is_exact_split(sr, pink_mono):
    g = gain_envelope(len(pink_mono), sr, 0.7)
    b, rest = filters.split_band(pink_mono, sr, 300.0, 2000.0)
    np.testing.assert_allclose(modulate_band(pink_mono, sr, 0.7), rest + b * g, atol=1e-15)


def test_band_mode_rejects_bad_band(sr, pink_mono):
    with pytest.raises(ValueError):
        modulate_band(pink_mono, sr, 0.5, band=(2000.0, 300.0))


# ------------------------------------------------------------------- stereo / shapes


@pytest.mark.parametrize("waveform", WAVEFORMS)
def test_stereo_constant_carriers_share_one_gain(sr, waveform):
    n = sr
    x = np.ones((n, 2)) * np.array([0.3, -0.7])
    y = modulate_full(x, sr, 0.8, waveform=waveform)
    assert y.shape == (n, 2)
    g = gain_envelope(n, sr, 0.8, waveform=waveform)
    np.testing.assert_allclose(y[:, 0] / 0.3, g, atol=1e-12)
    np.testing.assert_allclose(y[:, 1] / -0.7, g, atol=1e-12)


@pytest.mark.parametrize("mode", ["full", "band"])
def test_stereo_identical_channels_stay_identical(sr, pink_mono, mode):
    x = np.column_stack([pink_mono, pink_mono])
    fn = modulate_full if mode == "full" else modulate_band
    y = fn(x, sr, 0.9)
    assert y.shape == x.shape
    assert np.array_equal(y[:, 0], y[:, 1])
    np.testing.assert_allclose(y[:, 0], fn(pink_mono, sr, 0.9), atol=1e-15)


@pytest.mark.parametrize("mode", ["full", "band"])
def test_stereo_each_channel_matches_mono_processing(sr, pink_stereo, mode):
    fn = modulate_full if mode == "full" else modulate_band
    y = fn(pink_stereo, sr, 0.6, waveform="square")
    for c in range(2):
        np.testing.assert_allclose(y[:, c], fn(pink_stereo[:, c], sr, 0.6, waveform="square"), atol=1e-15)


@pytest.mark.parametrize("mode", ["full", "band"])
def test_shape_n1_and_n_handled(sr, pink_mono, mode):
    fn = modulate_full if mode == "full" else modulate_band
    y1 = fn(pink_mono, sr, 0.5)
    yn1 = fn(pink_mono[:, None], sr, 0.5)
    assert y1.shape == pink_mono.shape
    assert yn1.shape == (len(pink_mono), 1)
    np.testing.assert_allclose(yn1[:, 0], y1, atol=1e-15)


def test_rejects_3d_audio(sr):
    with pytest.raises(ValueError):
        modulate_full(np.zeros((10, 2, 2)), sr, 0.5)


def test_per_sample_depth_in_modes(sr, pink_stereo):
    n = len(pink_stereo)
    depth = np.linspace(0.0, 1.0, n)
    g = gain_envelope(n, sr, depth)
    np.testing.assert_allclose(modulate_full(pink_stereo, sr, depth), pink_stereo * g[:, None])
    b, rest = filters.split_band(pink_stereo, sr, 300.0, 2000.0)
    np.testing.assert_allclose(modulate_band(pink_stereo, sr, depth), rest + b * g[:, None], atol=1e-15)


# ------------------------------------------------------------------- integer / mutation


def test_integer_input_accepted(sr):
    rng = np.random.default_rng(3)
    x = rng.integers(-20000, 20000, size=(sr, 2)).astype(np.int16)
    y = modulate_full(x, sr, 0.5)
    assert y.dtype == np.float64
    np.testing.assert_allclose(y, x.astype(np.float64) * gain_envelope(sr, sr, 0.5)[:, None])
    yb = modulate_band(x[:, 0], sr, 0.0)
    np.testing.assert_allclose(yb, x[:, 0].astype(np.float64), atol=1e-6)
    d = dynamic_depth(x, sr, 0.2, 0.8)
    assert d.shape == (sr,)


def test_inputs_never_mutated(sr, pink_mono, pink_stereo):
    xm, xs = pink_mono.copy(), pink_stereo.copy()
    depth = np.full(len(pink_mono), 0.5)
    depth_copy = depth.copy()
    stems = {"other": pink_stereo, "drums": pink_stereo[::-1].copy()}
    drums_copy = stems["drums"].copy()

    modulate_full(pink_mono, sr, depth)
    modulate_band(pink_stereo, sr, 1.0, waveform="square")
    modulate_stems(stems, sr, 0.5)
    layer_noise(pink_stereo, sr)
    dynamic_depth(pink_stereo, sr, 0.1, 0.9)
    gain_envelope(len(depth), sr, depth)

    assert np.array_equal(pink_mono, xm)
    assert np.array_equal(pink_stereo, xs)
    assert np.array_equal(depth, depth_copy)
    assert np.array_equal(stems["drums"], drums_copy)
    assert list(stems) == ["other", "drums"]


# ----------------------------------------------------------------------------- stems


def _make_stems(sr: int, channels: int) -> dict[str, np.ndarray]:
    n = 2 * sr
    return {
        name: signals.pink_noise(n, sr, seed=10 + i, channels=channels, rms=0.05 * (i + 1))
        for i, name in enumerate(("vocals", "drums", "bass", "other"))
    }


@pytest.mark.parametrize("channels", [1, 2])
def test_stems_depth_zero_is_exact_sum(sr, channels):
    stems = _make_stems(sr, channels)
    expected = stems["vocals"] + stems["drums"] + stems["bass"] + stems["other"]
    y = modulate_stems(stems, sr, 0.0, targets=("other", "bass"))
    assert y.shape == expected.shape
    assert np.array_equal(y, expected)


@pytest.mark.parametrize("channels", [1, 2])
def test_stems_only_targets_modulated(sr, channels):
    stems = _make_stems(sr, channels)
    n = len(stems["other"])
    g = gain_envelope(n, sr, 0.8)
    gb = g if channels == 1 else g[:, None]
    y = modulate_stems(stems, sr, 0.8, targets=("other",))
    # same summation order, untargeted stems added as-is: bit-for-bit equal
    expected = stems["vocals"] + stems["drums"] + stems["bass"] + stems["other"] * gb
    assert np.array_equal(y, expected)
    # and the untargeted remainder really is unmodulated
    rest = y - stems["other"] * gb
    modded = y - (stems["vocals"] + stems["drums"] + stems["bass"])
    if channels == 2:
        rest, modded = rest[:, 0], modded[:, 0]
    assert _env_mod_index(rest, sr, 40.0, BROAD) < 0.05
    assert _env_mod_index(modded, sr, 40.0, BROAD) == pytest.approx(0.8 / 1.2, abs=0.05)


def test_stems_multiple_targets_and_string_target(sr):
    stems = _make_stems(sr, 1)
    g = gain_envelope(len(stems["other"]), sr, 0.5, waveform="square")
    y = modulate_stems(stems, sr, 0.5, targets=["drums", "other"], waveform="square")
    expected = stems["vocals"] + stems["drums"] * g + stems["bass"] + stems["other"] * g
    assert np.array_equal(y, expected)
    y_str = modulate_stems(stems, sr, 0.5, targets="other")
    assert np.array_equal(y_str, modulate_stems(stems, sr, 0.5, targets=("other",)))


def test_stems_unknown_target_names_available(sr):
    stems = _make_stems(sr, 1)
    with pytest.raises(ValueError) as exc:
        modulate_stems(stems, sr, 0.5, targets=("guitar",))
    msg = str(exc.value)
    assert "guitar" in msg
    for name in ("vocals", "drums", "bass", "other"):
        assert name in msg


def test_stems_shape_mismatch_and_empty(sr):
    stems = _make_stems(sr, 1)
    stems["bass"] = stems["bass"][:-1]
    with pytest.raises(ValueError):
        modulate_stems(stems, sr, 0.5)
    with pytest.raises(ValueError):
        modulate_stems({}, sr, 0.5)


# ----------------------------------------------------------------------- layer_noise


@pytest.mark.parametrize("layer_db", [-20.0, -6.0, -30.0])
def test_layer_noise_level_matches_target(sr, pink_mono, layer_db):
    y = layer_noise(pink_mono, sr, layer_db=layer_db)
    bed = y - pink_mono
    expected = loudness.integrated_lufs(pink_mono, sr) + layer_db
    assert loudness.integrated_lufs(bed, sr) == pytest.approx(expected, abs=0.2)


def test_layer_noise_stereo_bed_identical_and_level(sr, pink_stereo):
    y = layer_noise(pink_stereo, sr, layer_db=-15.0)
    assert y.shape == pink_stereo.shape
    bed = y - pink_stereo
    np.testing.assert_allclose(bed[:, 0], bed[:, 1], rtol=0, atol=1e-15)
    expected = loudness.integrated_lufs(pink_stereo, sr) - 15.0
    assert loudness.integrated_lufs(bed, sr) == pytest.approx(expected, abs=0.2)


def test_layer_noise_music_untouched(sr, chord_c):
    # longer chord so the loudness measurement and bed are well defined
    x = np.tile(chord_c, 2)
    y = layer_noise(x, sr, layer_db=-20.0)
    bed = y - x
    np.testing.assert_allclose(y - bed, x, atol=1e-15)
    # the music's own spectrum lines are not modulated: at 392 Hz the bed is ~-20 dB down
    # (spread over the band), while the chord's line amplitude is unchanged
    assert _tone_amplitude(y - bed, sr, 392.0) == pytest.approx(_tone_amplitude(x, sr, 392.0))


def test_layer_noise_bed_band_limited(sr, pink_mono):
    bed = layer_noise(pink_mono, sr, band=(300.0, 2000.0)) - pink_mono
    f, p = signal.welch(bed, sr, nperseg=4096)
    in_band = 10 * np.log10(p[(f > 300) & (f < 2000)].mean())
    below = 10 * np.log10(p[(f > 0) & (f < 100)].mean())
    above = 10 * np.log10(p[f > 5000].mean())
    # observed: in-band ~-73 dB, below 100 Hz ~-124 dB, above 5 kHz ~-193 dB
    assert below < in_band - 40
    assert above < in_band - 40


@pytest.mark.parametrize("layer_db", [-25.0, -10.0])
def test_layer_noise_bed_fully_modulated(sr, pink_mono, tone_1k, layer_db):
    # the bed's envelope is sine AM at depth 1 -> mod index d/(2-d) = 1.0,
    # whatever the music or the layer level
    for x in (pink_mono, np.tile(tone_1k, 4)):
        bed = layer_noise(x, sr, layer_db=layer_db) - x
        assert _env_mod_index(bed, sr, 40.0) == pytest.approx(1.0, abs=0.1)
        # phase-folded envelope: near zero at the dip, max at the period start
        env = np.abs(signal.hilbert(bed))
        folded = env[: len(env) // 400 * 400].reshape(-1, 400).mean(axis=0)
        assert folded[200] < 0.05 * folded.max()
        shape = gain_envelope(400, sr, 1.0)
        assert np.corrcoef(folded, shape)[0, 1] > 0.99


def test_layer_noise_other_freq(sr, pink_mono):
    bed = layer_noise(pink_mono, sr, freq=37.0) - pink_mono
    assert _env_mod_index(bed, sr, 37.0) == pytest.approx(1.0, abs=0.1)
    assert _env_mod_index(bed, sr, 40.0) < 0.05


def test_layer_noise_deterministic_seed(sr, pink_mono):
    a = layer_noise(pink_mono, sr, seed=5)
    b = layer_noise(pink_mono, sr, seed=5)
    c = layer_noise(pink_mono, sr, seed=6)
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)


def test_layer_noise_n1_shape(sr, pink_mono):
    y = layer_noise(pink_mono[:, None], sr)
    assert y.shape == (len(pink_mono), 1)
    np.testing.assert_allclose(y[:, 0], layer_noise(pink_mono, sr), atol=1e-15)


def test_layer_noise_silent_or_short_input_raises(sr):
    with pytest.raises(ValueError, match="no measurable loudness"):
        layer_noise(np.zeros(sr), sr)
    with pytest.raises(ValueError, match="too short"):
        layer_noise(signals.pink_noise(int(0.2 * sr), sr), sr)
    with pytest.raises(ValueError):
        layer_noise(signals.pink_noise(sr, sr), sr, layer_db=float("inf"))


# --------------------------------------------------------------------- dynamic_depth


def _quiet_loud(sr: int) -> np.ndarray:
    x = signals.pink_noise(8 * sr, sr, seed=2, rms=0.1)
    x[: 4 * sr] *= 0.1  # first half 20 dB quieter
    return x


def test_dynamic_depth_quiet_vs_loud(sr):
    x = _quiet_loud(sr)
    d = dynamic_depth(x, sr, 0.2, 0.9)
    assert d.shape == (len(x),)
    assert d.min() >= 0.2 and d.max() <= 0.9
    quiet = d[sr : 3 * sr].mean()
    loud = d[5 * sr : 7 * sr].mean()
    assert quiet == pytest.approx(0.2, abs=0.02)
    assert loud == pytest.approx(0.9, abs=0.02)
    assert loud - quiet > 0.6


def test_dynamic_depth_stereo_and_bounds(sr, pink_stereo):
    d = dynamic_depth(pink_stereo, sr, 0.1, 0.6, window_s=0.1, smooth_s=0.0)
    assert d.shape == (len(pink_stereo),)
    assert np.all(np.isfinite(d))
    assert d.min() >= 0.1 and d.max() <= 0.6


@pytest.mark.parametrize("x_kind", ["constant", "silence", "dc"])
def test_dynamic_depth_constant_level_and_silence(sr, x_kind):
    n = 3 * sr
    if x_kind == "constant":
        x = signals.tone(440.0, 3.0, sr, amp=0.3)
    elif x_kind == "silence":
        x = np.zeros(n)
    else:
        x = np.full((n, 2), 0.25)
    with np.errstate(all="raise"):
        d = dynamic_depth(x, sr, 0.3, 0.7)
    assert d.shape == (n,)
    assert np.all(np.isfinite(d))
    # no level variation -> depth_max everywhere (documented behaviour)
    np.testing.assert_allclose(d, 0.7, atol=1e-3)


def test_dynamic_depth_equal_bounds_and_empty(sr, pink_mono):
    d = dynamic_depth(pink_mono, sr, 0.4, 0.4)
    assert np.all(d == 0.4)
    assert dynamic_depth(np.zeros(0), sr, 0.1, 0.5).shape == (0,)


def test_dynamic_depth_plugs_into_modulate(sr):
    x = _quiet_loud(sr)
    xs = np.column_stack([x, x])
    d = dynamic_depth(xs, sr, 0.2, 1.0)
    y = modulate_full(xs, sr, d)
    assert y.shape == xs.shape
    np.testing.assert_allclose(y, xs * gain_envelope(len(x), sr, d)[:, None])
    # the loud half ends up much more strongly modulated than the quiet half
    quiet_idx = _env_mod_index(y[: 4 * sr, 0], sr, 40.0, BROAD)
    loud_idx = _env_mod_index(y[4 * sr :, 0], sr, 40.0, BROAD)
    assert loud_idx > 0.8 and quiet_idx < 0.3
    yb = modulate_band(xs, sr, d)
    assert yb.shape == xs.shape


@pytest.mark.parametrize(
    "args,kwargs",
    [
        ((-0.1, 0.5), {}),
        ((0.2, 1.1), {}),
        ((0.8, 0.2), {}),
        ((0.2, 0.8), {"window_s": 0.0}),
        ((0.2, 0.8), {"smooth_s": -1.0}),
    ],
)
def test_dynamic_depth_invalid_params(sr, pink_mono, args, kwargs):
    with pytest.raises(ValueError):
        dynamic_depth(pink_mono, sr, *args, **kwargs)
