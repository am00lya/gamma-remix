import numpy as np
import pytest

from gamma40 import filters, signals


def _ulp_bound(x: np.ndarray) -> float:
    return 2 * np.spacing(np.max(np.abs(x)))


@pytest.mark.parametrize("channels", [1, 2])
def test_split_band_reconstructs_input(sr, channels):
    x = signals.pink_noise(sr * 2, sr, seed=2, channels=channels)
    x_before = x.copy()
    band, rest = filters.split_band(x, sr, 300.0, 2000.0)
    assert band.shape == rest.shape == x.shape
    np.testing.assert_array_equal(rest, x - band)
    # Exact up to IEEE rounding of the subtraction/addition (see split_band docstring).
    assert np.max(np.abs(band + rest - x)) <= _ulp_bound(x)
    np.testing.assert_array_equal(x, x_before)  # input not mutated


def test_bandpass_passband_tone_unity_gain_zero_phase(sr):
    x = signals.tone(800.0, 1.0, sr, amp=0.5)
    y = filters.bandpass(x, sr, 300.0, 2000.0)
    mid = slice(sr // 4, 3 * sr // 4)  # ignore edge transients
    # Zero phase + unity gain: output is the input sample for sample.
    np.testing.assert_allclose(y[mid], x[mid], atol=0.01 * 0.5)
    # Phase of the 800 Hz component is unchanged (a causal filter would shift it by ~1 rad).
    probe = np.exp(-2j * np.pi * 800.0 * np.arange(sr) / sr)[mid]
    phase_shift = np.angle(np.sum(y[mid] * probe) / np.sum(x[mid] * probe))
    assert abs(phase_shift) < 1e-3


@pytest.mark.parametrize("freq", [50.0, 6000.0])
def test_bandpass_attenuates_out_of_band(sr, freq):
    x = signals.tone(freq, 1.0, sr, amp=0.5)
    y = filters.bandpass(x, sr, 300.0, 2000.0)
    mid = slice(sr // 4, 3 * sr // 4)
    ratio_db = 20 * np.log10(np.sqrt(np.mean(y[mid] ** 2)) / np.sqrt(np.mean(x[mid] ** 2)))
    assert ratio_db < -40


def test_stereo_is_filtered_along_axis0(sr):
    left = signals.tone(800.0, 1.0, sr)
    right = signals.tone(6000.0, 1.0, sr)
    x = np.column_stack([left, right])
    y = filters.bandpass(x, sr, 300.0, 2000.0)
    assert y.shape == x.shape
    np.testing.assert_allclose(y[:, 0], filters.bandpass(left, sr, 300.0, 2000.0), atol=1e-12)
    np.testing.assert_allclose(y[:, 1], filters.bandpass(right, sr, 300.0, 2000.0), atol=1e-12)


def test_n_by_1_shape_preserved(sr):
    x = signals.pink_noise(sr, sr)[:, None]
    assert filters.bandpass(x, sr, 300.0, 2000.0).shape == (sr, 1)
    assert filters.lowpass(x, sr, 150.0).shape == (sr, 1)


def test_integer_input_accepted(sr):
    x = (signals.tone(800.0, 0.5, sr) * 10000).astype(np.int16)
    y = filters.bandpass(x, sr, 300.0, 2000.0)
    assert y.dtype == np.float64 and y.shape == x.shape


def test_lowpass_passes_low_and_cuts_high(sr):
    low = signals.tone(20.0, 2.0, sr)
    high = signals.tone(1000.0, 2.0, sr)
    mid = slice(sr // 2, 3 * sr // 2)
    np.testing.assert_allclose(filters.lowpass(low, sr, 150.0)[mid], low[mid], atol=0.005)
    assert np.max(np.abs(filters.lowpass(high, sr, 150.0)[mid])) < 1e-4


@pytest.mark.parametrize(
    "low, high",
    [(0.0, 1000.0), (-10.0, 1000.0), (2000.0, 300.0), (300.0, 300.0), (300.0, 8000.0), (300.0, 9000.0)],
)
def test_bad_band_edges_raise(sr, low, high):
    with pytest.raises(ValueError, match="band edges"):
        filters.butter_bandpass_sos(low, high, sr)
    with pytest.raises(ValueError, match="band edges"):
        filters.bandpass(np.zeros(sr), sr, low, high)


@pytest.mark.parametrize("cutoff", [0.0, -5.0, 8000.0, 10000.0])
def test_bad_cutoff_raises(sr, cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        filters.lowpass(np.zeros(sr), sr, cutoff)
