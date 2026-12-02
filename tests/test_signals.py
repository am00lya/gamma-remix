import numpy as np
import pytest
from scipy import signal as sps

from gamma40 import signals


def test_pink_noise_rms_and_zero_mean(sr):
    x = signals.pink_noise(sr * 4, sr, seed=3, rms=0.25)
    assert x.shape == (sr * 4,)
    assert x.dtype == np.float64
    assert np.sqrt(np.mean(x**2)) == pytest.approx(0.25, rel=1e-12)
    assert abs(x.mean()) < 1e-15


def test_pink_noise_stereo_shape_rms_and_independence(sr):
    x = signals.pink_noise(sr * 4, sr, seed=3, channels=2, rms=0.05)
    assert x.shape == (sr * 4, 2)
    np.testing.assert_allclose(np.sqrt(np.mean(x**2, axis=0)), 0.05, rtol=1e-12)
    np.testing.assert_allclose(x.mean(axis=0), 0.0, atol=1e-15)
    assert abs(np.corrcoef(x[:, 0], x[:, 1])[0, 1]) < 0.1


def test_pink_noise_deterministic_and_seed_dependent(sr):
    a = signals.pink_noise(sr, sr, seed=7)
    b = signals.pink_noise(sr, sr, seed=7)
    c = signals.pink_noise(sr, sr, seed=8)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_pink_noise_minus_3db_per_octave(sr):
    x = signals.pink_noise(sr * 16, sr, seed=0)
    f, p = sps.welch(x, fs=sr, nperseg=4096)
    band = (f >= 100) & (f <= 6000)
    slope_per_decade = np.polyfit(np.log10(f[band]), 10 * np.log10(p[band]), 1)[0]
    slope_per_octave = slope_per_decade * np.log10(2)
    assert slope_per_octave == pytest.approx(-3.01, abs=0.3)


def test_pink_noise_edge_cases(sr):
    assert signals.pink_noise(0, sr).shape == (0,)
    assert signals.pink_noise(0, sr, channels=3).shape == (0, 3)
    with pytest.raises(ValueError):
        signals.pink_noise(10, sr, channels=0)
    with pytest.raises(ValueError):
        signals.pink_noise(-1, sr)


def test_tone_amplitude_frequency_and_length(sr):
    x = signals.tone(1000.0, 0.5, sr, amp=0.3)
    assert x.shape == (sr // 2,)
    assert x[0] == 0.0
    assert np.max(np.abs(x)) == pytest.approx(0.3, rel=1e-6)
    spectrum = np.abs(np.fft.rfft(x))
    assert np.fft.rfftfreq(len(x), 1 / sr)[np.argmax(spectrum)] == pytest.approx(1000.0)


def test_chord_peak_normalised_and_contains_all_partials(sr):
    freqs = [220.0, 330.0, 440.0]
    x = signals.chord(freqs, 1.0, sr, amp=0.5)
    assert x.shape == (sr,)
    assert np.max(np.abs(x)) == pytest.approx(0.5, rel=1e-12)
    spectrum = np.abs(np.fft.rfft(x))
    f = np.fft.rfftfreq(len(x), 1 / sr)
    peaks = sorted(f[np.argsort(spectrum)[-3:]])
    assert peaks == pytest.approx(freqs)
    with pytest.raises(ValueError):
        signals.chord([], 1.0, sr)


def test_fixtures_shapes(pink_mono, pink_stereo, tone_1k, chord_c, sr):
    assert pink_mono.ndim == 1 and pink_mono.shape[0] == 8 * sr
    assert pink_stereo.shape == (8 * sr, 2)
    assert tone_1k.shape == chord_c.shape == (2 * sr,)
