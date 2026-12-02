"""Tests for gamma40.stems.

Most tests replace the torch/demucs backend (``_load_model`` / ``_run_model``) with a fake
that splits the mix into four known fractions, so they run without demucs installed. The
test marked ``demucs`` runs the real htdemucs model and is skipped when demucs is absent.
"""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from gamma40 import filters, signals, stems

FAKE_SR = 44100
# Deliberately not STEM_NAMES order (this is htdemucs's order), to check mapping by name.
FAKE_SOURCES = ["drums", "bass", "other", "vocals"]
FAKE_SHARE = {"drums": 0.1, "bass": 0.2, "other": 0.3, "vocals": 0.4}


@pytest.fixture(autouse=True)
def _empty_cache():
    stems._MODEL_CACHE.clear()
    yield
    stems._MODEL_CACHE.clear()


@pytest.fixture
def fake_backend(monkeypatch):
    """Fake 44.1 kHz stereo model: each source is a fixed fraction of the mix."""
    loads = []

    def load(model, device):
        loads.append((model, device))
        return SimpleNamespace(samplerate=FAKE_SR, audio_channels=2, sources=FAKE_SOURCES)

    def run(net, wav, device):
        assert wav.ndim == 2 and wav.shape[0] == net.audio_channels
        return {name: FAKE_SHARE[name] * wav for name in net.sources}

    monkeypatch.setattr(stems, "_load_model", load)
    monkeypatch.setattr(stems, "_run_model", run)
    return loads


def _music(n: int, sr: int, channels: int) -> np.ndarray:
    """Chord plus pink noise, independent noise per channel when stereo."""
    duration = n / sr
    base = signals.chord([110.0, 220.0, 329.63, 440.0], duration, sr, amp=0.3)
    noise = signals.pink_noise(n, sr, seed=3, channels=channels, rms=0.05)
    return noise + (base if channels == 1 else base[:, None]) + 0.01  # small DC offset too


def test_import_and_missing_demucs_raises(monkeypatch):
    # Simulate demucs/torch being absent even in an env that has them.
    for mod in ("demucs", "demucs.pretrained", "demucs.apply", "torch"):
        monkeypatch.setitem(sys.modules, mod, None)
    x = np.zeros(1000)
    with pytest.raises(stems.StemsUnavailableError, match=r'pip install "gamma40\[stems\]"'):
        stems.separate(x, 16000)
    assert stems.STEM_NAMES == ("vocals", "drums", "bass", "other")


@pytest.mark.parametrize("shape", ["mono", "mono2d", "stereo"])
def test_shapes_names_dtype(fake_backend, shape):
    sr = FAKE_SR
    n = sr // 2 + 7
    channels = 2 if shape == "stereo" else 1
    x = _music(n, sr, channels)
    if shape == "mono2d":
        x = x[:, None]
    x_before = x.copy()
    out = stems.separate(x, sr)
    assert tuple(out) == stems.STEM_NAMES
    for name, s in out.items():
        assert s.shape == x.shape
        assert s.dtype == np.float64
    np.testing.assert_array_equal(x, x_before)  # input not mutated


@pytest.mark.parametrize("channels", [1, 2])
def test_sum_exact_at_model_rate(fake_backend, channels):
    sr = FAKE_SR
    x = _music(sr, sr, channels)
    out = stems.separate(x, sr)
    total = sum(out.values())
    assert np.max(np.abs(total - x)) < 1e-12
    # Each stem is its own share (mapping by name, not position). The DC offset is spread
    # equally over the four stems, so compare after removing it.
    dc = np.mean(x, axis=0)
    for name, s in out.items():
        np.testing.assert_allclose(s - dc / 4, FAKE_SHARE[name] * (x - dc), atol=1e-12)


# Resampling to 44.1 kHz and back is not an exact round trip: content above the lower of
# the two Nyquist frequencies is removed and the anti-aliasing filter's transition band
# attenuates content just below it. The test signal is therefore low-passed at 6 kHz.
# Measured max interior error is ~3e-4 (16 kHz) and ~2e-4 (48 kHz) for a peak of ~0.45;
# the bound is 1e-3. 50 ms at each end is excluded for filter edge effects.
RESAMPLE_ATOL = 1e-3


@pytest.mark.parametrize("sr", [16000, 48000])
@pytest.mark.parametrize("channels", [1, 2])
def test_sum_after_resampling_round_trip(fake_backend, sr, channels):
    n = 2 * sr + 3
    x = filters.lowpass(_music(n, sr, channels), sr, 6000.0)
    out = stems.separate(x, sr)
    for s in out.values():
        assert s.shape == x.shape
    total = sum(out.values())
    edge = int(0.05 * sr)
    err = np.max(np.abs(total[edge:-edge] - x[edge:-edge]))
    assert err < RESAMPLE_ATOL


def test_model_cache_hit(fake_backend):
    x = _music(4410, FAKE_SR, 2)
    stems.separate(x, FAKE_SR)
    stems.separate(x, FAKE_SR)
    assert fake_backend == [("htdemucs", "cpu")]
    stems.separate(x, FAKE_SR, device="mps")  # different key loads again
    assert fake_backend == [("htdemucs", "cpu"), ("htdemucs", "mps")]


def test_rejects_unsupported_channel_count(fake_backend):
    x = np.zeros((1000, 3))
    with pytest.raises(ValueError, match="3 channels"):
        stems.separate(x, FAKE_SR)


@pytest.mark.demucs
def test_real_demucs_separation():
    pytest.importorskip("demucs")
    sr = 44100
    n = 10 * sr
    x = _music(n, sr, 2)
    t0 = time.perf_counter()
    out = stems.separate(x, sr)
    elapsed = time.perf_counter() - t0
    assert tuple(out) == stems.STEM_NAMES
    for s in out.values():
        assert s.shape == x.shape and s.dtype == np.float64
        assert np.all(np.isfinite(s))
    residual = sum(out.values()) - x
    resid_db = 10 * np.log10(np.mean(residual**2) / np.mean(x**2))
    print(f"\nreal htdemucs: 10 s stereo in {elapsed:.1f} s, stem-sum residual {resid_db:.1f} dB")
    assert resid_db < -20.0
