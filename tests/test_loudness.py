import numpy as np
import pytest
from scipy import signal as sps

from gamma40 import loudness, signals
from gamma40.loudness import (
    LoudnessInfo,
    integrated_lufs,
    match_loudness,
    protect_peak,
    true_peak_dbfs,
)

SR_REF = 48000  # BS.1770 reference rate for the -3.01 LUFS check


def _db(v):
    return 20 * np.log10(v)


def test_bs1770_reference_sine():
    # BS.1770: a 0 dBFS-peak 1 kHz sine in ONE channel (L, C or R) reads -3.01 LUFS.
    # The same sine on both channels of a stereo pair sums their powers: +3.01 dB -> ~0 LUFS.
    x = signals.tone(1000.0, 2.0, SR_REF, amp=1.0)
    assert integrated_lufs(x, SR_REF) == pytest.approx(-3.01, abs=0.05)
    left_only = np.column_stack([x, np.zeros_like(x)])
    assert integrated_lufs(left_only, SR_REF) == pytest.approx(-3.01, abs=0.05)
    both = np.column_stack([x, x])
    assert integrated_lufs(both, SR_REF) == pytest.approx(0.0, abs=0.05)


@pytest.mark.parametrize("shift_db", [-12.0, -3.0, 6.0])
def test_lufs_shifts_with_gain(pink_stereo, sr, shift_db):
    base = integrated_lufs(pink_stereo, sr)
    shifted = integrated_lufs(pink_stereo * 10 ** (shift_db / 20), sr)
    assert shifted - base == pytest.approx(shift_db, abs=1e-6)


def test_lufs_shapes_agree(pink_mono, sr):
    assert integrated_lufs(pink_mono, sr) == pytest.approx(integrated_lufs(pink_mono[:, None], sr))


def test_lufs_silence_and_too_short(sr):
    assert integrated_lufs(np.zeros(sr), sr) == float("-inf")
    with pytest.raises(ValueError, match="too short"):
        integrated_lufs(np.zeros(int(0.3 * sr)), sr)
    with pytest.raises(ValueError, match="too short"):
        integrated_lufs(np.zeros(0), sr)


def test_lufs_more_than_five_channels_is_clear(sr):
    x = signals.pink_noise(sr, sr, channels=6)
    with pytest.raises(ValueError, match=r"loudness measurement .* at most 5 channels; got 6"):
        integrated_lufs(x, sr)
    with pytest.raises(ValueError, match="got 6"):
        match_loudness(x, sr, -14.0)
    assert np.isfinite(integrated_lufs(x[:, :5], sr))


def test_true_peak_catches_inter_sample_peak(sr):
    # fs/4 sine at 45 deg phase: every sample sits at +-0.7071 of the true peak.
    n = sr
    x = np.sin(2 * np.pi * 0.25 * np.arange(n) + np.pi / 4)
    x *= sps.windows.tukey(n, 0.1)  # soft edges, so only the steady-state peak matters
    assert np.max(np.abs(x)) == pytest.approx(np.sqrt(0.5), rel=1e-6)
    assert _db(np.max(np.abs(x))) == pytest.approx(-3.01, abs=0.01)
    assert true_peak_dbfs(x, sr) == pytest.approx(0.0, abs=0.1)


def test_true_peak_stereo_takes_loudest_channel(sr):
    a = signals.tone(440.0, 0.5, sr, amp=0.25)
    b = signals.tone(440.0, 0.5, sr, amp=0.5)
    assert true_peak_dbfs(np.column_stack([a, b]), sr) == pytest.approx(_db(0.5), abs=0.05)


def test_true_peak_never_below_sample_peak_and_silence(sr):
    x = np.zeros(1000)
    x[500] = 0.8  # single impulse
    assert true_peak_dbfs(x, sr) >= _db(0.8) - 1e-12
    assert true_peak_dbfs(np.zeros(100), sr) == float("-inf")
    assert true_peak_dbfs(np.zeros(0), sr) == float("-inf")


@pytest.mark.parametrize("hot", [False, True])
def test_true_peak_chunking_matches_whole_signal(monkeypatch, pink_stereo, sr, hot):
    x = np.clip(pink_stereo * 20, -1, 1) if hot else pink_stereo
    monkeypatch.setattr(loudness, "_TP_CHUNK", len(x))  # one chunk: whole signal at once
    whole = true_peak_dbfs(x, sr)
    monkeypatch.setattr(loudness, "_TP_CHUNK", 1000)  # many chunk boundaries
    # Chunks differ only in which sinc tails beyond +-_TP_CONTEXT samples are dropped.
    assert true_peak_dbfs(x, sr) == pytest.approx(whole, abs=0.01)


def _ideal_peak_db(x: np.ndarray, os: int = 16) -> float:
    """Independent reference: direct sinc interpolation, x(t) = sum_k x[k] sinc(t - k).

    Evaluated at t = j + r/os for every sample j, with zeros outside the signal. For
    t = j + d, sin(pi (t - k)) = (-1)^(j - k) sin(pi d), so each fractional offset d is one
    time-domain convolution with (-1)^m / (m + d). No FFT and no code from gamma40.
    """
    x = x if x.ndim == 2 else x[:, None]
    n = x.shape[0]
    m = np.arange(-(n - 1), n)
    sign = np.where(m % 2 == 0, 1.0, -1.0)
    peak = np.max(np.abs(x))
    for r in range(1, os):
        d = r / os
        kernel = sign / (m + d) * np.sin(np.pi * d) / np.pi
        for ch in range(x.shape[1]):
            y = np.convolve(x[:, ch], kernel)[n - 1 : 2 * n - 1]
            peak = max(peak, np.max(np.abs(y)))
    return _db(peak)


def _hot_noise(kind: str, sr: int) -> np.ndarray:
    """3000 samples of stereo pink noise driven hard into clipping or tanh saturation."""
    p = signals.pink_noise(3000, sr, seed=6, channels=2, rms=0.1)
    if kind == "clipped":
        return np.clip(p * 20, -1, 1)
    t = np.tanh(15 * p)
    return t / np.max(np.abs(t))


@pytest.mark.parametrize("chunk", [None, 1000])
@pytest.mark.parametrize("kind", ["clipped", "tanh"])
@pytest.mark.parametrize("rate", [44100, 48000])
def test_true_peak_matches_ideal_reconstruction_on_hot_noise(monkeypatch, rate, kind, chunk):
    if chunk is not None:
        monkeypatch.setattr(loudness, "_TP_CHUNK", chunk)
    x = _hot_noise(kind, rate)
    reference = _ideal_peak_db(x)
    assert reference > 3.0  # sanity: these signals have large inter-sample overs
    ours = true_peak_dbfs(x, rate)
    assert ours >= reference - 0.1
    assert ours <= reference + 0.3


@pytest.mark.parametrize("kind", ["clipped", "tanh"])
@pytest.mark.parametrize("rate", [44100, 48000])
def test_protect_peak_meets_ceiling_by_independent_reference(rate, kind):
    y, gain_db = protect_peak(_hot_noise(kind, rate), rate, ceiling_dbtp=-1.0)
    assert gain_db < -4.0
    assert _ideal_peak_db(y) <= -1.0 + 0.1


def test_true_peak_near_nyquist_tones(sr):
    # Worst case for a fixed oversampling grid: tones just below Nyquist, various phases.
    n = 2000
    for f in (0.45 * sr, 0.49 * sr):
        for phase in (0.0, 0.3, 1.1):
            x = 0.5 * np.sin(2 * np.pi * f * np.arange(n) / sr + phase) * np.hanning(n)
            assert true_peak_dbfs(x, sr) == pytest.approx(_ideal_peak_db(x), abs=0.05)


def test_protect_peak_scales_by_one_scalar(sr):
    x = signals.chord([300.0, 500.0, 700.0], 1.0, sr, amp=0.99)
    x_before = x.copy()
    y, gain_db = protect_peak(x, sr, ceiling_dbtp=-6.0)
    assert gain_db < 0
    np.testing.assert_allclose(y, x * 10 ** (gain_db / 20), rtol=1e-12, atol=0)
    assert true_peak_dbfs(y, sr) <= -6.0
    assert true_peak_dbfs(y, sr) == pytest.approx(-6.0, abs=1e-6)
    np.testing.assert_array_equal(x, x_before)


def test_protect_peak_noop_under_ceiling(pink_stereo, sr):
    y, gain_db = protect_peak(pink_stereo, sr, ceiling_dbtp=-1.0)
    assert gain_db == 0.0
    np.testing.assert_array_equal(y, pink_stereo)
    assert y is not pink_stereo


def test_protect_peak_never_raises_level(sr):
    quiet = signals.tone(440.0, 0.5, sr, amp=0.01)
    y, gain_db = protect_peak(quiet, sr, ceiling_dbtp=-1.0)
    assert gain_db == 0.0
    np.testing.assert_array_equal(y, quiet)


def test_match_loudness_hits_target_with_headroom(pink_stereo, sr):
    target = integrated_lufs(pink_stereo, sr) - 6.0
    y, info = match_loudness(pink_stereo, sr, target)
    assert isinstance(info, LoudnessInfo)
    assert y.shape == pink_stereo.shape
    assert integrated_lufs(y, sr) == pytest.approx(target, abs=0.1)
    assert info.output_lufs == pytest.approx(target, abs=0.1)
    assert info.peak_gain_db == 0.0
    assert info.makeup_gain_db == pytest.approx(-6.0, abs=1e-6)
    assert info.total_gain_db == pytest.approx(info.makeup_gain_db)


def test_match_loudness_without_headroom_respects_ceiling_without_clipping(pink_mono, sr):
    target = -5.0  # far louder than RMS-0.1 pink noise can get under a -1 dBTP ceiling
    y, info = match_loudness(pink_mono, sr, target, ceiling_dbtp=-1.0)

    assert true_peak_dbfs(y, sr) <= -1.0
    assert info.output_true_peak_dbfs <= -1.0
    # Not clipped: the output is one exact scalar multiple of the input.
    k = 10 ** (info.total_gain_db / 20)
    np.testing.assert_allclose(y, pink_mono * k, rtol=1e-12, atol=0)
    ratio = y[np.abs(pink_mono) > 1e-3] / pink_mono[np.abs(pink_mono) > 1e-3]
    assert np.ptp(ratio) < 1e-12 * np.abs(ratio).max()
    # Honest reporting of the shortfall.
    assert info.peak_gain_db < 0
    assert info.total_gain_db == pytest.approx(info.makeup_gain_db + info.peak_gain_db)
    assert info.output_lufs < target - 0.5
    assert info.output_lufs == pytest.approx(integrated_lufs(y, sr), abs=1e-9)
    assert info.output_lufs == pytest.approx(info.input_lufs + info.total_gain_db, abs=0.05)


def test_match_loudness_silence_gets_zero_makeup(sr):
    y, info = match_loudness(np.zeros((sr, 2)), sr, -14.0)
    assert info.input_lufs == float("-inf")
    assert info.makeup_gain_db == 0.0 and info.peak_gain_db == 0.0
    assert info.output_lufs == float("-inf")
    np.testing.assert_array_equal(y, 0.0)


def test_match_loudness_too_short_raises(sr):
    with pytest.raises(ValueError, match="too short"):
        match_loudness(np.full(100, 0.1), sr, -14.0)


def test_integer_input_accepted(sr):
    x = (signals.tone(1000.0, 1.0, sr, amp=0.5) * 100).astype(np.int32)
    assert np.isfinite(integrated_lufs(x, sr))
    assert np.isfinite(true_peak_dbfs(x, sr))
