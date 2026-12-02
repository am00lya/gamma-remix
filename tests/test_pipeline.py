"""Tests for gamma40.pipeline.process."""

from __future__ import annotations

import json

import numpy as np
import pytest

from gamma40 import filters, loudness, modulate, pipeline, signals, stems

SR = 16000


def _pink(seconds: float = 4.0, channels: int = 1, seed: int = 0, rms: float = 0.1) -> np.ndarray:
    return signals.pink_noise(int(seconds * SR), SR, seed=seed, channels=channels, rms=rms)


def _fake_stems(x: np.ndarray) -> dict[str, np.ndarray]:
    """Four distinct noise 'stems' shaped like x whose sum is NOT x."""
    channels = 1 if x.ndim == 1 else x.shape[1]
    out = {}
    for i, name in enumerate(stems.STEM_NAMES):
        s = signals.pink_noise(x.shape[0], SR, seed=100 + i, channels=channels, rms=0.03)
        out[name] = s
    return out


class CountingSeparator:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, x: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        self.calls += 1
        return _fake_stems(x)


def _raising_separator(x: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    raise AssertionError("separator must not be called")


MODES = ("full", "band", "stems", "layer")


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("mode", MODES)
def test_every_mode_mono_and_stereo(mode: str, channels: int) -> None:
    x = _pink(channels=channels)
    x_before = x.copy()
    y, info = pipeline.process(x, SR, mode=mode, depth=0.5, separator=CountingSeparator())
    assert y.shape == x.shape
    assert np.array_equal(x, x_before)  # input not mutated
    assert np.all(np.isfinite(y))
    assert info["mode"] == mode
    assert info["channels"] == channels
    assert info["sr"] == SR
    assert abs(info["output_lufs"] - info["input_lufs"]) < 0.5
    assert info["output_true_peak_dbfs"] <= -1.0 + 1e-6
    assert not np.allclose(y, x)


@pytest.mark.parametrize("mode", MODES)
def test_info_is_json_serialisable(mode: str) -> None:
    _, info = pipeline.process(_pink(channels=2), SR, mode=mode, separator=CountingSeparator())
    round_trip = json.loads(json.dumps(info, allow_nan=False))
    assert round_trip == info
    for key in ("input_lufs", "output_lufs", "makeup_gain_db", "peak_gain_db", "total_gain_db",
                "output_true_peak_dbfs", "loudness_target_missed"):
        assert key in info
    assert info["total_gain_db"] == pytest.approx(info["makeup_gain_db"] + info["peak_gain_db"])


def test_info_records_mode_parameters() -> None:
    x = _pink()
    _, info = pipeline.process(x, SR, mode="band", depth=0.3, band=(200, 3000), freq=37,
                               waveform="square", duty=0.4, ramp_ms=2.0)
    assert info["depth"] == 0.3 and info["freq"] == 37.0 and info["band"] == [200.0, 3000.0]
    assert info["waveform"] == "square" and info["duty"] == 0.4 and info["ramp_ms"] == 2.0
    _, info = pipeline.process(x, SR, mode="stems", stems="other,bass",
                               separator=CountingSeparator())
    assert info["stems"] == ["other", "bass"]
    _, info = pipeline.process(x, SR, mode="layer", depth=0.2, layer_db=-15)
    assert info["depth"] == 1.0 and info["layer_db"] == -15.0  # the bed is always depth 1


def test_layer_mode_ignores_depth() -> None:
    x = _pink()
    y1, _ = pipeline.process(x, SR, mode="layer", depth=0.1)
    y2, _ = pipeline.process(x, SR, mode="layer", depth=0.9)
    assert np.array_equal(y1, y2)


def test_stems_mode_uses_injected_separator_once() -> None:
    x = _pink(channels=2)
    sep = CountingSeparator()
    pipeline.process(x, SR, mode="stems", separator=sep)
    assert sep.calls == 1


def test_stems_mode_separated_path_skips_separator() -> None:
    x = _pink(channels=2)
    parts = _fake_stems(x)
    outs = [
        pipeline.process(x, SR, mode="stems", depth=d, separated=parts,
                         separator=_raising_separator, match_loudness=False)[0]
        for d in (0.25, 0.5, 1.0)
    ]
    expected = modulate.modulate_stems(parts, SR, 1.0, targets=("other",))
    np.testing.assert_allclose(outs[-1], expected, atol=1e-12)


@pytest.mark.parametrize("channels", [1, 2])
def test_stems_depth_zero_reproduces_stem_sum(channels: int) -> None:
    x = _pink(channels=channels)
    parts = _fake_stems(x)
    y, info = pipeline.process(x, SR, mode="stems", depth=0.0, stems=("other", "bass"),
                               separated=parts, match_loudness=False)
    np.testing.assert_allclose(y, sum(parts.values()), atol=1e-12)
    assert info["peak_gain_db"] == 0.0


def test_stems_mode_rejects_bad_stem_names_before_separating() -> None:
    x = _pink()
    with pytest.raises(ValueError, match="unknown stem"):
        pipeline.process(x, SR, mode="stems", stems=("guitar",), separator=_raising_separator)
    with pytest.raises(ValueError, match="at least one stem"):
        pipeline.process(x, SR, mode="stems", stems="", separator=_raising_separator)


def test_stems_mode_rejects_mismatched_separated_shape() -> None:
    x = _pink(channels=2)
    parts = _fake_stems(x[:, 0])
    with pytest.raises(ValueError, match="match the input shape"):
        pipeline.process(x, SR, mode="stems", separated=parts)


def test_invalid_parameters_raise_value_error() -> None:
    x = _pink()
    with pytest.raises(ValueError, match="mode must be one of"):
        pipeline.process(x, SR, mode="wobble")
    with pytest.raises(ValueError, match="depth"):
        pipeline.process(x, SR, depth=1.5)
    with pytest.raises(ValueError, match="depth_min"):
        pipeline.process(x, SR, depth=0.3, depth_min=0.6)
    with pytest.raises(ValueError, match="layer mode"):
        pipeline.process(x, SR, mode="layer", depth_min=0.2)
    with pytest.raises(ValueError, match="band edges"):
        pipeline.process(x, SR, mode="band", band=(3000, 200))
    with pytest.raises(ValueError, match="waveform"):
        pipeline.process(x, SR, waveform="triangle")
    with pytest.raises(ValueError, match="freq"):
        pipeline.process(x, SR, freq=SR)


@pytest.mark.parametrize("dtype", [np.int16, np.int32, np.uint8, np.bool_])
def test_integer_or_bool_audio_is_rejected(dtype) -> None:
    x = (np.ones(SR) * (1 if dtype is np.bool_ else 1000)).astype(dtype)
    with pytest.raises(ValueError, match=r"float audio scaled to \[-1, 1\]"):
        pipeline.process(x, SR)


def test_float32_audio_is_accepted() -> None:
    y, _ = pipeline.process(_pink().astype(np.float32), SR)
    assert y.dtype == np.float64


def test_too_short_input_raises_clear_error() -> None:
    with pytest.raises(ValueError, match="at least 0.4 s"):
        pipeline.process(np.zeros(int(0.3 * SR)), SR)


def test_silent_input() -> None:
    x = np.zeros((2 * SR, 2))
    y, info = pipeline.process(x, SR, mode="full")
    assert np.array_equal(y, x)
    assert info["input_lufs"] is None and info["output_lufs"] is None
    assert info["output_true_peak_dbfs"] is None
    assert info["loudness_target_missed"] is False
    json.dumps(info, allow_nan=False)
    with pytest.raises(ValueError, match="silent"):
        pipeline.process(x, SR, mode="layer")


def test_dynamic_depth_path() -> None:
    # Loud first half, quiet second half: the quiet half gets less depth.
    x = _pink(seconds=6.0)
    x[x.shape[0] // 2:] *= 0.05
    y, info = pipeline.process(x, SR, mode="full", depth=0.8, depth_min=0.1,
                               match_loudness=False)
    assert info["depth_min"] == 0.1 and info["depth"] == 0.8
    d = modulate.dynamic_depth(x, SR, 0.1, 0.8)
    expected = modulate.modulate_full(x, SR, d)
    np.testing.assert_allclose(y, expected, atol=1e-12)
    g = y / np.where(x == 0, 1.0, x)
    half = x.shape[0] // 2
    assert g[: half - SR].min() < 0.3  # loud part dips close to 1 - 0.8
    assert g[half + SR:].min() > 0.85  # quiet part dips only to about 1 - 0.1


def test_loudness_matched_with_headroom() -> None:
    x = _pink(seconds=6.0, channels=2)
    in_lufs = loudness.integrated_lufs(x, SR)
    for mode in MODES:
        for depth in (0.25, 1.0):
            y, info = pipeline.process(x, SR, mode=mode, depth=depth,
                                       separator=CountingSeparator())
            assert abs(loudness.integrated_lufs(y, SR) - in_lufs) < 0.5
            assert loudness.true_peak_dbfs(y, SR) <= -1.0 + 1e-6
            assert info["loudness_target_missed"] is False


def test_no_headroom_keeps_ceiling_and_reports_missed_target() -> None:
    # A chord peaking at almost full scale: after modulation, the make-up gain needed to
    # restore the loudness would push the true peak far above -1 dBTP.
    x = signals.chord([220.0, 277.18, 329.63], 4.0, SR, amp=0.999)
    y, info = pipeline.process(x, SR, mode="full", depth=1.0)
    assert loudness.true_peak_dbfs(y, SR) <= -1.0 + 1e-6
    assert np.max(np.abs(y)) < 1.0
    assert info["peak_gain_db"] < 0
    assert info["loudness_target_missed"] is True
    assert info["output_lufs"] < info["input_lufs"] - 1.0
    assert info["loudness_shortfall_db"] == pytest.approx(
        info["input_lufs"] - info["output_lufs"])
    # The output is still an exact scalar multiple of the modulated signal (no clipping).
    ref = modulate.modulate_full(x, SR, 1.0)
    scale = 10.0 ** (info["total_gain_db"] / 20.0)
    np.testing.assert_allclose(y, ref * scale, atol=1e-9)


def test_matching_off_only_applies_peak_protection() -> None:
    x = _pink()
    y, info = pipeline.process(x, SR, mode="band", depth=0.5, match_loudness=False)
    np.testing.assert_allclose(y, modulate.modulate_band(x, SR, 0.5), atol=1e-12)
    assert info["target_lufs"] is None and info["makeup_gain_db"] == 0.0
    assert info["loudness_target_missed"] is False


@pytest.mark.parametrize("match", [True, False])
@pytest.mark.parametrize("mode", ["full", "band", "stems", "layer"])
def test_output_never_louder_than_input(mode: str, match: bool) -> None:
    if mode == "layer" and not match:
        pytest.skip("layer mode adds a noise bed; only matching keeps it at the input level")
    x = _pink(seconds=4.0, channels=2, seed=7)
    parts = _fake_stems(x)
    # For stems, use stems that sum to x so 'input loudness' is meaningful with matching off.
    parts = {**parts, "other": x - sum(v for k, v in parts.items() if k != "other")}
    in_lufs = loudness.integrated_lufs(x, SR)
    for depth in (0.0, 0.25, 0.5, 0.75, 1.0):
        y, _ = pipeline.process(x, SR, mode=mode, depth=depth, match_loudness=match,
                                separated=parts)
        assert loudness.integrated_lufs(y, SR) <= in_lufs + 0.05


def test_stereo_channels_share_one_gain_curve() -> None:
    x = _pink(channels=2)
    y, _ = pipeline.process(x, SR, mode="band", depth=1.0, match_loudness=False)
    b = filters.bandpass(x, SR, 300.0, 2000.0)
    g_minus_1 = (y - x) / b
    mask = np.all(np.abs(b) > 1e-3, axis=1)
    np.testing.assert_allclose(g_minus_1[mask, 0], g_minus_1[mask, 1], atol=1e-6)
