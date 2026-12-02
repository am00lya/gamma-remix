"""Phase 1 acceptance criteria, exercised end to end through the pipeline and the CLI.

The verifier's absolute thresholds (pink noise at depth 0.5 above 20 dB, the 37 Hz sham) are
tested in tests/test_verify.py and are deliberately not repeated here.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from gamma40 import audio_io, cli, filters, loudness, pipeline, signals

SR = 16000


def _pink(seconds: float, channels: int = 1, seed: int = 0) -> np.ndarray:
    return signals.pink_noise(int(seconds * SR), SR, seed=seed, channels=channels, rms=0.1)


# 1. Depth 0 returns the input within 1e-6 in full and band modes.
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("mode", ["full", "band"])
def test_depth_zero_is_identity(mode: str, channels: int) -> None:
    x = _pink(4.0, channels)
    y, info = pipeline.process(x, SR, mode=mode, depth=0.0, match_loudness=False)
    np.testing.assert_allclose(y, x, rtol=0, atol=1e-6)
    assert info["total_gain_db"] == 0.0


def test_depth_zero_is_identity_through_cli(tmp_path: Path) -> None:
    x = _pink(4.0, 2)
    audio_io.write_audio(tmp_path / "in.wav", x, SR, subtype="FLOAT")
    for mode in ("full", "band"):
        out = tmp_path / f"{mode}.wav"
        argv = ["modulate", str(tmp_path / "in.wav"), str(out), "--mode", mode, "--depth", "0",
                "--no-match-loudness", "--subtype", "FLOAT"]
        assert cli.main(argv) == 0
        y, sr = audio_io.read_audio(out)
        assert sr == SR
        np.testing.assert_allclose(y, x, rtol=0, atol=1e-6)


# 6. Band mode leaves the spectrum below 150 Hz and above 4 kHz within 0.5 dB.
def _outside_band_change_db(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    f, px = signal.welch(x, SR, nperseg=4096)
    _, py = signal.welch(y, SR, nperseg=4096)
    outside = ((f > 20) & (f < 150)) | ((f > 4000) & (f < 7500))
    return 10 * np.log10(py[outside] / px[outside])


def test_band_mode_outside_spectrum_unchanged_with_matching_off() -> None:
    """The criterion is about the modulation itself, so loudness matching is switched off.

    With matching on (the default), the whole file, out-of-band content included, is then
    scaled by the makeup gain; the next test checks that.
    """
    x = _pink(8.0)
    y, _ = pipeline.process(x, SR, mode="band", depth=1.0, band=(300.0, 2000.0),
                            match_loudness=False)
    assert np.max(np.abs(_outside_band_change_db(x, y))) < 0.5


def test_band_mode_outside_change_equals_makeup_gain_with_matching_on() -> None:
    x = _pink(8.0)
    y, info = pipeline.process(x, SR, mode="band", depth=1.0, band=(300.0, 2000.0))
    assert info["makeup_gain_db"] > 0.3  # the modulation removed energy; matching restores it
    change = _outside_band_change_db(x, y)
    np.testing.assert_allclose(change, info["total_gain_db"], atol=0.05)


# 7. With loudness matching on: output LUFS within 0.5 LU of input, true peak <= -1 dBFS.
@pytest.mark.parametrize("mode", ["full", "band", "layer"])
def test_loudness_matched_and_peak_limited(mode: str) -> None:
    x = _pink(6.0, 2, seed=3)
    for depth in (0.5, 1.0):
        y, info = pipeline.process(x, SR, mode=mode, depth=depth)
        assert abs(loudness.integrated_lufs(y, SR) - loudness.integrated_lufs(x, SR)) <= 0.5
        assert loudness.true_peak_dbfs(y, SR) <= -1.0 + 1e-6
        assert info["loudness_target_missed"] is False


def test_peak_limit_holds_without_headroom() -> None:
    x = np.stack([signals.chord([220.0, 330.0, 440.0], 4.0, SR, amp=0.999)] * 2, axis=1)
    y, info = pipeline.process(x, SR, mode="full", depth=0.75)
    assert loudness.true_peak_dbfs(y, SR) <= -1.0 + 1e-6
    assert np.max(np.abs(y)) < 1.0
    assert info["loudness_target_missed"] is True


# 8. Stereo in -> stereo out, identical modulation phase on both channels.
def test_stereo_identical_modulation_phase(tmp_path: Path) -> None:
    x = _pink(4.0, 2, seed=5)  # independent noise on each channel
    audio_io.write_audio(tmp_path / "in.wav", x, SR, subtype="FLOAT")
    out = tmp_path / "out.wav"
    assert cli.main(["modulate", str(tmp_path / "in.wav"), str(out), "--mode", "full",
                     "--depth", "0.8", "--subtype", "FLOAT"]) == 0
    y, sr = audio_io.read_audio(out)
    assert sr == SR and y.shape == x.shape
    ok = np.all(np.abs(x) > 1e-3, axis=1)
    g = y[ok] / x[ok]
    np.testing.assert_allclose(g[:, 0], g[:, 1], rtol=1e-5)


def test_layer_bed_identical_on_both_channels() -> None:
    x = _pink(4.0, 2, seed=6)
    y, _ = pipeline.process(x, SR, mode="layer", layer_db=-12, match_loudness=False)
    bed = y - x
    np.testing.assert_allclose(bed[:, 0], bed[:, 1], atol=1e-12)


# 9. Stems mode at depth 0 reproduces the stem sum.
def test_stems_depth_zero_reproduces_stem_sum() -> None:
    x = _pink(4.0, 2)
    parts = {name: filters.bandpass(x, SR, lo, hi) for name, (lo, hi) in
             {"bass": (30, 200), "drums": (200, 800), "vocals": (800, 3000),
              "other": (3000, 7000)}.items()}
    y, _ = pipeline.process(x, SR, mode="stems", depth=0.0, stems="other,bass",
                            separator=lambda _x, _sr: parts, match_loudness=False)
    np.testing.assert_allclose(y, sum(parts.values()), rtol=0, atol=1e-12)


# 4. snr_db increases monotonically with depth across a sweep.
@pytest.mark.parametrize("mode, extra", [("full", []), ("band", ["--verify-band", "300", "2000"])])
def test_sweep_snr_increases_with_depth(tmp_path: Path, mode: str, extra: list[str]) -> None:
    src = tmp_path / "noise.wav"
    audio_io.write_audio(src, _pink(24.0, seed=11), SR)
    outdir = tmp_path / "sweep"
    argv = ["sweep", str(src), str(outdir), "--mode", mode, "--depths", "0.1,0.25,0.5,0.75,1.0",
            *extra]
    assert cli.main(argv) == 0
    with open(outdir / "sweep.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    depths = [float(r["depth"]) for r in rows]
    snr = [float(r["snr_db"]) for r in rows]
    assert depths == sorted(depths)
    assert all(b > a for a, b in zip(snr, snr[1:])), snr
