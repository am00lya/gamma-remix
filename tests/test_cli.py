"""Tests for the gamma40 command line (gamma40.cli.main)."""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from gamma40 import audio_io, cli, pipeline, signals, stems

SR = 16000


def _write_pink(path: Path, seconds: float = 6.0, channels: int = 2, seed: int = 0,
                rms: float = 0.1) -> Path:
    x = signals.pink_noise(int(seconds * SR), SR, seed=seed, channels=channels, rms=rms)
    audio_io.write_audio(path, x, SR)
    return path


@pytest.fixture
def wav(tmp_path: Path) -> Path:
    return _write_pink(tmp_path / "in.wav")


def _run(capsys: pytest.CaptureFixture, *argv: str) -> tuple[int, str, str]:
    code = cli.main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def _assert_clean_error(code: int, out: str, err: str, *fragments: str) -> None:
    assert code != 0
    assert "Traceback" not in err and "Traceback" not in out
    lines = err.strip().splitlines()
    assert len(lines) == 1, err
    for frag in fragments:
        assert frag in lines[0]


# ----------------------------------------------------------------------------- modulate


def test_modulate_stereo_preserves_layout_and_writes_24_bit(capsys, wav, tmp_path) -> None:
    out = tmp_path / "out.wav"
    code, stdout, err = _run(capsys, "modulate", wav, out, "--mode", "band", "--depth", "0.5",
                             "--band", "300", "2000")
    assert code == 0, err
    info = sf.info(out)
    assert info.samplerate == SR and info.channels == 2 and info.subtype == "PCM_24"
    assert info.frames == 6 * SR
    for word in ("makeup", "peak trim", "total", "LUFS", "true peak"):
        assert word in stdout


def test_modulate_mono_stays_mono(capsys, tmp_path) -> None:
    src = _write_pink(tmp_path / "mono.wav", channels=1)
    out = tmp_path / "out.wav"
    code, _, err = _run(capsys, "modulate", src, out, "--mode", "full", "--depth", "0.5",
                        "--freq", "37")
    assert code == 0, err
    assert sf.info(out).channels == 1


def test_modulate_layer_and_subtype(capsys, wav, tmp_path) -> None:
    out = tmp_path / "layer.wav"
    code, stdout, err = _run(capsys, "modulate", wav, out, "--mode", "layer", "--layer-db", "-18",
                             "--subtype", "PCM_16")
    assert code == 0, err
    assert sf.info(out).subtype == "PCM_16"
    assert "layer mode" in stdout


def test_modulate_warns_when_loudness_target_missed(capsys, tmp_path) -> None:
    src = tmp_path / "loud.wav"
    audio_io.write_audio(src, signals.chord([220.0, 277.18, 329.63], 3.0, SR, amp=0.999), SR)
    code, stdout, err = _run(capsys, "modulate", src, tmp_path / "out.wav", "--depth", "1")
    assert code == 0
    assert "warning:" in err and "quieter than the input" in err
    assert "Traceback" not in err


def test_modulate_positive_peak_ceiling_that_would_clip_is_a_clean_error(capsys, tmp_path) -> None:
    src = tmp_path / "loud.wav"
    audio_io.write_audio(src, signals.chord([220.0, 277.18, 329.63], 3.0, SR, amp=0.999), SR)
    out = tmp_path / "out.wav"
    code, stdout, err = _run(capsys, "modulate", src, out, "--depth", "1", "--peak-ceiling", "3")
    _assert_clean_error(code, stdout, err, "--peak-ceiling", "clipping")
    assert not out.exists()


def test_modulate_reads_m4a_through_ffmpeg(capsys, ffmpeg, wav, tmp_path) -> None:
    m4a = tmp_path / "in.m4a"
    subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(wav), "-c:a", "aac",
                    "-b:a", "128k", str(m4a)], check=True)
    out = tmp_path / "out.wav"
    code, _, err = _run(capsys, "modulate", m4a, out, "--depth", "0.5")
    assert code == 0, err
    info = sf.info(out)
    assert info.channels == 2 and info.samplerate == SR


def test_stems_mode_without_demucs_is_a_clean_error(capsys, wav, tmp_path) -> None:
    if importlib.util.find_spec("demucs") is not None:
        pytest.skip("demucs is installed in this environment")
    code, out, err = _run(capsys, "modulate", wav, tmp_path / "o.wav", "--mode", "stems",
                          "--stems", "other,bass", "--depth", "0.7")
    _assert_clean_error(code, out, err, 'pip install "gamma40[stems]"')


def test_stems_mode_with_fake_separator(capsys, monkeypatch, wav, tmp_path) -> None:
    def fake_factory(args):
        def sep(x, sr):
            return {name: x / len(stems.STEM_NAMES) for name in stems.STEM_NAMES}
        return sep

    monkeypatch.setattr(cli, "_separator", fake_factory)
    out = tmp_path / "o.wav"
    code, stdout, err = _run(capsys, "modulate", wav, out, "--mode", "stems", "--stems",
                             "other,bass", "--depth", "0.7")
    assert code == 0, err
    assert "stems other,bass" in stdout


# ------------------------------------------------------------------------------- errors


@pytest.mark.parametrize(
    "argv, fragment",
    [
        (["modulate", "{missing}", "{out}"], "not found"),
        (["verify", "{missing}"], "not found"),
        (["compare", "{wav}", "{missing}"], "not found"),
        (["modulate", "{wav}", "{out}", "--depth", "1.5"], "--depth"),
        (["modulate", "{wav}", "{out}", "--mode", "nope"], "--mode"),
        (["modulate", "{wav}", "{out}", "--stems", "guitar"], "guitar"),
        (["modulate", "{wav}", "{out}", "--mode", "band", "--band", "3000", "200"], "band"),
        (["modulate", "{wav}", "{out}", "--depth", "0.3", "--depth-min", "0.6"], "depth_min"),
        (["modulate", "{wav}", "{out}", "--subtype", "PCM_99"], "--subtype"),
        (["modulate", "{wav}", "{tmp}/out.xyz"], "extension"),
        (["modulate", "{garbage}", "{out}"], "cannot read"),
        (["verify", "{wav}", "--freq", "200"], "--freq"),
        (["sweep", "{wav}", "{tmp}/sw", "--mode", "layer", "--depths", "0.5"], "--layer-dbs"),
        (["sweep", "{wav}", "{tmp}/sw", "--mode", "band", "--layer-dbs", "-20"], "--depths"),
        (["sweep", "{wav}", "{tmp}/sw", "--depths", "0.5,0.5"], "duplicates"),
    ],
)
def test_errors_are_one_line_without_traceback(capsys, wav, tmp_path, argv, fragment) -> None:
    garbage = tmp_path / "garbage.wav"
    garbage.write_bytes(b"this is not audio at all" * 10)
    subs = {"missing": tmp_path / "missing.wav", "out": tmp_path / "out.wav", "wav": wav,
            "tmp": tmp_path, "garbage": garbage}
    code, out, err = _run(capsys, *[a.format(**subs) for a in argv])
    _assert_clean_error(code, out, err, fragment)


def test_short_file_is_a_clean_error(capsys, tmp_path) -> None:
    src = tmp_path / "short.wav"
    audio_io.write_audio(src, np.zeros(int(0.2 * SR)), SR)
    code, out, err = _run(capsys, "modulate", src, tmp_path / "o.wav")
    _assert_clean_error(code, out, err, "0.4 s")


def test_help_for_program_and_every_subcommand(capsys) -> None:
    code, out, _ = _run(capsys, "--help")
    assert code == 0
    for command in ("modulate", "verify", "compare", "sweep"):
        assert command in out
        code, sub_out, _ = _run(capsys, command, "--help")
        assert code == 0 and "usage: gamma40 " + command in sub_out


# ------------------------------------------------------------------- verify and compare


def test_verify_human_and_json(capsys, wav, tmp_path) -> None:
    out = tmp_path / "mod.wav"
    assert cli.main(["modulate", str(wav), str(out), "--depth", "0.8"]) == 0
    capsys.readouterr()
    code, stdout, _ = _run(capsys, "verify", out)
    assert code == 0
    assert len(stdout.strip().splitlines()) == 1
    assert "snr_db" in stdout and "mod_index" in stdout

    code, stdout, _ = _run(capsys, "verify", out, "--json", "--freq", "40", "--band", "300", "2000")
    assert code == 0
    data = json.loads(stdout)
    assert data["freq"] == 40.0 and data["band"] == [300.0, 2000.0]
    assert data["snr_db"] > 10.0


def test_verify_json_stdout_stays_pure_when_warning(capsys, tmp_path) -> None:
    src = _write_pink(tmp_path / "short.wav", seconds=2.0)
    code, stdout, err = _run(capsys, "verify", src, "--json")
    assert code == 0
    json.loads(stdout)  # nothing but JSON on stdout
    assert "warning:" in err and "Traceback" not in err


def test_compare_human_and_json(capsys, wav, tmp_path) -> None:
    out = tmp_path / "mod.wav"
    assert cli.main(["modulate", str(wav), str(out), "--depth", "0.8"]) == 0
    capsys.readouterr()
    code, stdout, _ = _run(capsys, "compare", wav, out)
    assert code == 0
    for word in ("snr_db", "mod_index", "LUFS", "true peak", "B - A"):
        assert word in stdout

    code, stdout, _ = _run(capsys, "compare", wav, out, "--json")
    data = json.loads(stdout)
    assert set(data) == {"a", "b", "difference"}
    assert data["b"]["snr_db"] > data["a"]["snr_db"]
    assert abs(data["difference"]["lufs"]) < 0.5
    for side in ("a", "b"):
        assert {"snr_db", "mod_index", "lufs", "true_peak_dbfs", "file"} <= set(data[side])


# -------------------------------------------------------------------------------- sweep


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def test_sweep_writes_files_and_csv(capsys, wav, tmp_path) -> None:
    outdir = tmp_path / "sweep"
    code, stdout, err = _run(capsys, "sweep", wav, outdir, "--mode", "full",
                             "--depths", "0.25,0.5,1.0")
    assert code == 0, err
    header, rows = _read_csv(outdir / "sweep.csv")
    assert header[:4] == ["depth", "snr_db", "mod_index", "lufs"]
    assert len(rows) == 3
    expected = {"in_full_d0.250.wav", "in_full_d0.500.wav", "in_full_d1.000.wav", "sweep.csv"}
    assert {p.name for p in outdir.iterdir()} == expected
    assert [r["file"] for r in rows] == sorted(expected - {"sweep.csv"})
    for r in rows:
        info = sf.info(outdir / r["file"])
        assert info.channels == 2 and info.samplerate == SR and info.subtype == "PCM_24"


def test_sweep_layer_mode_uses_layer_dbs(capsys, wav, tmp_path) -> None:
    outdir = tmp_path / "layer"
    code, _, err = _run(capsys, "sweep", wav, outdir, "--mode", "layer",
                        "--layer-dbs", "-24,-12", "--verify-band", "300", "2000")
    assert code == 0, err
    header, rows = _read_csv(outdir / "sweep.csv")
    assert header[:4] == ["depth", "snr_db", "mod_index", "lufs"]
    assert "layer_db" in header
    assert [float(r["layer_db"]) for r in rows] == [-24.0, -12.0]
    assert all(float(r["depth"]) == 1.0 for r in rows)
    assert {p.name for p in outdir.iterdir()} == {"in_layer_-24dB.wav", "in_layer_-12dB.wav",
                                                  "sweep.csv"}


def test_sweep_stems_mode_separates_once(capsys, monkeypatch, wav, tmp_path) -> None:
    calls = []

    def fake_factory(args):
        def sep(x, sr):
            calls.append(x.shape)
            return {name: x / len(stems.STEM_NAMES) for name in stems.STEM_NAMES}
        return sep

    monkeypatch.setattr(cli, "_separator", fake_factory)
    outdir = tmp_path / "stems"
    code, _, err = _run(capsys, "sweep", wav, outdir, "--mode", "stems", "--depths", "0,0.5,1")
    assert code == 0, err
    assert len(calls) == 1
    _, rows = _read_csv(outdir / "sweep.csv")
    assert len(rows) == 3


def test_sweep_keeps_finished_rows_when_a_later_depth_fails(capsys, monkeypatch, wav,
                                                            tmp_path) -> None:
    real_process = pipeline.process
    calls = []

    def failing_process(*args, **kwargs):
        calls.append(kwargs["depth"])
        if len(calls) == 2:
            raise ValueError("simulated failure on the second depth")
        return real_process(*args, **kwargs)

    monkeypatch.setattr(pipeline, "process", failing_process)
    outdir = tmp_path / "partial"
    code, out, err = _run(capsys, "sweep", wav, outdir, "--mode", "full", "--depths",
                          "0.25,0.5,1.0")
    _assert_clean_error(code, out, err, "simulated failure")
    header, rows = _read_csv(outdir / "sweep.csv")
    assert header[:4] == ["depth", "snr_db", "mod_index", "lufs"]
    assert [r["file"] for r in rows] == ["in_full_d0.250.wav"]
    assert (outdir / "in_full_d0.250.wav").exists()


def test_compare_table_uses_short_names_for_long_paths(capsys, tmp_path) -> None:
    deep = tmp_path.joinpath(*[f"level_{i}_with_a_long_directory_name" for i in range(8)])
    a = _write_pink(deep / "original.wav")
    b = _write_pink(deep / "modulated.wav", seed=3)
    code, out, _ = _run(capsys, "compare", a, b)
    assert code == 0
    assert str(deep) not in out
    assert "A  original.wav" in out and "B  modulated.wav" in out
    assert max(len(line) for line in out.splitlines()) < 100

    code, out, _ = _run(capsys, "compare", a, b, "--json")
    data = json.loads(out)
    assert data["a"]["file"] == str(a) and data["b"]["file"] == str(b)  # paths kept as given


def test_compare_table_tells_apart_identical_base_names(capsys, tmp_path) -> None:
    a = _write_pink(tmp_path / "long_common_parent" / "before" / "song.wav")
    b = _write_pink(tmp_path / "long_common_parent" / "after" / "song.wav", seed=3)
    code, out, _ = _run(capsys, "compare", a, b)
    assert code == 0
    assert "A  before/song.wav" in out and "B  after/song.wav" in out
    assert "long_common_parent" not in out
