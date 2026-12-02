import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from gamma40 import audio_io, signals
from gamma40.audio_io import AudioDecodeError, read_audio, write_audio

PCM24_STEP = 2.0**-23  # one 24-bit LSB in float full-scale units


@pytest.mark.parametrize("channels", [1, 2])
def test_wav_round_trip(tmp_path, sr, channels):
    x = signals.pink_noise(sr, sr, seed=4, channels=channels, rms=0.2)
    path = tmp_path / "nested" / "dir" / "out.wav"  # parent dirs created
    write_audio(path, x, sr)
    y, sr_read = read_audio(path)
    assert sr_read == sr and isinstance(sr_read, int)
    assert y.shape == x.shape
    assert y.dtype == np.float64
    assert np.max(np.abs(y - x)) <= PCM24_STEP


def test_n_by_1_writes_mono(tmp_path, sr):
    x = signals.tone(440.0, 0.25, sr)[:, None]
    write_audio(tmp_path / "m.wav", x, sr)
    y, _ = read_audio(tmp_path / "m.wav")
    assert y.shape == (x.shape[0],)


def test_write_refuses_to_hard_clip_integer_pcm(tmp_path, sr):
    x = signals.tone(440.0, 0.25, sr, amp=1.5)
    with pytest.raises(ValueError, match="clip"):
        write_audio(tmp_path / "loud.wav", x, sr)
    write_audio(tmp_path / "loud_float.wav", x, sr, subtype="FLOAT")  # float keeps headroom
    y, _ = read_audio(tmp_path / "loud_float.wav")
    assert np.max(np.abs(y)) == pytest.approx(1.5, rel=1e-6)


def _encode(ffmpeg, src, dst):
    subprocess.run(
        [ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(src), "-c:a", "aac", "-b:a", "128k", str(dst)],
        check=True,
    )


@pytest.mark.parametrize("channels", [1, 2])
def test_reads_m4a_through_ffmpeg(tmp_path, ffmpeg, channels):
    sr = 44100  # AAC encoder works best at a standard music rate
    x = 0.5 * np.column_stack([signals.tone(440.0, 1.0, sr)] * channels)
    if channels == 1:
        x = x[:, 0]
    write_audio(tmp_path / "src.wav", x, sr)
    m4a = tmp_path / "clip.m4a"
    _encode(ffmpeg, tmp_path / "src.wav", m4a)
    with pytest.raises(sf.SoundFileError):  # proves the ffmpeg fallback is what gets exercised
        sf.read(m4a)

    y, sr_read = read_audio(m4a)
    assert sr_read == sr
    assert y.ndim == x.ndim and (y.ndim == 1 or y.shape[1] == channels)
    assert abs(y.shape[0] - x.shape[0]) < 0.05 * sr  # encoder priming/padding only
    rms_in = np.sqrt(np.mean(x**2))
    rms_out = np.sqrt(np.mean(y**2))
    assert rms_out == pytest.approx(rms_in, rel=0.05)


def test_missing_ffmpeg_raises_decode_error(tmp_path, monkeypatch, ffmpeg):
    # A real AAC file soundfile cannot read; then hide ffmpeg.
    write_audio(tmp_path / "src.wav", signals.tone(440.0, 0.5, 44100), 44100)
    m4a = tmp_path / "clip.m4a"
    _encode(ffmpeg, tmp_path / "src.wav", m4a)
    monkeypatch.setattr(audio_io.shutil, "which", lambda name: None)
    with pytest.raises(AudioDecodeError, match="ffmpeg") as err:
        read_audio(m4a)
    assert "clip.m4a" in str(err.value)


def test_undecodable_file_without_ffmpeg(tmp_path, monkeypatch):
    # Garbage bytes: soundfile fails, ffmpeg "absent" -> actionable error (no ffmpeg needed).
    bogus = tmp_path / "song.m4a"
    bogus.write_bytes(b"not really audio" * 64)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(AudioDecodeError, match="ffmpeg") as err:
        read_audio(bogus)
    assert "song.m4a" in str(err.value)


def test_undecodable_file_with_ffmpeg(tmp_path, ffmpeg):
    bogus = tmp_path / "song.m4a"
    bogus.write_bytes(b"not really audio" * 64)
    with pytest.raises(AudioDecodeError, match="song.m4a"):
        read_audio(bogus)


def test_nonexistent_file_is_clear(tmp_path):
    missing = tmp_path / "nope.mp3"
    with pytest.raises(FileNotFoundError, match="nope.mp3") as err:
        read_audio(missing)
    assert "ffmpeg" not in str(err.value)
