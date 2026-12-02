"""Shared pytest fixtures for gamma40.

All signals are synthetic and deterministic (fixed seeds). Array fixtures are
function-scoped, so each test gets a fresh array it may modify freely.

Fixtures
--------
sr            16000 Hz, the default test sample rate (session-scoped int).
pink_mono     8 s of mono pink noise, RMS 0.1, seed 0, shape (n,).
pink_stereo   8 s of stereo pink noise (independent channels), RMS 0.1, seed 1, shape (n, 2).
tone_1k       2 s mono 1 kHz sine, amplitude 0.5, shape (n,).
chord_c       2 s mono C-major triad (261.63, 329.63, 392.00 Hz), peak 0.5, shape (n,).
ffmpeg        path to the ffmpeg executable; skips the test if ffmpeg is not on PATH.
"""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from gamma40 import signals

SR = 16000
NOISE_SECONDS = 8.0  # long enough for a 4 s Welch segment with 50 % overlap
TONE_SECONDS = 2.0


@pytest.fixture(scope="session")
def sr() -> int:
    """Default sample rate for tests."""
    return SR


@pytest.fixture
def pink_mono(sr: int) -> np.ndarray:
    """8 s mono pink noise at RMS 0.1."""
    return signals.pink_noise(int(NOISE_SECONDS * sr), sr, seed=0, rms=0.1)


@pytest.fixture
def pink_stereo(sr: int) -> np.ndarray:
    """8 s stereo pink noise at RMS 0.1 per channel."""
    return signals.pink_noise(int(NOISE_SECONDS * sr), sr, seed=1, channels=2, rms=0.1)


@pytest.fixture
def tone_1k(sr: int) -> np.ndarray:
    """2 s mono 1 kHz sine at amplitude 0.5."""
    return signals.tone(1000.0, TONE_SECONDS, sr, amp=0.5)


@pytest.fixture
def chord_c(sr: int) -> np.ndarray:
    """2 s mono C-major triad, peak-normalised to 0.5."""
    return signals.chord([261.63, 329.63, 392.00], TONE_SECONDS, sr, amp=0.5)


@pytest.fixture
def ffmpeg() -> str:
    """Path to ffmpeg; skips the requesting test when it is not installed."""
    path = shutil.which("ffmpeg")
    if path is None:
        pytest.skip("ffmpeg not found on PATH")
    return path
