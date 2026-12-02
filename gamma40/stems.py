"""Optional source separation into stems with Demucs.

``demucs`` and ``torch`` are optional (``pip install "gamma40[stems]"``) and are imported
only when a model is actually loaded or run, so ``import gamma40.stems`` always works.

``separate`` handles everything that is plain numpy (validation, resampling to the model
rate and back, channel up/down-mix, input normalisation, length matching). The two
private functions ``_load_model`` and ``_run_model`` are the only places that touch
torch/demucs; tests replace them with a fake backend.

Processing mirrors ``demucs.api.Separator.separate_tensor`` (what the ``demucs.separate``
command line runs), with its default settings: the mix is normalised by the mean and
standard deviation of its channel average, passed to ``demucs.apply.apply_model`` with
``shifts=1, split=True, overlap=0.25``, and the stems are de-normalised afterwards.
"""

from __future__ import annotations

from math import gcd
from typing import Any

import numpy as np
from scipy import signal

STEM_NAMES = ("vocals", "drums", "bass", "other")

_INSTALL_HINT = 'Stems mode needs Demucs. Install it with: pip install "gamma40[stems]"'

# Loaded models keyed by (model name, device), so a sweep over many files loads each once.
_MODEL_CACHE: dict[tuple[str, str], Any] = {}


class StemsUnavailableError(RuntimeError):
    """Raised when the optional Demucs/torch dependencies are not installed."""


def separate(
    x: np.ndarray, sr: int, model: str = "htdemucs", device: str | None = None
) -> dict[str, np.ndarray]:
    """Split ``x`` into the stems in ``STEM_NAMES`` with a pretrained Demucs model.

    Accepts mono ``(n,)`` / ``(n, 1)`` or ``(n, channels)`` audio where ``channels`` equals
    the model's channel count (2 for the pretrained Demucs models); any other channel count
    raises ``ValueError``. Mono is duplicated to every model channel and the stems are mixed
    back down by averaging the channels. Audio is resampled to the model's rate with
    ``scipy.signal.resample_poly`` and back, then padded/trimmed to exactly ``n`` samples;
    when ``sr`` differs from the model rate, content above the lower of the two Nyquist
    frequencies is not present in the stems, so they sum to a band-limited copy of ``x``.

    Every returned stem is float64 with the same sample rate, length and shape as ``x``.
    ``device`` defaults to ``"cpu"``; pass e.g. ``"mps"`` or ``"cuda"`` to use another
    torch device. Raises ``StemsUnavailableError`` if demucs/torch are not installed. The
    first use of a model downloads its weights.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (1, 2):
        raise ValueError(f"expected audio of shape (n,) or (n, channels), got {x.shape}")
    if x.shape[0] == 0:
        raise ValueError("cannot separate an empty signal")
    if sr <= 0:
        raise ValueError(f"sr must be > 0, got {sr}")
    device = "cpu" if device is None else device

    net = _get_model(model, device)
    model_sr = int(net.samplerate)
    model_channels = int(net.audio_channels)
    sources = list(net.sources)
    missing = [name for name in STEM_NAMES if name not in sources]
    if missing:
        raise ValueError(
            f"model {model!r} does not produce stems {missing}; it produces {sources}"
        )

    n = x.shape[0]
    channels = 1 if x.ndim == 1 else x.shape[1]
    if channels not in (1, model_channels):
        raise ValueError(
            f"stems mode supports mono or {model_channels}-channel audio, got {channels} channels"
        )
    frames = x.reshape(n, 1) if channels == 1 else x  # (n, channels)
    if channels == 1:
        frames = np.repeat(frames, model_channels, axis=1)

    wav = _resample(frames, sr, model_sr).T  # (model_channels, m) at the model rate

    # Normalisation as in demucs.api.Separator.separate_tensor (torch std is unbiased).
    ref = wav.mean(axis=0)
    mean = float(ref.mean())
    std = float(ref.std(ddof=1)) + 1e-8 if ref.size > 1 else 1.0
    raw = _run_model(net, (wav - mean) / std, device)

    stems: dict[str, np.ndarray] = {}
    for name in STEM_NAMES:
        # demucs adds the full mean back to every stem; adding an equal share instead keeps
        # the stems summing to the mix (the difference is the DC offset, normally ~0).
        stem = np.asarray(raw[name], dtype=np.float64) * std + mean / len(sources)
        stem = _fit_length(_resample(stem.T, model_sr, sr), n)  # (n, model_channels)
        if channels == 1:
            stem = stem.mean(axis=1)
            stem = stem if x.ndim == 1 else stem[:, None]
        stems[name] = np.ascontiguousarray(stem)
    return stems


def _get_model(model: str, device: str) -> Any:
    """Return the cached model for ``(model, device)``, loading it on first use."""
    key = (model, device)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = _load_model(model, device)
    return _MODEL_CACHE[key]


def _load_model(model: str, device: str) -> Any:
    """Load a pretrained Demucs model (or bag of models) in eval mode.

    The returned object exposes ``samplerate``, ``audio_channels`` and ``sources``.
    """
    try:
        from demucs.pretrained import get_model
    except ImportError as exc:
        raise StemsUnavailableError(f"{_INSTALL_HINT} ({exc})") from exc
    net = get_model(model)
    net.to(device)
    net.eval()
    return net


def _run_model(net: Any, wav: np.ndarray, device: str) -> dict[str, np.ndarray]:
    """Run ``net`` on a normalised ``(channels, m)`` array at the model rate.

    Returns ``{source name: (channels, m) array}`` for every source in ``net.sources``.
    """
    try:
        import torch
        from demucs.apply import apply_model
    except ImportError as exc:
        raise StemsUnavailableError(f"{_INSTALL_HINT} ({exc})") from exc
    mix = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))[None]
    with torch.no_grad():
        out = apply_model(
            net, mix, shifts=1, split=True, overlap=0.25, progress=False, device=device
        )[0]
    out = out.cpu().numpy()
    return {name: out[i] for i, name in enumerate(net.sources)}


def _resample(frames: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Polyphase resampling along axis 0 (no-op when the rates match)."""
    if sr_in == sr_out:
        return frames
    g = gcd(sr_in, sr_out)
    return signal.resample_poly(frames, sr_out // g, sr_in // g, axis=0)


def _fit_length(frames: np.ndarray, n: int) -> np.ndarray:
    """Zero-pad or trim along axis 0 to exactly ``n`` samples."""
    if frames.shape[0] >= n:
        return frames[:n]
    pad = np.zeros((n - frames.shape[0],) + frames.shape[1:])
    return np.concatenate([frames, pad], axis=0)
