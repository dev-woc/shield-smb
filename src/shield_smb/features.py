"""LFCC feature extraction, ported from the ASVspoof 2021 LFCC-GMM baseline.

Ported from ``lfcc`` in
https://raw.githubusercontent.com/asvspoof-challenge/2021/main/LA/Baseline-LFCC-GMM/python/LFCC_pipeline.py
and ``Deltas``/``extract_lfcc`` in
https://raw.githubusercontent.com/asvspoof-challenge/2021/main/LA/Baseline-LFCC-GMM/python/gmm.py

**Not verified:** the filter shape inside the reference's ``linear_filter_banks``,
because its body wasn't shown in RESEARCH. This module uses linearly spaced
triangular filters (the conventional choice for a "linear filterbank") --
that shape is an assumption, not a confirmed port.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dct
from scipy.signal import lfilter

DEFAULT_NUM_CEPS = 20
DEFAULT_NFILTS = 70
DEFAULT_WIN_LEN = 0.030
DEFAULT_WIN_HOP = 0.015
DEFAULT_ORDER_DELTAS = 2

# The reference uses nfft=1024 at fs=16000 (15.625 Hz/bin); keep the same
# Hz-per-bin at other sample rates, so nfft=512 at 8 kHz.
_REFERENCE_SR = 16000
_REFERENCE_NFFT = 1024


def _default_nfft(sr: int) -> int:
    hz_per_bin = _REFERENCE_SR / _REFERENCE_NFFT
    target = sr / hz_per_bin
    nfft = 1 << int(np.ceil(np.log2(max(target, 2))))
    return nfft


def _linear_filter_banks(
    nfilts: int, nfft: int, sr: int, low_freq: float, high_freq: float
) -> np.ndarray:
    """Linearly spaced triangular filterbank. See the module-level caveat."""
    n_freqs = nfft // 2 + 1
    freqs = np.linspace(0, sr / 2, n_freqs)

    bin_edges = np.linspace(low_freq, high_freq, nfilts + 2)
    fbank = np.zeros((nfilts, n_freqs))
    for i in range(nfilts):
        left, center, right = bin_edges[i], bin_edges[i + 1], bin_edges[i + 2]
        rising = (freqs - left) / (center - left) if center > left else np.zeros_like(freqs)
        falling = (right - freqs) / (right - center) if right > center else np.zeros_like(freqs)
        fbank[i] = np.clip(np.minimum(rising, falling), 0, None)
    return fbank


def _frame_signal(signal: np.ndarray, frame_len: int, frame_hop: int) -> np.ndarray:
    n = signal.size
    if n < frame_len:
        raise ValueError(f"signal has {n} samples, shorter than one frame ({frame_len} samples)")
    n_frames = 1 + (n - frame_len) // frame_hop
    indices = np.arange(frame_len)[None, :] + frame_hop * np.arange(n_frames)[:, None]
    return signal[indices]


def lfcc(
    signal: np.ndarray,
    sr: int,
    *,
    num_ceps: int = DEFAULT_NUM_CEPS,
    nfilts: int = DEFAULT_NFILTS,
    win_len: float = DEFAULT_WIN_LEN,
    win_hop: float = DEFAULT_WIN_HOP,
    nfft: int | None = None,
    low_freq: float = 0,
    high_freq: float | None = None,
) -> np.ndarray:
    """Return ``(n_frames, num_ceps)`` LFCCs. Pre-emphasis is off, as in the reference."""
    signal = np.asarray(signal, dtype=np.float64)
    if nfft is None:
        nfft = _default_nfft(sr)
    if high_freq is None:
        high_freq = sr / 2

    frame_len = int(round(win_len * sr))
    frame_hop = int(round(win_hop * sr))
    frames = _frame_signal(signal, frame_len, frame_hop)

    window = np.hamming(frame_len)
    windowed = frames * window

    spectrum = np.fft.rfft(windowed, n=nfft)
    power_spectrum = np.abs(spectrum) ** 2

    fbank = _linear_filter_banks(nfilts, nfft, sr, low_freq, high_freq)
    features = power_spectrum @ fbank.T

    log_features = np.log10(features + 2.2204e-16)
    cepstra = dct(log_features, type=2, norm="ortho", axis=1)[:, :num_ceps]
    return cepstra


def deltas(x: np.ndarray, width: int = 3) -> np.ndarray:
    """Delta coefficients, ported from the reference's ``Deltas``.

    ``hlen = width // 2``; the FIR window is ``[1, 0, -1]`` run with
    ``scipy.signal.lfilter`` over frames padded by repeating the edge frame
    ``hlen`` times on each side, then the first ``2 * hlen`` output columns
    (the filter's startup transient) are dropped.
    """
    x = np.asarray(x, dtype=np.float64)
    hlen = width // 2
    win = np.arange(hlen, -hlen - 1, -1, dtype=np.float64)

    xx_T = x.T
    first = np.repeat(xx_T[:, :1], hlen, axis=1)
    last = np.repeat(xx_T[:, -1:], hlen, axis=1)
    padded = np.concatenate([first, xx_T, last], axis=1)

    filtered = lfilter(win, 1.0, padded, axis=1)
    result = filtered[:, 2 * hlen :]
    return result.T


def extract_features(signal: np.ndarray, sr: int) -> np.ndarray:
    """Return ``(n_frames, 60)``: 20 static LFCCs stacked with delta and delta-delta."""
    static = lfcc(signal, sr, num_ceps=DEFAULT_NUM_CEPS)
    delta1 = deltas(static)
    delta2 = deltas(delta1)
    return np.concatenate([static, delta1, delta2], axis=1)
