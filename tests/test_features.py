"""Tests for shield_smb.features (LFCC extraction), synthetic audio only."""

from __future__ import annotations

import numpy as np
import pytest

from shield_smb.features import deltas, extract_features, lfcc


def _tone(freq: float, seconds: float, sr: int, amplitude: float = 0.5) -> np.ndarray:
    n = int(seconds * sr)
    t = np.arange(n) / sr
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float64)


@pytest.mark.parametrize("sr", [8000, 16000])
def test_extract_features_shape(sr):
    signal = _tone(440, 1.0, sr)
    feats = extract_features(signal, sr)
    assert feats.ndim == 2
    assert feats.shape[1] == 60


@pytest.mark.parametrize("sr", [8000, 16000])
def test_extract_features_is_finite(sr):
    signal = _tone(440, 1.0, sr)
    feats = extract_features(signal, sr)
    assert np.isfinite(feats).all()


def test_lfcc_rejects_audio_shorter_than_one_frame():
    sr = 16000
    too_short = np.zeros(10)
    with pytest.raises(ValueError):
        lfcc(too_short, sr)


def test_deltas_of_linear_ramp_is_constant_away_from_edges():
    x = np.tile(np.arange(100, dtype=np.float64)[:, None], (1, 3))
    d = deltas(x, width=3)
    assert d.shape == x.shape
    interior = d[5:-5]
    assert np.allclose(interior, interior[0], atol=1e-9)
