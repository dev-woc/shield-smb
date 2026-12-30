"""Tests for shield_smb.detector.LfccGmmDetector, synthetic feature fixtures only."""

from __future__ import annotations

import numpy as np
import pytest

from shield_smb.detector import LfccGmmDetector


def _make_clip(
    rng: np.random.Generator, mean: float, n_frames: int = 50, dim: int = 4
) -> np.ndarray:
    return rng.normal(loc=mean, scale=0.1, size=(n_frames, dim))


@pytest.fixture
def separable_fixture():
    rng = np.random.default_rng(0)
    bona_frames = np.concatenate([_make_clip(rng, mean=5.0) for _ in range(20)], axis=0)
    spoof_frames = np.concatenate([_make_clip(rng, mean=-5.0) for _ in range(20)], axis=0)
    return bona_frames, spoof_frames, rng


def test_fit_and_bonafide_scores_higher(separable_fixture):
    bona_frames, spoof_frames, rng = separable_fixture
    detector = LfccGmmDetector(n_components=2, max_iter=10, seed=0)
    detector.fit(bona_frames, spoof_frames)

    bona_clip = _make_clip(rng, mean=5.0)
    spoof_clip = _make_clip(rng, mean=-5.0)

    bona_score = detector.score(bona_clip)
    spoof_score = detector.score(spoof_clip)
    assert bona_score > spoof_score


def test_lowers_n_components_when_too_few_frames():
    rng = np.random.default_rng(1)
    bona_frames = _make_clip(rng, mean=1.0, n_frames=5)
    spoof_frames = _make_clip(rng, mean=-1.0, n_frames=5)
    detector = LfccGmmDetector(n_components=512, max_iter=5, seed=0)
    detector.fit(bona_frames, spoof_frames)
    assert detector.n_components_bonafide_ <= 5
    assert detector.n_components_spoof_ <= 5


def test_save_and_load_roundtrip(tmp_path):
    rng = np.random.default_rng(2)
    bona_frames = np.concatenate([_make_clip(rng, mean=3.0) for _ in range(10)], axis=0)
    spoof_frames = np.concatenate([_make_clip(rng, mean=-3.0) for _ in range(10)], axis=0)
    detector = LfccGmmDetector(n_components=2, max_iter=5, seed=0)
    detector.fit(bona_frames, spoof_frames)

    path = tmp_path / "detector.pkl"
    detector.save(path)
    loaded = LfccGmmDetector.load(path)

    bona_clip = _make_clip(rng, mean=3.0)
    assert loaded.score(bona_clip) == pytest.approx(detector.score(bona_clip))
