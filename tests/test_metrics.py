"""Tests for shield_smb.metrics, the ASVspoof reference compute_eer port."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from shield_smb.metrics import compute_det_curve, compute_eer, eer_by_condition


def test_hand_fixture_eer_is_exactly_quarter():
    bonafide = [0.2, 0.6, 0.7, 0.9]
    spoof = [0.1, 0.3, 0.4, 0.8]
    eer, _threshold = compute_eer(bonafide, spoof)
    assert eer == pytest.approx(0.25, abs=1e-12)


def test_perfect_separation_gives_zero_eer():
    bonafide = [0.9, 0.95, 1.0]
    spoof = [0.0, 0.1, 0.2]
    eer, _threshold = compute_eer(bonafide, spoof)
    assert eer == pytest.approx(0.0, abs=1e-12)


def test_swapped_classes_give_eer_one():
    bonafide = [0.0, 0.1, 0.2]
    spoof = [0.9, 0.95, 1.0]
    eer, _threshold = compute_eer(bonafide, spoof)
    assert eer == pytest.approx(1.0, abs=1e-12)


def test_gaussian_fixture_matches_normal_overlap():
    rng = np.random.default_rng(1234)
    n = 200_000
    bonafide = rng.normal(loc=2.0, scale=1.0, size=n)
    spoof = rng.normal(loc=0.0, scale=1.0, size=n)
    eer, _threshold = compute_eer(bonafide, spoof)
    expected = norm.cdf(-1.0)  # 0.15865...
    assert eer == pytest.approx(expected, abs=0.005)


def _brute_force_eer(bonafide: np.ndarray, spoof: np.ndarray) -> float:
    all_scores = np.concatenate([bonafide, spoof])
    candidate_thresholds = np.concatenate([all_scores, [all_scores.min() - 0.001]])
    best_gap = np.inf
    best_eer = None
    for t in candidate_thresholds:
        frr = np.mean(bonafide < t)
        far = np.mean(spoof >= t)
        gap = abs(frr - far)
        if gap < best_gap:
            best_gap = gap
            best_eer = (frr + far) / 2
    return best_eer


def test_matches_brute_force_threshold_sweep():
    rng = np.random.default_rng(7)
    bonafide = rng.normal(loc=1.0, scale=0.8, size=50)
    spoof = rng.normal(loc=-0.5, scale=0.8, size=60)
    eer, _threshold = compute_eer(bonafide, spoof)
    brute_force = _brute_force_eer(bonafide, spoof)
    assert eer == pytest.approx(brute_force, abs=1e-9)


def test_empty_class_raises():
    with pytest.raises(ValueError):
        compute_eer([], [0.1, 0.2])
    with pytest.raises(ValueError):
        compute_eer([0.1, 0.2], [])


def test_non_finite_score_raises():
    with pytest.raises(ValueError):
        compute_eer([0.1, float("nan")], [0.2, 0.3])
    with pytest.raises(ValueError):
        compute_eer([0.1, 0.2], [0.3, float("inf")])


def test_compute_det_curve_shapes():
    frr, far, thresholds = compute_det_curve([0.2, 0.6, 0.7, 0.9], [0.1, 0.3, 0.4, 0.8])
    assert frr.shape == far.shape == thresholds.shape
    assert frr[0] == 0
    assert far[0] == 1


def test_eer_by_condition_returns_none_for_missing_class():
    scores = [0.1, 0.9, 0.2]
    labels = ["spoof", "bonafide", "spoof"]
    conditions = ["a", "a", "b"]
    result = eer_by_condition(scores, labels, conditions)
    assert result["b"]["eer"] is None
    assert result["b"]["n_bonafide"] == 0
    assert result["b"]["n_spoof"] == 1
    assert result["a"]["eer"] is not None
    assert result["a"]["n_bonafide"] == 1
    assert result["a"]["n_spoof"] == 1
