"""Equal error rate (EER) computation, ported from the ASVspoof reference.

Ported line-for-line from ``compute_det_curve``/``compute_eer`` in
https://raw.githubusercontent.com/asvspoof-challenge/2021/main/eval-package/eval_metrics.py
-- bona fide is the target class, and a higher score means more likely bona
fide. There is no interpolation between thresholds.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def compute_det_curve(
    bonafide_scores: np.ndarray, spoof_scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(frr, far, thresholds)`` exactly as the ASVspoof reference does."""
    bonafide_scores = np.asarray(bonafide_scores, dtype=np.float64)
    spoof_scores = np.asarray(spoof_scores, dtype=np.float64)

    if bonafide_scores.size == 0:
        raise ValueError("bonafide_scores is empty")
    if spoof_scores.size == 0:
        raise ValueError("spoof_scores is empty")
    if not np.isfinite(bonafide_scores).all():
        raise ValueError("bonafide_scores contains a non-finite value")
    if not np.isfinite(spoof_scores).all():
        raise ValueError("spoof_scores contains a non-finite value")

    n_scores = bonafide_scores.size + spoof_scores.size
    all_scores = np.concatenate((bonafide_scores, spoof_scores))
    labels = np.concatenate((np.ones(bonafide_scores.size), np.zeros(spoof_scores.size)))

    indices = np.argsort(all_scores, kind="mergesort")
    labels = labels[indices]

    n_tar = bonafide_scores.size
    n_non = spoof_scores.size

    tar_trial_sums = np.cumsum(labels)
    nontarget_trial_sums = n_non - (np.arange(1, n_scores + 1) - tar_trial_sums)

    frr = np.concatenate((np.atleast_1d(0), tar_trial_sums / n_tar))
    far = np.concatenate((np.atleast_1d(1), nontarget_trial_sums / n_non))
    thresholds = np.concatenate(
        (np.atleast_1d(all_scores[indices[0]] - 0.001), all_scores[indices])
    )

    return frr, far, thresholds


def compute_eer(bonafide_scores: np.ndarray, spoof_scores: np.ndarray) -> tuple[float, float]:
    """Return ``(eer, threshold)``. No interpolation between thresholds."""
    frr, far, thresholds = compute_det_curve(bonafide_scores, spoof_scores)
    abs_diffs = np.abs(frr - far)
    min_index = np.argmin(abs_diffs)
    eer = np.mean((frr[min_index], far[min_index]))
    return float(eer), float(thresholds[min_index])


def eer_by_condition(
    scores: Sequence[float], labels: Sequence[str], conditions: Sequence[str]
) -> dict[str, dict[str, float | int | None]]:
    """Group ``scores``/``labels`` by ``conditions`` and compute EER per group.

    ``labels`` must be ``"bonafide"`` or ``"spoof"``. When a condition's rows
    contain only one class, ``eer``/``threshold`` are ``None`` but
    ``n_bonafide``/``n_spoof`` are still reported.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = list(labels)
    conditions = list(conditions)
    if not (len(scores) == len(labels) == len(conditions)):
        raise ValueError("scores, labels and conditions must have the same length")

    result: dict[str, dict[str, float | int | None]] = {}
    for cond in dict.fromkeys(conditions):
        mask = [c == cond for c in conditions]
        cond_scores = scores[mask]
        cond_labels = [label for label, m in zip(labels, mask, strict=True) if m]
        bonafide = cond_scores[[label == "bonafide" for label in cond_labels]]
        spoof = cond_scores[[label == "spoof" for label in cond_labels]]
        entry: dict[str, float | int | None] = {
            "n_bonafide": int(bonafide.size),
            "n_spoof": int(spoof.size),
            "eer": None,
            "threshold": None,
        }
        if bonafide.size and spoof.size:
            eer, threshold = compute_eer(bonafide, spoof)
            entry["eer"] = eer
            entry["threshold"] = threshold
        result[cond] = entry
    return result
