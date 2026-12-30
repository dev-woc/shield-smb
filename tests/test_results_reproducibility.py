"""Recompute EER from the committed scores.csv and check it matches results.json.

Skipped entirely when results/way244/ hasn't been generated yet.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from shield_smb.metrics import compute_eer, eer_by_condition

_RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "way244"

pytestmark = pytest.mark.skipif(
    not _RESULTS_DIR.exists(), reason="results/way244/ has not been generated"
)


def _load_scores():
    with (_RESULTS_DIR / "scores.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_overall_eer_matches_results_json():
    rows = _load_scores()
    results = json.loads((_RESULTS_DIR / "results.json").read_text(encoding="utf-8"))

    for corpus, expected in results["overall"].items():
        corpus_rows = [r for r in rows if r["corpus"] == corpus]
        bona = np.array([float(r["score"]) for r in corpus_rows if r["label"] == "bonafide"])
        spoof = np.array([float(r["score"]) for r in corpus_rows if r["label"] == "spoof"])
        if expected["eer"] is None:
            assert not (bona.size and spoof.size)
            continue
        eer, threshold = compute_eer(bona, spoof)
        assert eer == pytest.approx(expected["eer"], abs=1e-9)
        assert threshold == pytest.approx(expected["threshold"], abs=1e-9)


@pytest.mark.parametrize("corpus", ["asvspoof2021_la", "in_the_wild"])
def test_by_telephony_codec_matches_results_json(corpus):
    rows = _load_scores()
    results = json.loads((_RESULTS_DIR / "results.json").read_text(encoding="utf-8"))

    corpus_rows = [r for r in rows if r["corpus"] == corpus]
    scores = [float(r["score"]) for r in corpus_rows]
    labels = [r["label"] for r in corpus_rows]
    conditions = [r["telephony_codec"] for r in corpus_rows]
    recomputed = eer_by_condition(scores, labels, conditions)

    expected_table = results[corpus]["by_telephony_codec"]
    for codec, expected in expected_table.items():
        if expected["eer"] is None:
            continue
        assert recomputed[codec]["eer"] == pytest.approx(expected["eer"], abs=1e-9)


def test_la_by_source_codec_matches_results_json():
    rows = _load_scores()
    results = json.loads((_RESULTS_DIR / "results.json").read_text(encoding="utf-8"))

    corpus_rows = [r for r in rows if r["corpus"] == "asvspoof2021_la"]
    scores = [float(r["score"]) for r in corpus_rows]
    labels = [r["label"] for r in corpus_rows]
    conditions = [r["source_codec"] for r in corpus_rows]
    recomputed = eer_by_condition(scores, labels, conditions)

    expected_table = results["asvspoof2021_la"]["by_source_codec"]
    for codec, expected in expected_table.items():
        if expected["eer"] is None:
            continue
        assert recomputed[codec]["eer"] == pytest.approx(expected["eer"], abs=1e-9)
