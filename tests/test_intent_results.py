"""Tests for the committed results/intent/* artifacts.

These guard against invented numbers: the committed JSON's headline metrics
must equal a fresh recomputation from the committed predictions CSV, and the
eval count must match the committed split.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from sklearn.metrics import f1_score, precision_score, recall_score

from shield_smb.intent.split import load_split

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RESULTS_DIR = _REPO_ROOT / "results" / "intent"
_SPLIT_PATH = _REPO_ROOT / "scripts" / "intent_corpus" / "split.json"
_CODEC = "g711_ulaw"
_EVAL_JSON = _RESULTS_DIR / f"eval_{_CODEC}.json"
_PREDICTIONS_CSV = _RESULTS_DIR / f"predictions_{_CODEC}.csv"

_REQUIRED_KEYS = {
    "transcription_source",
    "whisper_model",
    "codec",
    "piper_voice",
    "n_train",
    "n_eval",
    "split_hash",
    "git_commit",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "confusion_matrix",
    "per_tactic_recall",
}


def _require_committed_eval_json() -> dict:
    if not _EVAL_JSON.exists():
        pytest.fail(
            f"{_EVAL_JSON} is missing; run `python -m shield_smb.intent run-all "
            f"--codec {_CODEC}` and commit the result."
        )
    return json.loads(_EVAL_JSON.read_text(encoding="utf-8"))


def test_eval_json_exists_with_required_keys():
    report = _require_committed_eval_json()
    missing = _REQUIRED_KEYS - report.keys()
    assert not missing, f"eval_{_CODEC}.json is missing keys: {missing}"
    assert report["transcription_source"] == "faster-whisper"
    assert report["codec"] == _CODEC


def test_n_eval_matches_split_json():
    report = _require_committed_eval_json()
    split = load_split(_SPLIT_PATH)
    assert report["n_eval"] == len(split["eval_ids"])
    assert report["n_train"] == len(split["train_ids"])
    assert report["split_hash"] == split["split_hash"]


def test_metrics_match_recomputation_from_predictions_csv():
    report = _require_committed_eval_json()
    if not _PREDICTIONS_CSV.exists():
        pytest.fail(f"{_PREDICTIONS_CSV} is missing; run the eval harness and commit it.")

    y_true = []
    y_pred = []
    with _PREDICTIONS_CSV.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            y_true.append(1 if row["label"] == "scam" else 0)
            y_pred.append(1 if row["prediction"] == "scam" else 0)

    assert len(y_true) == report["n_eval"]
    assert precision_score(y_true, y_pred, zero_division=0) == pytest.approx(report["precision"])
    assert recall_score(y_true, y_pred, zero_division=0) == pytest.approx(report["recall"])
    assert f1_score(y_true, y_pred, zero_division=0) == pytest.approx(report["f1"])
