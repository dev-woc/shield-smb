"""Reproduce the committed raw-condition results and tie them to the code at HEAD.

Fits/scores the deterministic "raw" condition only (no ASR dependency), and
checks the committed eval JSONs' metrics, ``git_dirty`` and ``git_commit``
against the live repo -- this is what proves the committed numbers came from
running the current classifier code, not from hand-edited JSON.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from sklearn.metrics import f1_score, precision_score, recall_score

from shield_smb.intent.classifier import IntentClassifier
from shield_smb.intent.split import load_scripts, load_split, split_rows

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RESULTS_DIR = _REPO_ROOT / "results" / "intent"
_SCRIPTS_PATH = _REPO_ROOT / "scripts" / "intent_corpus" / "scripts.jsonl"
_SPLIT_PATH = _REPO_ROOT / "scripts" / "intent_corpus" / "split.json"
_CLASSIFIER_PATH = "src/shield_smb/intent"


def _require_git() -> None:
    if shutil.which("git") is None:
        pytest.skip("git is not available")


def _run_git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=_REPO_ROOT, capture_output=True, text=True, check=False
    )


def _load_eval_json(codec: str) -> dict:
    path = _RESULTS_DIR / f"eval_{codec}.json"
    if not path.exists():
        pytest.fail(f"{path} is missing; run `run-all --codec {codec}` and commit the result.")
    return json.loads(path.read_text(encoding="utf-8"))


def _raw_metrics() -> dict[str, float]:
    rows = load_scripts(_SCRIPTS_PATH)
    split = load_split(_SPLIT_PATH)
    train_rows, eval_rows = split_rows(rows, split)

    clf = IntentClassifier().fit(
        [row["text"] for row in train_rows], [row["label"] for row in train_rows]
    )

    y_true = [1 if row["label"] == "scam" else 0 for row in eval_rows]
    scores = [clf.risk_score(row["text"]) for row in eval_rows]
    y_pred = [1 if score >= clf.threshold else 0 for score in scores]

    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


@pytest.mark.parametrize("codec", ["g711_ulaw", "none"])
def test_raw_condition_metrics_match_committed_json(codec):
    report = _load_eval_json(codec)
    raw = report["conditions"]["raw"]
    expected = _raw_metrics()
    assert raw["precision"] == pytest.approx(expected["precision"])
    assert raw["recall"] == pytest.approx(expected["recall"])
    assert raw["f1"] == pytest.approx(expected["f1"])


@pytest.mark.parametrize("codec", ["g711_ulaw", "none"])
def test_git_dirty_is_false(codec):
    report = _load_eval_json(codec)
    assert report["git_dirty"] is False


@pytest.mark.parametrize("codec", ["g711_ulaw", "none"])
def test_git_commit_is_a_real_ancestor_commit(codec):
    _require_git()
    report = _load_eval_json(codec)
    sha = report["git_commit"]
    assert sha, "git_commit must be set"

    exists = _run_git("cat-file", "-e", sha)
    assert exists.returncode == 0, f"{sha} is not a commit known to this repo"

    is_ancestor = _run_git("merge-base", "--is-ancestor", sha, "HEAD")
    assert is_ancestor.returncode == 0, f"{sha} is not an ancestor of HEAD"


@pytest.mark.parametrize("codec", ["g711_ulaw", "none"])
def test_git_commit_classifier_code_matches_head(codec):
    _require_git()
    report = _load_eval_json(codec)
    sha = report["git_commit"]

    diff = _run_git("diff", "--quiet", sha, "HEAD", "--", _CLASSIFIER_PATH)
    assert diff.returncode == 0, (
        f"src/shield_smb/intent/ differs between {sha} and HEAD; "
        "committed results were not produced by the code at HEAD"
    )
