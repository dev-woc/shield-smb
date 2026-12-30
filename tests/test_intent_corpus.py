"""Tests for scripts/intent_corpus/scripts.jsonl: shape, size and split coverage."""

from __future__ import annotations

from pathlib import Path

from shield_smb.intent.classifier import TACTIC_ORDER
from shield_smb.intent.split import load_scripts, load_split, split_rows

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CORPUS_PATH = _REPO_ROOT / "scripts" / "intent_corpus" / "scripts.jsonl"
_SPLIT_PATH = _REPO_ROOT / "scripts" / "intent_corpus" / "split.json"

_VALID_LABELS = {"scam", "legit"}
_VALID_TACTICS = set(TACTIC_ORDER)


def _rows() -> list[dict]:
    return load_scripts(_CORPUS_PATH)


def test_corpus_parses_and_has_minimum_size():
    rows = _rows()
    assert len(rows) >= 120
    scenario_ids = {row["scenario_id"] for row in rows}
    assert len(scenario_ids) >= 24


def test_rows_have_valid_labels_and_tactics_and_unique_ids():
    rows = _rows()
    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids)), "duplicate script ids found"
    for row in rows:
        assert row["label"] in _VALID_LABELS
        assert isinstance(row["tactics"], list)
        assert set(row["tactics"]) <= _VALID_TACTICS
        assert isinstance(row["text"], str) and row["text"].strip()
        assert isinstance(row["scenario_id"], str) and row["scenario_id"]


def test_both_labels_appear_in_both_splits():
    rows = _rows()
    split = load_split(_SPLIT_PATH)
    train_rows, eval_rows = split_rows(rows, split)
    assert {row["label"] for row in train_rows} == _VALID_LABELS
    assert {row["label"] for row in eval_rows} == _VALID_LABELS


def test_all_tactics_appear_in_scam_rows_of_both_splits():
    rows = _rows()
    split = load_split(_SPLIT_PATH)
    train_rows, eval_rows = split_rows(rows, split)

    for name, side_rows in (("train", train_rows), ("eval", eval_rows)):
        scam_tactics: set[str] = set()
        for row in side_rows:
            if row["label"] == "scam":
                scam_tactics.update(row["tactics"])
        assert scam_tactics == _VALID_TACTICS, (
            f"{name} split is missing tactic(s): {_VALID_TACTICS - scam_tactics}"
        )
