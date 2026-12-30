"""Tests that the tactic lexicon is grounded in train-split scripts only."""

from __future__ import annotations

import json
import re
from pathlib import Path

from shield_smb.intent.classifier import TACTIC_LEXICON, TACTIC_ORDER, _tactic_counts, explain

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_PATH = _REPO_ROOT / "scripts" / "intent_corpus" / "scripts.jsonl"
_SPLIT_PATH = _REPO_ROOT / "scripts" / "intent_corpus" / "split.json"


def _train_texts() -> list[str]:
    split = json.loads(_SPLIT_PATH.read_text(encoding="utf-8"))
    scenario_split = split["scenario_split"]
    texts = []
    with _SCRIPTS_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if scenario_split.get(row["scenario_id"]) == "train":
                texts.append(row["text"])
    return texts


def test_every_lexicon_phrase_matches_a_train_script():
    train_texts = _train_texts()
    unmatched = []
    for phrases in TACTIC_LEXICON.values():
        for phrase in phrases:
            pattern = re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE)
            if not any(pattern.search(text) for text in train_texts):
                unmatched.append(phrase)
    assert not unmatched, f"lexicon phrase(s) with zero train-split hits: {unmatched}"


def test_tactic_counts_requires_word_boundary():
    counts = dict(zip(TACTIC_ORDER, _tactic_counts("first, theirs"), strict=True))
    assert counts["authority"] == 0

    explanation = explain("first")
    assert explanation["authority"] == []


def test_ceo_authority_phrase_still_counts():
    counts = dict(zip(TACTIC_ORDER, _tactic_counts("this is the CEO"), strict=True))
    assert counts["authority"] == 1
