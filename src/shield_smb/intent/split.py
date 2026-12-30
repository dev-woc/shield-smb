"""Leak-free train/eval split for the intent corpus.

Splitting happens at the *scenario* level, not the script level: every
variant of a scenario is hand-written around the same underlying call, so
splitting individual scripts would put near-duplicate text on both sides of
the split and make the held-out metrics meaningless. Each ``scenario_id`` is
assigned to train or eval by hashing it with SHA-256, targeting roughly a
70/30 split, so the assignment is deterministic across runs without needing
to store anything beyond the corpus itself.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

TRAIN_SPLIT = "train"
EVAL_SPLIT = "eval"
TRAIN_PERCENT = 70
NGRAM_SIZE = 5
JACCARD_LEAK_THRESHOLD = 0.8

_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")


class LeakageError(ValueError):
    """Raised by :func:`check_no_leakage` when the split is not clean."""


def load_scripts(path: Path) -> list[dict[str, Any]]:
    """Load the corpus JSONL file into a list of row dicts."""
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def assign_scenario_split(scenario_id: str) -> str:
    """Deterministically assign a scenario id to train or eval."""
    digest = hashlib.sha256(scenario_id.encode("utf-8")).hexdigest()
    bucket = int(digest, 16) % 100
    return TRAIN_SPLIT if bucket < TRAIN_PERCENT else EVAL_SPLIT


def compute_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute the train/eval split over ``rows``, keyed by scenario."""
    scenario_ids = sorted({row["scenario_id"] for row in rows})
    scenario_split = {sid: assign_scenario_split(sid) for sid in scenario_ids}

    train_ids = sorted(
        row["id"] for row in rows if scenario_split[row["scenario_id"]] == TRAIN_SPLIT
    )
    eval_ids = sorted(row["id"] for row in rows if scenario_split[row["scenario_id"]] == EVAL_SPLIT)
    split_hash = hashlib.sha256(
        json.dumps(scenario_split, sort_keys=True).encode("utf-8")
    ).hexdigest()

    return {
        "train_ids": train_ids,
        "eval_ids": eval_ids,
        "scenario_split": scenario_split,
        "split_hash": split_hash,
        "train_percent_target": TRAIN_PERCENT,
    }


def write_split(path: Path, split: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(split, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_split(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_rows(
    rows: list[dict[str, Any]], split: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition ``rows`` into ``(train_rows, eval_rows)`` per ``split``."""
    train_ids = set(split["train_ids"])
    eval_ids = set(split["eval_ids"])
    train_rows = [row for row in rows if row["id"] in train_ids]
    eval_rows = [row for row in rows if row["id"] in eval_ids]
    return train_rows, eval_rows


def normalize_text(text: str) -> str:
    text = text.lower()
    text = _NON_ALNUM_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def word_ngrams(text: str, n: int = NGRAM_SIZE) -> set[tuple[str, ...]]:
    words = normalize_text(text).split()
    if not words:
        return set()
    if len(words) < n:
        return {tuple(words)}
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def check_no_leakage(rows: list[dict[str, Any]], split: dict[str, Any]) -> None:
    """Raise :class:`LeakageError` if the split leaks information across sides.

    Checks, in order:

    1. a script id present in both ``train_ids`` and ``eval_ids``;
    2. a scenario id present on both sides of ``scenario_split``'s implied
       partition (i.e. two rows sharing a ``scenario_id`` land in different
       splits);
    3. two scripts, one per split, whose normalized text is identical or
       whose word 5-gram Jaccard similarity is >= 0.8.
    """
    train_ids = set(split["train_ids"])
    eval_ids = set(split["eval_ids"])

    shared_ids = train_ids & eval_ids
    if shared_ids:
        raise LeakageError(f"script id(s) present in both splits: {sorted(shared_ids)}")

    by_id = {row["id"]: row for row in rows}
    scenario_sides: dict[str, set[str]] = {}
    for script_id, side in [(sid, TRAIN_SPLIT) for sid in train_ids] + [
        (sid, EVAL_SPLIT) for sid in eval_ids
    ]:
        row = by_id.get(script_id)
        if row is None:
            continue
        scenario_sides.setdefault(row["scenario_id"], set()).add(side)

    leaked_scenarios = sorted(sid for sid, sides in scenario_sides.items() if len(sides) > 1)
    if leaked_scenarios:
        raise LeakageError(f"scenario id(s) present in both splits: {leaked_scenarios}")

    train_rows, eval_rows = split_rows(rows, split)
    eval_normalized = [(row["id"], normalize_text(row["text"])) for row in eval_rows]
    eval_ngrams = [(row["id"], word_ngrams(row["text"])) for row in eval_rows]

    for train_row in train_rows:
        train_norm = normalize_text(train_row["text"])
        train_ng = word_ngrams(train_row["text"])
        for eval_id, eval_norm in eval_normalized:
            if train_norm == eval_norm:
                raise LeakageError(
                    f"identical normalized text across splits: {train_row['id']!r} and {eval_id!r}"
                )
        for eval_id, eval_ng in eval_ngrams:
            sim = jaccard(train_ng, eval_ng)
            if sim >= JACCARD_LEAK_THRESHOLD:
                raise LeakageError(
                    f"near-duplicate text across splits ({sim:.2f} 5-gram Jaccard): "
                    f"{train_row['id']!r} and {eval_id!r}"
                )
