"""Tests for shield_smb.intent.split: determinism, no scenario overlap, leakage checks."""

from __future__ import annotations

import pytest

from shield_smb.intent.split import (
    LeakageError,
    check_no_leakage,
    compute_split,
    split_rows,
)


def _rows() -> list[dict]:
    return [
        {"id": "a_v1", "scenario_id": "a", "label": "scam", "text": "Send the wire right now"},
        {"id": "a_v2", "scenario_id": "a", "label": "scam", "text": "Send the wire immediately"},
        {"id": "b_v1", "scenario_id": "b", "label": "legit", "text": "Call to confirm delivery"},
        {"id": "b_v2", "scenario_id": "b", "label": "legit", "text": "Call to confirm shipment"},
        {"id": "c_v1", "scenario_id": "c", "label": "scam", "text": "This is the CEO, gift cards"},
        {"id": "d_v1", "scenario_id": "d", "label": "legit", "text": "Routine invoice reminder"},
    ]


def test_split_is_deterministic():
    rows = _rows()
    split_a = compute_split(rows)
    split_b = compute_split(rows)
    assert split_a == split_b
    assert split_a["split_hash"] == split_b["split_hash"]


def test_no_scenario_overlap_between_splits():
    rows = _rows()
    split = compute_split(rows)
    train_rows, eval_rows = split_rows(rows, split)
    train_scenarios = {row["scenario_id"] for row in train_rows}
    eval_scenarios = {row["scenario_id"] for row in eval_rows}
    assert train_scenarios.isdisjoint(eval_scenarios)
    # Every row ends up on exactly one side.
    assert len(train_rows) + len(eval_rows) == len(rows)


def test_check_no_leakage_passes_on_clean_split():
    rows = _rows()
    split = compute_split(rows)
    check_no_leakage(rows, split)  # must not raise


def test_check_no_leakage_catches_shared_script_id():
    rows = _rows()
    split = compute_split(rows)
    bad_split = dict(split)
    bad_split["eval_ids"] = [*split["eval_ids"], split["train_ids"][0]]
    with pytest.raises(LeakageError):
        check_no_leakage(rows, bad_split)


def test_check_no_leakage_catches_injected_near_duplicate():
    rows = _rows()
    split = compute_split(rows)
    train_rows, eval_rows = split_rows(rows, split)
    assert train_rows and eval_rows

    # Inject an exact duplicate of an eval script's text into train, under a
    # brand new scenario id (so it isn't a scenario-overlap violation).
    duplicate_text = eval_rows[0]["text"]
    injected_rows = [
        *rows,
        {
            "id": "injected_dup",
            "scenario_id": "injected_scenario",
            "label": eval_rows[0]["label"],
            "text": duplicate_text,
        },
    ]
    injected_split = dict(split)
    injected_split["train_ids"] = [*split["train_ids"], "injected_dup"]

    with pytest.raises(LeakageError):
        check_no_leakage(injected_rows, injected_split)
