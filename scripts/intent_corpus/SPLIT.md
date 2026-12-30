# Train/eval split

`split.json` (generated and checked by `shield_smb.intent.split`) assigns
every row in `scripts.jsonl` to `train` or `eval`.

## Why scenario-level, not script-level

Every script is a hand-written variant of a `scenario_id` (e.g. four
different phrasings of the same CEO gift-card call). Splitting individual
scripts would put near-duplicate text on both sides of the split, so a model
could effectively memorize the eval set's phrasing from train -- the held-out
metrics would then measure memorization, not generalization. So the split is
computed **per scenario**: every variant of a scenario lands on the same
side.

## How the assignment is computed

For each `scenario_id`, `shield_smb.intent.split.assign_scenario_split`
hashes the id with SHA-256 and buckets it into `train` (first 70% of the
hash space) or `eval` (remaining 30%) -- `bucket = int(sha256_hex, 16) % 100`,
`train` if `bucket < 70`. This is deterministic: re-running
`shield_smb.intent.split.compute_split` over the same corpus always
reproduces the same `split.json` (and the same `split_hash` field, which is
itself a hash of the per-scenario assignment, recorded in
`results/intent/eval_*.json` so a result can be tied back to the exact split
that produced it).

## What `check_no_leakage` guards against

Run automatically by `python -m shield_smb.intent eval` before anything
else, and failing the run if violated:

1. a script id present in both `train_ids` and `eval_ids`;
2. a scenario id whose scripts ended up on both sides;
3. two scripts, one from each split, whose normalized text is identical or
   whose word 5-gram Jaccard similarity is >= 0.8 (catching near-duplicate
   phrasing across scenarios, not just within one).
