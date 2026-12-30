# shield-smb 🛡️

Real-time detection of voice-cloned and AI-driven social-engineering phone
calls aimed at small businesses (fake boss/vendor payment requests,
account-takeover pretexting).

NSF SBIR candidate project (Cybersecurity & Authentication: personal
authentication and data integrity). See [docs/PRD.md](docs/PRD.md) for the
full problem statement, scope, stack, data sources, risks and milestones.

## Status

Repo scaffold (uv project, pytest, ruff, CI), dataset ingestion and
telephone-band degradation (M2), and a transcript intent / scam-pattern
classifier evaluated on synthetic TTS-through-Whisper transcripts (M4) are in
place; the voice/audio detector itself is not written yet. See
[docs/data-sources.md](docs/data-sources.md) for corpus licences, commands
and a verified real-data run, and [docs/intent-classifier.md](docs/intent-classifier.md)
for the intent classifier's pipeline and measured numbers. Build order and
open questions are tracked in Linear (team WAY) and posted in the project's
Discord channel.

## Development

```
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Dataset ingestion and telephone-band degradation

```
# List known corpora and their licences.
uv run python -m shield_smb.corpora list

# Download (or --sample N without a full download), extract and normalise one.
uv run python -m shield_smb.corpora fetch <corpus_id> [--sample N] --accept-license

# Degrade extracted audio to 8 kHz telephone band under a given codec.
uv run python -m shield_smb.telephony_cli --input data/raw/<corpus_id>/extracted \
    --output data/telephone --codec {none,g711_ulaw,g711_alaw,gsm_fr,all}
```

See [docs/data-sources.md](docs/data-sources.md) for the full corpus list,
licences (including an unresolved In-the-Wild commercial-use question and an
ASVspoof 2021 DF licence conflict that both need a human decision), directory
layout, and a verified run's actual file counts/sizes.

## Transcript intent / scam-pattern classifier

```
# Classifier + eval harness only (no TTS/ASR needed):
uv run python -m shield_smb.intent eval --codec g711_ulaw

# Full pipeline, needs the optional asr group (piper-tts + faster-whisper):
uv sync --group asr
uv run python -m shield_smb.intent run-all --codec g711_ulaw
```

Trained and evaluated on synthetic, hand-written call scripts spoken by an
offline Piper voice, degraded to telephone band, and transcribed with
faster-whisper -- the classifier never sees the original script text at
train or eval time. See [docs/intent-classifier.md](docs/intent-classifier.md)
for the pipeline, commands, measured precision/recall/F1/ROC-AUC (copied
verbatim from `results/intent/eval_g711_ulaw.json`), and the limits of a
small, single-voice, synthetic corpus.

## Stack (planned)

- Python (uv), PyTorch, faster-whisper for the detection pipeline.
- Next.js on Vercel + Neon (Postgres) for the eventual web demo.
- LLM calls via the house CliProxyAPI pool.

## Boundaries

No real call recordings or real-person voice cloning without explicit,
documented consent. Only licensed/public datasets and synthetic voices.
No unmeasured metric is ever reported as measured.
