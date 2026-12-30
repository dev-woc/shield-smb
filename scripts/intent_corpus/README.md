# Intent corpus

`scripts.jsonl` is a synthetic corpus of short call scripts used to train and
evaluate the transcript intent / scam-pattern classifier
(`shield_smb.intent`). Every row has:

- `id`: unique script id (`<scenario_id>_v<n>`).
- `scenario_id`: the underlying call scenario this script is a variant of.
- `label`: `"scam"` or `"legit"`.
- `tactics`: a subset of `urgency`, `payment_redirection`, `secrecy`,
  `authority` that the script uses (empty for legit scripts).
- `text`: the script itself.

## How it was written

All scripts are **hand-written** by the project team, in
[`generate_corpus.py`](generate_corpus.py): each scenario is a hand-written
template with fictional names, companies and dollar amounts filled in by
substitution to produce a few phrasing variants. No real person, real
company, real phone number or real call transcript was used anywhere in this
corpus -- every name (e.g. "Karen Walsh", "Alder Peak Logistics") is
invented, and any resemblance to a real person or company is coincidental.

Run `python3 generate_corpus.py` from this directory (or
`scripts/intent_corpus/`) to regenerate `scripts.jsonl` deterministically.

The corpus deliberately includes **hard negatives** -- legitimate calls that
superficially resemble the scam scenarios above them, named directly after
the false-positive risk in [docs/PRD.md](../../docs/PRD.md) §7:

- `real_vendor_urgent_delivery`: a real vendor call with genuine time
  pressure, but no payment redirection.
- `bank_detail_change_verified`: a real bank-detail change made through a
  stated verification step (calling back a number from an independent
  source), not the scam pattern of blindly redirecting payment.
- `ceo_meeting_request` / `real_ceo_urgent_decision`: an actual CEO asking
  for a meeting, or for a genuinely urgent operational decision, with no
  payment-redirection or secrecy element.
- `bank_fraud_real_verification`: a real bank fraud team that explicitly
  tells the caller to hang up and call the number on their card, rather than
  asking for card details over the call.

## License

These scripts are original text written for this project. They are
released under the same license as the rest of this repository and may be
used, modified and redistributed as part of it.

## Audio

Scripts are synthesized to speech with the offline Piper TTS voice
`en_US-ljspeech-medium` (trained on the public-domain LJ Speech dataset),
degraded to telephone band via `shield_smb.telephony.degrade`, and
transcribed with faster-whisper. See
[docs/intent-classifier.md](../../docs/intent-classifier.md) for the full
pipeline and commands. Generated audio and transcripts are never committed
(`data/` is gitignored); only the corpus, the split, and the final
`results/intent/*.json`/`*.csv` artifacts are.

See [SPLIT.md](SPLIT.md) for how scripts are assigned to train/eval.
