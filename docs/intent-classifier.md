# Transcript intent / scam-pattern classifier (M4)

A logistic-regression classifier that scores a call transcript's risk of
being a social-engineering scam, using a hand-written per-tactic phrase
lexicon (urgency, payment_redirection, secrecy, authority) stacked with
word 1-2-gram TF-IDF. It lives in `shield_smb.intent`
(`src/shield_smb/intent/`).

**The lexicon is audited against train-split scripts only.** Every phrase in
`TACTIC_LEXICON` must match, with a `\b`-bounded regex, at least one script
text from a train-split scenario (`tests/test_intent_lexicon.py` enforces
this). A phrase that only appears in eval-split scripts would leak eval
signal into a feature that looks like hand-written prior knowledge; matching
is also word-boundary-only (`re.escape(phrase)` wrapped in `\b...\b`), not
substring, so a lexicon phrase can't match inside an unrelated longer word.

**The classifier is trained and evaluated on what faster-whisper actually
transcribes after a clip is pushed through telephone-band degradation
(`shield_smb.telephony.degrade`), not on the original script text.** Raw
script text is reported too, as an upper bound, but the whisper condition is
the headline result everywhere in this doc and in the committed JSON.

## Why synthetic audio

Training this on real call recordings isn't possible here (no real
recordings or real-person voice cloning without documented consent -- see
the repo's Boundaries section). Instead, every row of
[`scripts/intent_corpus/scripts.jsonl`](../scripts/intent_corpus/README.md)
is a hand-written, fictional-company call script, synthesized to speech with
the offline Piper TTS voice `en_US-ljspeech-medium` (trained on the
public-domain LJ Speech dataset -- see that file for why
`en_US-lessac-medium` is not used instead).

## Pipeline

```
script text --(Piper TTS, en_US-ljspeech-medium)--> 22.05kHz wav
          --(shield_smb.telephony.degrade, codec=g711_ulaw)--> 8kHz phone-band
          --(scipy.signal.resample_poly(x, 2, 1))--> 16kHz
          --(faster-whisper, small.en, int8 CPU)--> transcript text
          --(shield_smb.intent.classifier.IntentClassifier)--> risk_score in [0,1]
```

## Commands

Piper and faster-whisper are in the optional `asr` dependency group (not
installed by CI):

```
uv sync --group asr
export SHIELD_SMB_PIPER_VOICE=models/piper/en_US-ljspeech-medium.onnx  # or pass --voice
python -m piper_tts.download_voices en_US-ljspeech-medium  # downloads to cwd; move into models/piper/

# Full pipeline for one codec:
uv run python -m shield_smb.intent run-all --codec g711_ulaw --condition whisper  # or raw

# Or step by step:
uv run python -m shield_smb.intent synthesize
uv run python -m shield_smb.intent transcribe --codec g711_ulaw
uv run python -m shield_smb.intent train --codec g711_ulaw
uv run python -m shield_smb.intent eval --codec g711_ulaw
```

`eval` runs `shield_smb.intent.split.check_no_leakage()` first and refuses to
write results if the train/eval split is not clean (see
[SPLIT.md](../scripts/intent_corpus/SPLIT.md)). It writes
`results/intent/eval_<codec>.json` and
`results/intent/predictions_<codec>.csv`, which are the only artifacts this
pipeline commits -- generated audio, models and transcripts under `data/`
and `models/` are gitignored and never committed.

## Measured results (codec: g711_ulaw)

Copied verbatim from the committed
[`results/intent/eval_g711_ulaw.json`](../results/intent/eval_g711_ulaw.json)
(whisper model `small.en`, piper voice `en_US-ljspeech-medium`, split hash
`870f9d62d4c9092ef77b463d1075cf59d61561a42ef78916fef6c65db1593ba4`,
n_train=88, n_eval=40):

| Condition | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Whisper transcript (headline) | 1.000 | 0.786 | 0.880 | 0.982 |
| Raw script text (upper bound) | 0.957 | 0.786 | 0.863 | 0.982 |

Whisper-condition confusion matrix: TN=12, FP=0, FN=6, TP=22.

Per-tactic recall on scam eval scripts (whisper condition): urgency 0.917,
secrecy 1.000, payment_redirection 0.750, authority 0.750.

**The lexicon was rebuilt from train-split scripts only** (see "Why synthetic
audio" note above and `tests/test_intent_lexicon.py`): `"sheriff"` and
`"police department"` were dropped because they only ever appear in the
eval-only `law_enforcement_impersonation` scenario, and several other
phrases (`"wire transfer"`, `"wire the"`, `"prepaid card"`, `"dont tell"`,
`"keep this confidential"`, `"before the end of the day"`) were dropped for
having zero matches anywhere in the train split. Matching also switched from
substring (`str.count`/`in`) to word-boundary regexes. The previous numbers
on this doc's earlier revision were higher partly because those two
eval-only terms let the raw-script-text condition catch
`law_enforcement_impersonation` eval rows for free; the whisper (headline)
condition is unaffected because Whisper's transcriptions of the affected
clips didn't depend on those terms either way.

### No-codec comparison

Copied verbatim from the committed
[`results/intent/eval_none.json`](../results/intent/eval_none.json) (same
corpus, split and whisper model; `codec: "none"` skips the G.711 mu-law
round trip but still applies the 8kHz/300-3400Hz telephone-band
resample+filter):

| Condition | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Whisper transcript (headline) | 1.000 | 0.786 | 0.880 | 0.982 |

Identical to the `g711_ulaw` headline numbers above -- on this small,
synthetic set, the band-limit/resample step dominates and the G.711 codec
round trip itself doesn't change which clips Whisper mis-transcribes.

## Limits

- **One TTS voice.** All audio comes from a single Piper voice
  (`en_US-ljspeech-medium`); real callers' prosody, accents and background
  noise are not represented.
- **Small synthetic set.** 128 scripts across 32 scenarios, split ~70/30 by
  scenario -- 40 eval rows is a small enough held-out set that single-digit
  changes in false negatives swing recall by several points.
- **Synthetic text inflates separability.** The scam/legit scripts were
  written with each tactic in mind, so the lexicon features are unusually
  clean compared to how a real scam call might hedge, trail off, or mix
  tactics with genuine conversation. Real-world precision/recall are very
  unlikely to match the numbers above.
- **Hard negatives are also hand-written**, not real recordings of real
  vendor/bank/CEO calls, so they test "does the classifier fall for a script
  resembling a known false-positive risk" rather than "does it fall for an
  actual legitimate call."
