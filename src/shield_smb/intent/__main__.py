"""CLI: synthesize TTS audio, transcribe it, train and evaluate the intent classifier.

    python -m shield_smb.intent synthesize [--voice PATH] [--out-dir DIR]
    python -m shield_smb.intent transcribe [--codec {none,g711_ulaw,g711_alaw,gsm_fr}]
        [--whisper-model NAME] [--audio-dir DIR]
    python -m shield_smb.intent train --condition {raw,whisper} [--codec ...]
    python -m shield_smb.intent eval [--codec ...] [--whisper-model NAME]
    python -m shield_smb.intent run-all [--codec ...] [--whisper-model NAME] [--voice PATH]

``synthesize`` and ``transcribe`` need the optional ``asr`` dependency group
(``uv sync --group asr``); ``train`` and ``eval`` do not. ``eval`` always runs
:func:`shield_smb.intent.split.check_no_leakage` first and refuses to
continue if the split is not clean.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from shield_smb.intent import transcribe as transcribe_mod
from shield_smb.intent import tts as tts_mod
from shield_smb.intent.classifier import TACTIC_ORDER, IntentClassifier
from shield_smb.intent.split import (
    check_no_leakage,
    compute_split,
    load_scripts,
    load_split,
    split_rows,
    write_split,
)
from shield_smb.telephony import CODECS

REPO_ROOT = Path(__file__).resolve().parents[3]
CORPUS_PATH = REPO_ROOT / "scripts" / "intent_corpus" / "scripts.jsonl"
SPLIT_PATH = REPO_ROOT / "scripts" / "intent_corpus" / "split.json"
TTS_DIR = REPO_ROOT / "data" / "intent" / "tts"
RESULTS_DIR = REPO_ROOT / "results" / "intent"
PIPER_VOICE_NAME = "en_US-ljspeech-medium"
RAW_CONDITION = "raw"
WHISPER_CONDITION = "whisper"


def _load_or_compute_split() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = load_scripts(CORPUS_PATH)
    if SPLIT_PATH.exists():
        split = load_split(SPLIT_PATH)
    else:
        split = compute_split(rows)
        write_split(SPLIT_PATH, split)
    return rows, split


def cmd_synthesize(args: argparse.Namespace) -> int:
    rows, _split = _load_or_compute_split()
    voice_path = Path(args.voice) if args.voice else tts_mod.default_voice_path()
    out_dir = Path(args.out_dir)
    written = 0
    skipped = 0
    for row in rows:
        out_path = out_dir / f"{row['id']}.wav"
        if out_path.exists() and not args.force:
            skipped += 1
            continue
        tts_mod.synthesize(row["text"], out_path, voice_path=voice_path)
        written += 1
    print(f"synthesize: wrote {written} clips to {out_dir} (skipped {skipped} existing)")
    return 0


def cmd_transcribe(args: argparse.Namespace) -> int:
    rows, _split = _load_or_compute_split()
    audio_dir = Path(args.audio_dir)
    model = transcribe_mod.load_whisper_model(args.whisper_model, download_root=args.download_root)

    written = 0
    skipped = 0
    missing_audio = []
    for row in rows:
        audio_path = audio_dir / f"{row['id']}.wav"
        if not audio_path.exists():
            missing_audio.append(row["id"])
            continue
        cache_path = transcribe_mod.transcript_cache_path(row["id"], args.codec)
        audio_sha256 = transcribe_mod.sha256_of_file(audio_path)
        cached = transcribe_mod.read_transcript_cache(cache_path)
        if (
            cached is not None
            and cached.get("audio_sha256") == audio_sha256
            and cached.get("model_name") == args.whisper_model
            and cached.get("codec") == args.codec
            and not args.force
        ):
            skipped += 1
            continue
        text = transcribe_mod.transcribe(audio_path, model, codec=args.codec)
        transcribe_mod.write_transcript_cache(
            cache_path,
            text=text,
            model_name=args.whisper_model,
            codec=args.codec,
            audio_sha256=audio_sha256,
        )
        written += 1

    if missing_audio:
        print(
            f"transcribe: {len(missing_audio)} clip(s) missing under {audio_dir}; "
            "run `synthesize` first",
            file=sys.stderr,
        )
    print(f"transcribe: wrote {written} transcripts, skipped {skipped} already cached")
    return 1 if missing_audio else 0


def _condition_texts(rows: list[dict[str, Any]], condition: str, codec: str) -> dict[str, str]:
    if condition == RAW_CONDITION:
        return {row["id"]: row["text"] for row in rows}

    texts: dict[str, str] = {}
    missing: list[str] = []
    for row in rows:
        cache_path = transcribe_mod.transcript_cache_path(row["id"], codec)
        cached = transcribe_mod.read_transcript_cache(cache_path)
        if cached is None:
            missing.append(row["id"])
            continue
        texts[row["id"]] = cached["text"]
    if missing:
        raise RuntimeError(
            f"missing whisper transcripts (codec={codec!r}) for {len(missing)} id(s); "
            f"run `transcribe --codec {codec}` first. First few: {missing[:5]}"
        )
    return texts


def _fit_condition(
    train_rows: list[dict[str, Any]], condition: str, codec: str
) -> tuple[IntentClassifier, dict[str, str]]:
    texts_by_id = _condition_texts(train_rows, condition, codec)
    clf = IntentClassifier().fit(
        [texts_by_id[row["id"]] for row in train_rows],
        [row["label"] for row in train_rows],
    )
    return clf, texts_by_id


def _per_tactic_recall(
    eval_rows: list[dict[str, Any]], predictions_by_id: dict[str, str]
) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for tactic in TACTIC_ORDER:
        tagged = [row for row in eval_rows if row["label"] == "scam" and tactic in row["tactics"]]
        if not tagged:
            result[tactic] = None
            continue
        correct = sum(1 for row in tagged if predictions_by_id[row["id"]] == "scam")
        result[tactic] = correct / len(tagged)
    return result


def _evaluate_condition(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    condition: str,
    codec: str,
) -> dict[str, Any]:
    clf, eval_texts_by_id = _fit_condition(train_rows, condition, codec)
    eval_texts_by_id.update(_condition_texts(eval_rows, condition, codec))

    y_true = [1 if row["label"] == "scam" else 0 for row in eval_rows]
    scores = [clf.risk_score(eval_texts_by_id[row["id"]]) for row in eval_rows]
    predictions = ["scam" if s >= clf.threshold else "legit" for s in scores]
    y_pred = [1 if p == "scam" else 0 for p in predictions]
    predictions_by_id = {row["id"]: pred for row, pred in zip(eval_rows, predictions, strict=True)}

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": clf.threshold,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores) if len(set(y_true)) > 1 else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "per_tactic_recall": _per_tactic_recall(eval_rows, predictions_by_id),
        "predictions": [
            {
                "id": row["id"],
                "label": row["label"],
                "score": score,
                "prediction": pred,
            }
            for row, score, pred in zip(eval_rows, scores, predictions, strict=True)
        ],
    }


def cmd_train(args: argparse.Namespace) -> int:
    rows, split = _load_or_compute_split()
    train_rows, _eval_rows = split_rows(rows, split)
    clf, _texts = _fit_condition(train_rows, args.condition, args.codec)
    print(
        f"train: fit on {len(train_rows)} rows (condition={args.condition}, codec={args.codec}); "
        f"threshold={clf.threshold:.3f}"
    )
    return 0


def _package_versions() -> dict[str, str | None]:
    names = ["scikit-learn", "numpy", "scipy", "faster-whisper", "piper-tts"]
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return result.stdout.strip()


def _git_dirty() -> bool | None:
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return bool(result.stdout.strip())


def cmd_eval(args: argparse.Namespace) -> int:
    git_dirty = _git_dirty()
    rows, split = _load_or_compute_split()
    try:
        check_no_leakage(rows, split)
    except Exception as exc:  # noqa: BLE001 - surfaced to the user, not swallowed
        print(f"eval: refusing to continue, split is not clean: {exc}", file=sys.stderr)
        return 1

    train_rows, eval_rows = split_rows(rows, split)

    conditions: dict[str, dict[str, Any]] = {}
    for condition in (RAW_CONDITION, WHISPER_CONDITION):
        try:
            conditions[condition] = _evaluate_condition(
                train_rows, eval_rows, condition, args.codec
            )
        except RuntimeError as exc:
            if condition == RAW_CONDITION:
                raise
            print(f"eval: {exc}", file=sys.stderr)
            return 1

    headline = conditions[WHISPER_CONDITION]
    report = {
        "transcription_source": "faster-whisper",
        "whisper_model": args.whisper_model,
        "codec": args.codec,
        "piper_voice": PIPER_VOICE_NAME,
        "n_train": len(train_rows),
        "n_eval": len(eval_rows),
        "split_hash": split["split_hash"],
        "package_versions": _package_versions(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit(),
        "git_dirty": git_dirty,
        "conditions": {
            name: {k: v for k, v in result.items() if k != "predictions"}
            for name, result in conditions.items()
        },
        "precision": headline["precision"],
        "recall": headline["recall"],
        "f1": headline["f1"],
        "roc_auc": headline["roc_auc"],
        "confusion_matrix": headline["confusion_matrix"],
        "per_tactic_recall": headline["per_tactic_recall"],
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_path = RESULTS_DIR / f"eval_{args.codec}.json"
    eval_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    predictions_path = RESULTS_DIR / f"predictions_{args.codec}.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "label", "score", "prediction"])
        writer.writeheader()
        for row in headline["predictions"]:
            writer.writerow(row)

    print(f"eval: wrote {eval_path} and {predictions_path}")
    print(
        f"eval (whisper, codec={args.codec}): precision={headline['precision']:.3f} "
        f"recall={headline['recall']:.3f} f1={headline['f1']:.3f} "
        f"roc_auc={headline['roc_auc']}"
    )
    return 0


def cmd_run_all(args: argparse.Namespace) -> int:
    synth_rc = cmd_synthesize(args)
    if synth_rc != 0:
        return synth_rc
    transcribe_rc = cmd_transcribe(args)
    if transcribe_rc != 0:
        return transcribe_rc
    train_rc = cmd_train(args)
    if train_rc != 0:
        return train_rc
    return cmd_eval(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m shield_smb.intent")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common_asr_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--codec", choices=list(CODECS), default="g711_ulaw")
        p.add_argument("--whisper-model", default=transcribe_mod.DEFAULT_WHISPER_MODEL)
        p.add_argument("--voice", default=None)
        p.add_argument("--download-root", default=None)

    synth = sub.add_parser("synthesize", help="synthesize TTS audio for every script")
    synth.add_argument("--voice", default=None)
    synth.add_argument("--out-dir", default=str(TTS_DIR))
    synth.add_argument("--force", action="store_true")
    synth.set_defaults(func=cmd_synthesize)

    transcribe_p = sub.add_parser(
        "transcribe", help="transcribe synthesized audio via faster-whisper"
    )
    transcribe_p.add_argument("--codec", choices=list(CODECS), default="g711_ulaw")
    transcribe_p.add_argument("--whisper-model", default=transcribe_mod.DEFAULT_WHISPER_MODEL)
    transcribe_p.add_argument("--audio-dir", default=str(TTS_DIR))
    transcribe_p.add_argument("--download-root", default=None)
    transcribe_p.add_argument("--force", action="store_true")
    transcribe_p.set_defaults(func=cmd_transcribe)

    train = sub.add_parser("train", help="fit the classifier on the train split")
    train.add_argument(
        "--condition", choices=[RAW_CONDITION, WHISPER_CONDITION], default=WHISPER_CONDITION
    )
    train.add_argument("--codec", choices=list(CODECS), default="g711_ulaw")
    train.set_defaults(func=cmd_train)

    ev = sub.add_parser("eval", help="evaluate on the held-out split and write results/intent/*")
    ev.add_argument("--codec", choices=list(CODECS), default="g711_ulaw")
    ev.add_argument("--whisper-model", default=transcribe_mod.DEFAULT_WHISPER_MODEL)
    ev.set_defaults(func=cmd_eval)

    run_all = sub.add_parser("run-all", help="synthesize, transcribe, train and eval in sequence")
    add_common_asr_args(run_all)
    run_all.add_argument("--out-dir", default=str(TTS_DIR))
    run_all.add_argument("--audio-dir", default=str(TTS_DIR))
    run_all.add_argument("--force", action="store_true")
    run_all.add_argument(
        "--condition", choices=[RAW_CONDITION, WHISPER_CONDITION], default=WHISPER_CONDITION
    )
    run_all.set_defaults(func=cmd_run_all)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
