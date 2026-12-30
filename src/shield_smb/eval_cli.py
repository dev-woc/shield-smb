"""Baseline LFCC-GMM countermeasure evaluation (WAY-244).

    python -m shield_smb.eval_cli --root data/way244 --out results/way244 \\
        [--n-components 512] [--max-iter 10] [--max-frames-per-class 200000] \\
        [--seed 0] [--test-fraction 0.3]

Trains only on ASVspoof 2021 LA training-split speakers (a deterministic
speaker-disjoint split of this repo's *own* sample -- 2021 LA ships only an
eval set, there is no 2019-style train split here), pooled across all four
telephony codecs. Scores the held-out LA speakers, plus every In-the-Wild
clip as a separate out-of-domain comparison -- In-the-Wild is never used for
training. See docs/data-sources.md, "Baseline + eval (WAY-244)", for what
these numbers do and don't mean.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
import sklearn
import soundfile as sf

from shield_smb import features, metrics
from shield_smb.detector import DEFAULT_MAX_FRAMES_PER_CLASS, DEFAULT_MAX_ITER, LfccGmmDetector
from shield_smb.detector import DEFAULT_N_COMPONENTS as DETECTOR_DEFAULT_N_COMPONENTS
from shield_smb.eval_dataset import TELEPHONY_CODECS, Record, load_records, speaker_disjoint_split

LA_CORPUS = "asvspoof2021_la"
ITW_CORPUS = "in_the_wild"
DEFAULT_TEST_FRACTION = 0.3

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _extract_clip_features(path: Path) -> np.ndarray | None:
    try:
        signal, sr = sf.read(path, dtype="float64")
    except Exception:
        return None
    try:
        return features.extract_features(signal, sr)
    except ValueError:
        return None


def _extract_frames(records: list[Record]) -> tuple[np.ndarray, list[str]]:
    chunks = []
    skipped = []
    for r in records:
        feats = _extract_clip_features(r.wav_path)
        if feats is None:
            skipped.append(r.utt_id)
            continue
        chunks.append(feats)
    frames = np.concatenate(chunks, axis=0) if chunks else np.empty((0, 60))
    return frames, skipped


def _sha256_of_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception as exc:
        return f"unknown ({exc})"


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "soundfile": sf.__version__,
        "libsndfile": sf.__libsndfile_version__,
    }


def _eer_table(
    scores: np.ndarray, labels: list[str], conditions: list[str], expected: tuple[str, ...]
) -> dict[str, dict]:
    table = metrics.eer_by_condition(scores, labels, conditions)
    for cond in expected:
        table.setdefault(cond, {"n_bonafide": 0, "n_spoof": 0, "eer": None, "threshold": None})
    return table


def run(args: argparse.Namespace) -> int:
    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    la_records, la_dropped, la_hashes = load_records(root, [LA_CORPUS])
    itw_records, itw_dropped, itw_hashes = load_records(root, [ITW_CORPUS])
    manifest_hashes = {**la_hashes, **itw_hashes}

    if not la_records:
        print(f"no {LA_CORPUS} records found under {root}", file=sys.stderr)
        return 1
    if not itw_records:
        print(f"no {ITW_CORPUS} records found under {root}", file=sys.stderr)
        return 1

    split = speaker_disjoint_split(la_records, test_fraction=args.test_fraction, seed=args.seed)
    train_records = [r for r in la_records if split[r.speaker] == "train"]
    la_test_records = [r for r in la_records if split[r.speaker] == "test"]

    train_bona = [r for r in train_records if r.label == "bonafide"]
    train_spoof = [r for r in train_records if r.label == "spoof"]
    if not train_bona or not train_spoof:
        print("training set is missing bonafide or spoof clips", file=sys.stderr)
        return 1

    la_test_bona = [r for r in la_test_records if r.label == "bonafide"]
    la_test_spoof = [r for r in la_test_records if r.label == "spoof"]
    if not la_test_bona or not la_test_spoof:
        print(f"{LA_CORPUS} held-out test set is missing bonafide or spoof clips", file=sys.stderr)
        return 1

    itw_bona = [r for r in itw_records if r.label == "bonafide"]
    itw_spoof = [r for r in itw_records if r.label == "spoof"]
    if not itw_bona or not itw_spoof:
        print(f"{ITW_CORPUS} test set is missing bonafide or spoof clips", file=sys.stderr)
        return 1

    bona_frames, skipped_train_bona = _extract_frames(train_bona)
    spoof_frames, skipped_train_spoof = _extract_frames(train_spoof)
    if bona_frames.shape[0] == 0 or spoof_frames.shape[0] == 0:
        print("training set produced no usable frames for one of the classes", file=sys.stderr)
        return 1

    detector = LfccGmmDetector(
        n_components=args.n_components,
        max_iter=args.max_iter,
        max_frames_per_class=args.max_frames_per_class,
        seed=args.seed,
    )
    detector.fit(bona_frames, spoof_frames)

    test_records = la_test_records + itw_records
    rows: list[dict] = []
    skipped_test: list[str] = []
    for r in test_records:
        feats = _extract_clip_features(r.wav_path)
        if feats is None:
            skipped_test.append(r.utt_id)
            continue
        score = detector.score(feats)
        rows.append(
            {
                "utt_id": r.utt_id,
                "corpus": r.corpus,
                "telephony_codec": r.telephony_codec,
                "source_codec": r.source_codec,
                "label": r.label,
                "score": score,
            }
        )

    scores_csv_path = out / "scores.csv"
    with scores_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["utt_id", "corpus", "telephony_codec", "source_codec", "label", "score"]
        )
        writer.writeheader()
        writer.writerows(rows)

    scores_arr = np.array([r["score"] for r in rows], dtype=np.float64)
    labels = [r["label"] for r in rows]
    corpora = [r["corpus"] for r in rows]
    telephony_codecs = [r["telephony_codec"] for r in rows]
    source_codecs = [r["source_codec"] for r in rows]

    overall = {}
    per_corpus = {}
    for corpus in (LA_CORPUS, ITW_CORPUS):
        mask = np.array([c == corpus for c in corpora])
        bona = scores_arr[mask & np.array([label == "bonafide" for label in labels])]
        spoof = scores_arr[mask & np.array([label == "spoof" for label in labels])]
        if bona.size and spoof.size:
            eer, threshold = metrics.compute_eer(bona, spoof)
        else:
            eer, threshold = None, None
        overall[corpus] = {
            "eer": eer,
            "threshold": threshold,
            "n_bonafide": int(bona.size),
            "n_spoof": int(spoof.size),
        }

        corpus_indices = [i for i, c in enumerate(corpora) if c == corpus]
        corpus_scores = scores_arr[corpus_indices]
        corpus_labels = [labels[i] for i in corpus_indices]
        corpus_telephony = [telephony_codecs[i] for i in corpus_indices]
        by_telephony_codec = _eer_table(
            corpus_scores, corpus_labels, corpus_telephony, TELEPHONY_CODECS
        )
        per_corpus[corpus] = {"by_telephony_codec": by_telephony_codec}

    la_indices = [i for i, c in enumerate(corpora) if c == LA_CORPUS]
    la_source_codecs = [source_codecs[i] for i in la_indices]
    per_corpus[LA_CORPUS]["by_source_codec"] = metrics.eer_by_condition(
        scores_arr[la_indices], [labels[i] for i in la_indices], la_source_codecs
    )

    results = {
        "command": "python -m shield_smb.eval_cli " + " ".join(sys.argv[1:]),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit(),
        "versions": _versions(),
        "hyperparameters": {
            "n_components_requested": args.n_components,
            "n_components_bonafide_used": detector.n_components_bonafide_,
            "n_components_spoof_used": detector.n_components_spoof_,
            "max_iter": args.max_iter,
            "max_frames_per_class": args.max_frames_per_class,
            "seed": args.seed,
            "test_fraction": args.test_fraction,
        },
        "counts": {
            "la_total_records": len(la_records),
            "la_dropped_missing_label": la_dropped,
            "itw_total_records": len(itw_records),
            "itw_dropped_missing_label": itw_dropped,
            "train_speakers": len({r.speaker for r in train_records}),
            "la_test_speakers": len({r.speaker for r in la_test_records}),
            "n_train_bonafide_clips": len(train_bona),
            "n_train_spoof_clips": len(train_spoof),
            "n_train_bonafide_frames": int(bona_frames.shape[0]),
            "n_train_spoof_frames": int(spoof_frames.shape[0]),
            "skipped_train_bonafide_clips": skipped_train_bona,
            "skipped_train_spoof_clips": skipped_train_spoof,
            "skipped_test_clips": skipped_test,
            "n_test_rows": len(rows),
        },
        "overall": overall,
        LA_CORPUS: per_corpus[LA_CORPUS],
        ITW_CORPUS: per_corpus[ITW_CORPUS],
        "manifest_sha256": manifest_hashes,
        "scores_csv_sha256": _sha256_of_file(scores_csv_path),
    }

    results_json_path = out / "results.json"
    results_json_path.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")

    results_md_path = out / "results.md"
    results_md_path.write_text(render_markdown(results), encoding="utf-8")

    return 0


def _fmt_eer(entry: dict) -> str:
    if entry.get("eer") is None:
        return "n/a"
    return f"{entry['eer']:.4f}"


def render_markdown(results: dict) -> str:
    lines = [
        "# WAY-244 baseline LFCC-GMM evaluation results",
        "",
        "**Auto-generated by `shield_smb.eval_cli` -- do not hand-edit.**",
        "",
        f"- Command: `{results['command']}`",
        f"- Timestamp (UTC): {results['timestamp_utc']}",
        f"- Git commit: {results['git_commit']}",
        "",
        "## Versions",
        "",
    ]
    for name, version in sorted(results["versions"].items()):
        lines.append(f"- {name}: {version}")
    lines += ["", "## Hyperparameters", ""]
    for key, value in sorted(results["hyperparameters"].items()):
        lines.append(f"- {key}: {value}")
    lines += ["", "## Counts", ""]
    for key, value in sorted(results["counts"].items()):
        if isinstance(value, list):
            lines.append(f"- {key}: {len(value)}")
        else:
            lines.append(f"- {key}: {value}")

    lines += [
        "",
        "## Overall EER",
        "",
        "| corpus | EER | threshold | n_bonafide | n_spoof |",
        "|---|---|---|---|---|",
    ]
    for corpus, entry in results["overall"].items():
        threshold = "n/a" if entry["threshold"] is None else f"{entry['threshold']:.4f}"
        lines.append(
            f"| {corpus} | {_fmt_eer(entry)} | {threshold} | "
            f"{entry['n_bonafide']} | {entry['n_spoof']} |"
        )

    for corpus in (LA_CORPUS, ITW_CORPUS):
        lines += [
            "",
            f"## {corpus}: EER by telephony codec",
            "",
            "| codec | EER | threshold | n_bonafide | n_spoof |",
            "|---|---|---|---|---|",
        ]
        for codec, entry in results[corpus]["by_telephony_codec"].items():
            threshold = "n/a" if entry["threshold"] is None else f"{entry['threshold']:.4f}"
            lines.append(
                f"| {codec} | {_fmt_eer(entry)} | {threshold} | "
                f"{entry['n_bonafide']} | {entry['n_spoof']} |"
            )

    if "by_source_codec" in results.get(LA_CORPUS, {}):
        lines += [
            "",
            f"## {LA_CORPUS}: EER by source (original ASVspoof) codec",
            "",
            "| codec | EER | threshold | n_bonafide | n_spoof |",
            "|---|---|---|---|---|",
        ]
        for codec, entry in results[LA_CORPUS]["by_source_codec"].items():
            threshold = "n/a" if entry["threshold"] is None else f"{entry['threshold']:.4f}"
            lines.append(
                f"| {codec or '(empty)'} | {_fmt_eer(entry)} | {threshold} | "
                f"{entry['n_bonafide']} | {entry['n_spoof']} |"
            )

    lines += [
        "",
        "## Provenance",
        "",
        f"- scores.csv sha256: `{results['scores_csv_sha256']}`",
        "- manifest sha256s:",
    ]
    for path, sha in sorted(results["manifest_sha256"].items()):
        lines.append(f"  - `{path}`: `{sha}`")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m shield_smb.eval_cli")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n-components", type=int, default=DETECTOR_DEFAULT_N_COMPONENTS)
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    parser.add_argument("--max-frames-per-class", type=int, default=DEFAULT_MAX_FRAMES_PER_CLASS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test-fraction", type=float, default=DEFAULT_TEST_FRACTION)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
