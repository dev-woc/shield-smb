"""Batch telephone-band degradation CLI.

    python -m shield_smb.telephony_cli --input DIR --output DIR \\
        --codec {none,g711_ulaw,g711_alaw,gsm_fr,all} [--allow-precoded]

Walks ``--input`` recursively, degrades every audio file found with
:func:`shield_smb.telephony.degrade`, and writes 8 kHz PCM_16 WAVs to
``<output>/<codec>/<corpus_id>/<relative path>.wav`` (preserving the input's
relative directory structure), where ``corpus_id`` is the name of
``--input``'s parent directory -- matching the documented layout where
``--input`` points at ``<root>/raw/<corpus_id>/extracted``. A manifest.json
recording source/output SHA-256 hashes and the codec is written alongside
each codec's output.

ASVspoof 2021 LA and DF eval sets already contain codec-processed trials
(metadata.csv's codec column: "none" for LA / "nocodec" for DF means clean).
When metadata.csv is available, only clean rows are processed by default, to
avoid double-coding an already-coded trial; pass --allow-precoded to include
the rest anyway. Rows with unknown codec status (no codec column recorded, or
a corpus with no meaningful codec field) are still processed, with a warning.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import soundfile as sf

from shield_smb.telephony import CODECS, degrade

AUDIO_EXTENSIONS = frozenset({".wav", ".flac"})
CLEAN_CODEC_VALUES = {"asvspoof2021_la": "none", "asvspoof2021_df": "nocodec"}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _discover_audio_files(input_dir: Path, metadata: dict[str, tuple[str, str]]) -> list[Path]:
    """List audio files to process.

    When metadata.csv is available, its listed paths are the authoritative
    file list (this also means filesystem debris that was never written into
    metadata.csv -- e.g. a sample-mode member that failed decodability
    verification during fetch -- is never picked up). Otherwise, falls back
    to walking --input for known audio extensions.
    """
    if metadata:
        return sorted(
            input_dir / relpath for relpath in metadata if (input_dir / relpath).is_file()
        )
    return sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def _load_metadata(input_dir: Path) -> dict[str, tuple[str, str]]:
    metadata_csv = input_dir.parent / "metadata.csv"
    lookup: dict[str, tuple[str, str]] = {}
    if not metadata_csv.exists():
        return lookup
    with metadata_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lookup[row["path"]] = (row["codec"], row["source_corpus"])
    return lookup


def _filter_decision(
    relpath: str, metadata: dict[str, tuple[str, str]], allow_precoded: bool
) -> tuple[bool, str | None]:
    """Decide whether to process ``relpath``, and an optional warning/info message.

    A "codec status unknown" warning is returned (file is still processed)
    whenever the codec can't actually be determined: no metadata entry for
    this path (including when there is no metadata.csv at all, so every
    entry is missing), a blank codec value, or a corpus with no known clean
    codec value to compare against.
    """
    entry = metadata.get(relpath)
    if entry is None:
        return True, f"codec status unknown for {relpath} (no metadata entry)"
    codec, source_corpus = entry
    clean_value = CLEAN_CODEC_VALUES.get(source_corpus)
    if clean_value is None:
        return (
            True,
            f"codec status unknown for {source_corpus} trial {relpath} (no known clean value)",
        )
    if codec == clean_value:
        return True, None
    if codec == "":
        return True, f"codec status unknown for {source_corpus} trial {relpath} (blank codec)"
    if allow_precoded:
        return True, f"including precoded trial {relpath} (codec={codec}) due to --allow-precoded"
    return (
        False,
        f"skipping precoded trial {relpath} (codec={codec}); pass --allow-precoded to include",
    )


def run(input_dir: Path, output_dir: Path, codecs: list[str], allow_precoded: bool) -> int:
    metadata = _load_metadata(input_dir)
    audio_files = _discover_audio_files(input_dir, metadata)
    if not audio_files:
        print(f"no audio files found under {input_dir}", file=sys.stderr)
        return 1

    corpus_id = input_dir.resolve().parent.name

    # The filter decision doesn't depend on the codec, so run it once: with
    # --codec all this means each message is printed once, not four times.
    decisions: dict[str, tuple[bool, str | None]] = {}
    for audio_path in audio_files:
        relpath = str(audio_path.relative_to(input_dir))
        decision = _filter_decision(relpath, metadata, allow_precoded)
        decisions[relpath] = decision
        if decision[1]:
            print(decision[1], file=sys.stderr)

    skipped_precoded_count = sum(1 for process, _ in decisions.values() if not process)
    unknown_codec_status_count = sum(
        1 for _, message in decisions.values() if message and "codec status unknown" in message
    )

    any_codec_empty_with_failures = False

    for codec in codecs:
        codec_dir = output_dir / codec / corpus_id
        manifest_entries = []
        skipped_undecodable = []
        processed = 0
        for audio_path in audio_files:
            relpath = str(audio_path.relative_to(input_dir))
            process, _ = decisions[relpath]
            if not process:
                continue

            source_bytes = audio_path.read_bytes()
            try:
                data, sr = sf.read(audio_path, dtype="float64")
            except sf.SoundFileError as exc:
                print(f"[{codec}] skipping undecodable file {relpath}: {exc}", file=sys.stderr)
                skipped_undecodable.append(
                    {
                        "source_path": relpath,
                        "source_sha256": _sha256_bytes(source_bytes),
                        "error": str(exc),
                    }
                )
                continue

            try:
                degraded, out_sr = degrade(data, sr, codec)
            except ValueError as exc:
                print(f"[{codec}] skipping undecodable file {relpath}: {exc}", file=sys.stderr)
                skipped_undecodable.append(
                    {
                        "source_path": relpath,
                        "source_sha256": _sha256_bytes(source_bytes),
                        "error": str(exc),
                    }
                )
                continue

            out_path = codec_dir / Path(relpath).with_suffix(".wav")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(out_path, degraded, out_sr, subtype="PCM_16")

            manifest_entries.append(
                {
                    "source_path": relpath,
                    "output_path": str(out_path.relative_to(codec_dir)),
                    "codec": codec,
                    "source_sha256": _sha256_bytes(source_bytes),
                    "output_sha256": _sha256_bytes(out_path.read_bytes()),
                    "sample_rate": out_sr,
                }
            )
            processed += 1

        codec_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = codec_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "corpus_id": corpus_id,
                    "codec": codec,
                    "allow_precoded": allow_precoded,
                    "input_dir": str(input_dir),
                    "processed": processed,
                    "files": manifest_entries,
                    "skipped_undecodable": skipped_undecodable,
                    "skipped_undecodable_count": len(skipped_undecodable),
                    "skipped_precoded_count": skipped_precoded_count,
                    "unknown_codec_status_count": unknown_codec_status_count,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"[{codec}] wrote {processed} files to {codec_dir} "
            f"(skipped {len(skipped_undecodable)} undecodable, "
            f"{skipped_precoded_count} precoded, "
            f"{unknown_codec_status_count} unknown-codec-status)"
        )

        if processed == 0 and skipped_undecodable:
            any_codec_empty_with_failures = True

    return 1 if any_codec_empty_with_failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m shield_smb.telephony_cli")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--codec", required=True, choices=[*CODECS, "all"])
    parser.add_argument("--allow-precoded", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    codecs = list(CODECS) if args.codec == "all" else [args.codec]
    return run(args.input, args.output, codecs, args.allow_precoded)


if __name__ == "__main__":
    raise SystemExit(main())
