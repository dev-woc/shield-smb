"""CLI: list known corpora, and fetch (download + extract + normalise) one.

    python -m shield_smb.corpora list
    python -m shield_smb.corpora fetch <id> [--sample N] [--root PATH] --accept-license

Without ``--accept-license``, ``fetch`` prints the licence and exits non-zero
before making any network request.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import soundfile as sf

from shield_smb.corpora import download, registry
from shield_smb.corpora.protocols import (
    MetadataRow,
    count_missing_labels,
    merge_metadata,
    parse_asvspoof2019_la,
    parse_asvspoof2021_df_trial_metadata,
    parse_asvspoof2021_la_trial_metadata,
    parse_asvspoof2021_pa_trial_metadata,
    parse_in_the_wild_meta,
    write_metadata_csv,
)
from shield_smb.corpora.registry import Corpus

AUDIO_EXTENSIONS = frozenset({".flac", ".wav"})

_2019_LA_SPLIT_SUFFIXES = {
    "cm.train.trn.txt": "train",
    "cm.dev.trl.txt": "dev",
    "cm.eval.trl.txt": "eval",
}


def _default_root() -> Path:
    env = os.environ.get("SHIELD_SMB_DATA_DIR")
    return Path(env) if env else Path("./data")


def _metadata_predicate(corpus_id: str):
    if corpus_id == "in_the_wild":
        return lambda name: name.endswith("meta.csv")
    if corpus_id == "asvspoof2019_la":
        return lambda name: any(name.endswith(suf) for suf in _2019_LA_SPLIT_SUFFIXES)
    return lambda name: False


def _parse_embedded_metadata(corpus_id: str, member_name: str, data: bytes) -> list[MetadataRow]:
    if corpus_id == "in_the_wild" and member_name.endswith("meta.csv"):
        return parse_in_the_wild_meta(data.decode("utf-8"))
    if corpus_id == "asvspoof2019_la":
        for suffix, split in _2019_LA_SPLIT_SUFFIXES.items():
            if member_name.endswith(suffix):
                return parse_asvspoof2019_la(data.decode("utf-8"), split=split)
    return []


def _parse_keys_metadata(
    corpus_id: str, extracted_relpaths: list[str], extracted_root: Path
) -> list[MetadataRow]:
    parser = {
        "asvspoof2021_la": parse_asvspoof2021_la_trial_metadata,
        "asvspoof2021_df": parse_asvspoof2021_df_trial_metadata,
        "asvspoof2021_pa": parse_asvspoof2021_pa_trial_metadata,
    }.get(corpus_id)
    if parser is None:
        return []
    for relpath in extracted_relpaths:
        # The ASV subtask publishes its own, differently-shaped
        # ".../ASV/trial_metadata.txt" alongside the CM one; only the CM file
        # matches the column layout confirmed in RESEARCH.
        if relpath.endswith("/CM/trial_metadata.txt") or relpath.endswith(
            "\\CM\\trial_metadata.txt"
        ):
            text = (extracted_root / relpath).read_text(encoding="utf-8")
            return parser(text)
    return []


def _sha256_of_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def cmd_list(_args: argparse.Namespace) -> int:
    for corpus in registry.CORPORA.values():
        print(f"{corpus.corpus_id}\t{corpus.display_name}")
        print(f"    version: {corpus.version}")
        print(
            f"    licence: {corpus.licence.id} (commercial use: "
            f"{'yes' if corpus.licence.commercial_use else 'no'}) -- {corpus.licence.url}"
        )
        if corpus.licence.note:
            print(f"    note: {corpus.licence.note}")
        print(f"    citation: {corpus.citation}")
        print()
    return 0


def _print_licence_gate(corpus: Corpus) -> None:
    print(f"{corpus.corpus_id}: {corpus.display_name}", file=sys.stderr)
    print(f"Licence: {corpus.licence.id} -- {corpus.licence.url}", file=sys.stderr)
    print(
        f"Commercial use: {'allowed' if corpus.licence.commercial_use else 'NOT allowed'}",
        file=sys.stderr,
    )
    if corpus.licence.note:
        print(f"Note: {corpus.licence.note}", file=sys.stderr)
    print(f"Citation: {corpus.citation}", file=sys.stderr)
    print(
        "Re-run with --accept-license to download this corpus under the terms above.",
        file=sys.stderr,
    )


def cmd_fetch(args: argparse.Namespace) -> int:
    corpus = registry.get(args.corpus_id)

    if not args.accept_license:
        _print_licence_gate(corpus)
        return 1

    root = Path(args.root) if args.root else _default_root()
    corpus_root = root / "raw" / corpus.corpus_id
    archives_dir = corpus_root / "_archives"
    extracted_dir = corpus_root / "extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)

    sample_n = args.sample
    archive_manifest_entries: list[dict] = []
    metadata_rows: list[MetadataRow] = []
    extracted_audio: dict[str, str] = {}
    notes: list[str] = []

    keys_archives = [a for a in corpus.archives if a.kind == "keys"]
    audio_archives = [a for a in corpus.archives if a.kind == "audio"]

    for archive in keys_archives:
        result = download.download_full(
            archive.url,
            archive.filename,
            archives_dir,
            expected_size=archive.size_bytes,
            checksum=archive.checksum,
        )
        archive_manifest_entries.append(
            {**asdict(result), "path": str(result.path), "kind": "keys", "mode": "full"}
        )
        extracted_relpaths = download.extract_archive_full(result.path, extracted_dir)
        metadata_rows.extend(
            _parse_keys_metadata(corpus.corpus_id, extracted_relpaths, extracted_dir)
        )

    if sample_n is not None:
        if not audio_archives:
            print(f"{corpus.corpus_id}: no audio archive registered", file=sys.stderr)
            return 1
        primary = audio_archives[0]
        skipped_parts = [a.filename for a in audio_archives[1:]]
        if skipped_parts:
            notes.append(f"sample mode: only streamed {primary.filename}; skipped {skipped_parts}")

        if primary.filename.lower().endswith(".zip"):
            sampled = download.sample_zip(
                primary.url,
                sample_n,
                AUDIO_EXTENSIONS,
                metadata_predicate=_metadata_predicate(corpus.corpus_id),
            )
            transferred = sampled["bytes_transferred"]
        elif primary.filename.lower().endswith((".tar.gz", ".tgz")):
            sampled = download.sample_tar_gz(primary.url, sample_n, AUDIO_EXTENSIONS)
            sampled.setdefault("metadata", [])
            transferred = None
        else:
            raise ValueError(f"don't know how to sample {primary.filename!r}")

        if sampled.get("skipped"):
            notes.append(
                "sample mode: skipped "
                f"{len(sampled['skipped'])} non-decodable audio member(s): "
                f"{sampled['skipped']}"
            )

        for name, data in sampled["audio"]:
            path = download.write_extracted_member(extracted_dir, name, data)
            utt_id = Path(name).stem
            extracted_audio[utt_id] = str(path.relative_to(extracted_dir))
        for name, data in sampled["metadata"]:
            path = download.write_extracted_member(extracted_dir, name, data)
            metadata_rows.extend(_parse_embedded_metadata(corpus.corpus_id, name, data))
            notes.append(f"sample mode: extracted embedded metadata file {path.name}")

        archive_manifest_entries.append(
            {
                "filename": primary.filename,
                "url": primary.url,
                "kind": "audio",
                "mode": "sample",
                "sample_n": sample_n,
                "bytes_transferred": transferred,
            }
        )
    else:
        for archive in audio_archives:
            result = download.download_full(
                archive.url,
                archive.filename,
                archives_dir,
                expected_size=archive.size_bytes,
                checksum=archive.checksum,
            )
            archive_manifest_entries.append(
                {**asdict(result), "path": str(result.path), "kind": "audio", "mode": "full"}
            )
            extracted_relpaths = download.extract_archive_full(result.path, extracted_dir)
            for relpath in extracted_relpaths:
                if download.is_audio_filename(relpath, AUDIO_EXTENSIONS):
                    extracted_audio[Path(relpath).stem] = relpath
                else:
                    data = (extracted_dir / relpath).read_bytes()
                    metadata_rows.extend(_parse_embedded_metadata(corpus.corpus_id, relpath, data))

    merged_rows = merge_metadata(metadata_rows, extracted_audio)
    missing = count_missing_labels(merged_rows)

    metadata_csv_path = corpus_root / "metadata.csv"
    with metadata_csv_path.open("w", newline="", encoding="utf-8") as f:
        write_metadata_csv(merged_rows, f)

    files_info = []
    for row in merged_rows:
        full_path = extracted_dir / row.path
        info = sf.info(str(full_path))
        files_info.append(
            {
                "utt_id": row.utt_id,
                "path": row.path,
                "sha256": _sha256_of_file(full_path),
                "bytes": full_path.stat().st_size,
                "sample_rate": info.samplerate,
                "duration_seconds": info.frames / info.samplerate if info.samplerate else None,
            }
        )

    manifest = {
        "corpus_id": corpus.corpus_id,
        "source_url": corpus.source_url,
        "licence": {
            "id": corpus.licence.id,
            "url": corpus.licence.url,
            "commercial_use": corpus.licence.commercial_use,
            "note": corpus.licence.note,
        },
        "citation": corpus.citation,
        "mode": "sample" if sample_n is not None else "full",
        "sample_n": sample_n,
        "fetched_at_utc": datetime.now(UTC).isoformat(),
        "archives": archive_manifest_entries,
        "files": files_info,
        "total_rows": len(merged_rows),
        "missing_label_count": missing,
        "notes": notes,
    }
    manifest_path = corpus_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"{corpus.corpus_id}: wrote {len(merged_rows)} rows to {metadata_csv_path}")
    print(f"  missing-label (no metadata match) rows: {missing}")
    print(f"  manifest: {manifest_path}")
    for note in notes:
        print(f"  note: {note}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m shield_smb.corpora")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list known corpora and their licences").set_defaults(func=cmd_list)

    fetch = sub.add_parser("fetch", help="download, extract and normalise a corpus")
    fetch.add_argument("corpus_id", choices=sorted(registry.CORPORA))
    fetch.add_argument("--sample", type=int, default=None, metavar="N")
    fetch.add_argument("--root", type=str, default=None)
    fetch.add_argument("--accept-license", action="store_true")
    fetch.set_defaults(func=cmd_fetch)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
