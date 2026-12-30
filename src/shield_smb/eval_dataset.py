"""Load evaluation records from a fetched + telephony-degraded data root.

Layout (see docs/data-sources.md):

    <root>/raw/<corpus_id>/metadata.csv
    <root>/telephone/<codec>/<corpus_id>/manifest.json

Each telephone manifest's ``files[].source_path`` is the same relative path
as ``metadata.csv``'s ``path`` column, which is how the two are joined.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

TELEPHONY_CODECS = ("none", "g711_ulaw", "g711_alaw", "gsm_fr")


@dataclass(frozen=True)
class Record:
    utt_id: str
    corpus: str
    telephony_codec: str
    source_codec: str
    speaker: str
    label: str
    wav_path: Path


def _load_metadata_csv(path: Path) -> dict[str, dict[str, str]]:
    by_path: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_path[row["path"]] = row
    return by_path


def sha256_of_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_records(
    root: Path, corpora: list[str], codecs: tuple[str, ...] = TELEPHONY_CODECS
) -> tuple[list[Record], int, dict[str, str]]:
    """Return ``(records, dropped_missing_label_count, manifest_sha256_by_path)``.

    ``manifest_sha256_by_path`` maps every manifest.json path visited (as a
    string relative to ``root``) to its sha256, for provenance reporting.
    """
    root = Path(root)
    records: list[Record] = []
    dropped = 0
    manifest_hashes: dict[str, str] = {}

    for corpus in corpora:
        metadata_csv_path = root / "raw" / corpus / "metadata.csv"
        metadata_by_path = _load_metadata_csv(metadata_csv_path)

        for codec in codecs:
            manifest_path = root / "telephone" / codec / corpus / "manifest.json"
            if not manifest_path.exists():
                continue
            manifest_hashes[str(manifest_path.relative_to(root))] = sha256_of_file(manifest_path)
            manifest = load_manifest(manifest_path)
            codec_dir = manifest_path.parent

            for entry in manifest["files"]:
                source_path = entry["source_path"]
                meta = metadata_by_path.get(source_path)
                if meta is None or not meta["label"]:
                    dropped += 1
                    continue
                wav_path = codec_dir / entry["output_path"]
                records.append(
                    Record(
                        utt_id=meta["utt_id"],
                        corpus=corpus,
                        telephony_codec=codec,
                        source_codec=meta["codec"],
                        speaker=meta["speaker"],
                        label=meta["label"],
                        wav_path=wav_path,
                    )
                )
    return records, dropped, manifest_hashes


def _speaker_hash_fraction(speaker: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{speaker}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def speaker_disjoint_split(
    records: list[Record], test_fraction: float = 0.3, seed: int = 0
) -> dict[str, str]:
    """Deterministically assign each speaker (not each record) to "train"/"test".

    All codec variants of one utterance share its speaker, so every variant
    of an utterance lands in the same split. Uses a hash of ``(seed, speaker)``
    rather than ``random``, so the result is stable across runs and
    independent of record order.
    """
    speakers = sorted({r.speaker for r in records})
    return {
        speaker: "test" if _speaker_hash_fraction(speaker, seed) < test_fraction else "train"
        for speaker in speakers
    }
