"""Metadata/protocol parsers, normalising each corpus to a common row shape.

Every parser raises on an unrecognised label or a line with the wrong number
of columns -- a label is never guessed. Where RESEARCH did not confirm the
meaning of a column, that column is left as an empty string rather than
invented (see the per-corpus notes in :mod:`shield_smb.corpora.registry`).

Protocol/trial-metadata files only carry ``utt_id -> {label, speaker, ...}``;
turning that into a full row (with a ``path``) requires joining against audio
files actually found after extraction, which is what :func:`merge_metadata`
does. A clip with an audio file but no matching metadata row gets an empty
label and is still included, so the caller can count it.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass

VALID_LABELS = {"bonafide", "spoof"}
_LABEL_ALIASES = {"bona-fide": "bonafide"}

CSV_FIELDS = (
    "utt_id",
    "path",
    "label",
    "speaker",
    "split",
    "attack",
    "codec",
    "source_corpus",
)


@dataclass(frozen=True)
class MetadataRow:
    utt_id: str
    label: str
    speaker: str
    split: str
    attack: str
    codec: str
    source_corpus: str


@dataclass(frozen=True)
class Row:
    utt_id: str
    path: str
    label: str
    speaker: str
    split: str
    attack: str
    codec: str
    source_corpus: str


def normalize_label(raw: str, *, source_corpus: str, context: str) -> str:
    label = _LABEL_ALIASES.get(raw, raw)
    if label not in VALID_LABELS:
        raise ValueError(
            f"{source_corpus}: unknown label {raw!r} (expected one of {sorted(VALID_LABELS)}) "
            f"in {context!r}"
        )
    return label


def _require_fields(fields: list[str], expected: int, *, source_corpus: str, line: str) -> None:
    if len(fields) != expected:
        raise ValueError(
            f"{source_corpus}: expected {expected} space-separated fields, got "
            f"{len(fields)} in line {line!r}"
        )


def parse_asvspoof2019_la(text: str, *, split: str) -> list[MetadataRow]:
    """Parse an ASVspoof2019.LA.cm.{train.trn,dev.trl,eval.trl}.txt protocol file.

    Confirmed fields (AASIST data_utils.py / main.py): 5 space-separated
    fields per line, field index 1 is the utterance id and index 4 is the
    label. The meaning of fields 0, 2 and 3 was not confirmed in RESEARCH, so
    they are not mapped to speaker/attack -- those columns are left empty.
    The protocol has no confirmed codec column either, so ``codec`` is left
    empty rather than guessed as clean.
    """
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        fields = line.split()
        _require_fields(fields, 5, source_corpus="asvspoof2019_la", line=line)
        utt_id, label_raw = fields[1], fields[4]
        label = normalize_label(label_raw, source_corpus="asvspoof2019_la", context=line)
        rows.append(
            MetadataRow(
                utt_id=utt_id,
                label=label,
                speaker="",
                split=split,
                attack="",
                codec="",
                source_corpus="asvspoof2019_la",
            )
        )
    return rows


def parse_asvspoof2021_la_trial_metadata(text: str) -> list[MetadataRow]:
    """Parse keys/LA/CM/trial_metadata.txt: 8 columns, all confirmed.

    speaker, trial, codec, transmission, attack, key, trim, subset.
    """
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        fields = line.split()
        _require_fields(fields, 8, source_corpus="asvspoof2021_la", line=line)
        speaker, trial, codec, _transmission, attack, key, _trim, subset = fields
        label = normalize_label(key, source_corpus="asvspoof2021_la", context=line)
        rows.append(
            MetadataRow(
                utt_id=trial,
                label=label,
                speaker=speaker,
                split=subset,
                attack=attack,
                codec=codec,
                source_corpus="asvspoof2021_la",
            )
        )
    return rows


def parse_asvspoof2021_df_trial_metadata(text: str) -> list[MetadataRow]:
    """Parse the DF CM/trial_metadata.txt: 13 columns.

    speaker, trial, compression, source, attack, key, trim, subset, vocoder,
    then 4 unexplained trailing columns.
    """
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        fields = line.split()
        _require_fields(fields, 13, source_corpus="asvspoof2021_df", line=line)
        speaker, trial, compression, _source, attack, key, _trim, subset, _vocoder = fields[:9]
        label = normalize_label(key, source_corpus="asvspoof2021_df", context=line)
        rows.append(
            MetadataRow(
                utt_id=trial,
                label=label,
                speaker=speaker,
                split=subset,
                attack=attack,
                codec=compression,
                source_corpus="asvspoof2021_df",
            )
        )
    return rows


def parse_asvspoof2021_pa_trial_metadata(text: str) -> list[MetadataRow]:
    """Parse the PA CM/trial_metadata.txt: 12 columns.

    Only speaker (col 1), trial (col 2) and key/trim/subset (cols 10-12) were
    confirmed in RESEARCH; the other columns are left unmapped.
    """
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        fields = line.split()
        _require_fields(fields, 12, source_corpus="asvspoof2021_pa", line=line)
        speaker, trial = fields[0], fields[1]
        key, _trim, subset = fields[9], fields[10], fields[11]
        label = normalize_label(key, source_corpus="asvspoof2021_pa", context=line)
        rows.append(
            MetadataRow(
                utt_id=trial,
                label=label,
                speaker=speaker,
                split=subset,
                attack="",
                codec="",
                source_corpus="asvspoof2021_pa",
            )
        )
    return rows


def parse_in_the_wild_meta(text: str) -> list[MetadataRow]:
    """Parse release_in_the_wild/meta.csv: columns file, speaker, label."""
    reader = csv.DictReader(io.StringIO(text))
    expected = ["file", "speaker", "label"]
    if reader.fieldnames is None or list(reader.fieldnames) != expected:
        raise ValueError(f"in_the_wild: expected columns {expected}, got {reader.fieldnames}")
    rows = []
    for raw_row in reader:
        fields = [raw_row[k] for k in expected]
        _require_fields(fields, 3, source_corpus="in_the_wild", line=",".join(fields))
        file_name, speaker, label_raw = fields
        label = normalize_label(label_raw, source_corpus="in_the_wild", context=file_name)
        utt_id = file_name.rsplit(".", 1)[0] if "." in file_name else file_name
        rows.append(
            MetadataRow(
                utt_id=utt_id,
                label=label,
                speaker=speaker,
                split="",
                attack="",
                codec="",
                source_corpus="in_the_wild",
            )
        )
    return rows


def merge_metadata(parsed: list[MetadataRow], audio_paths: dict[str, str]) -> list[Row]:
    """Join parsed metadata rows with audio files actually found on disk.

    ``audio_paths`` maps utterance id (file stem) to the path recorded in the
    manifest/metadata.csv (relative to the corpus's extracted/ directory). A
    file with no matching metadata row is still included, with an empty label
    -- it is never dropped and never guessed.
    """
    by_id = {r.utt_id: r for r in parsed}
    rows = []
    for utt_id, path in audio_paths.items():
        meta = by_id.get(utt_id)
        if meta is None:
            rows.append(
                Row(
                    utt_id=utt_id,
                    path=path,
                    label="",
                    speaker="",
                    split="",
                    attack="",
                    codec="",
                    source_corpus="",
                )
            )
        else:
            rows.append(
                Row(
                    utt_id=utt_id,
                    path=path,
                    label=meta.label,
                    speaker=meta.speaker,
                    split=meta.split,
                    attack=meta.attack,
                    codec=meta.codec,
                    source_corpus=meta.source_corpus,
                )
            )
    return rows


def count_missing_labels(rows: list[Row]) -> int:
    return sum(1 for r in rows if not r.label)


def write_metadata_csv(rows: list[Row], destination: io.TextIOBase) -> None:
    writer = csv.writer(destination)
    writer.writerow(CSV_FIELDS)
    for r in rows:
        writer.writerow(
            [r.utt_id, r.path, r.label, r.speaker, r.split, r.attack, r.codec, r.source_corpus]
        )
