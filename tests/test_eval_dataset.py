"""Tests for shield_smb.eval_dataset: manifest/metadata join and speaker split."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from shield_smb.eval_dataset import Record, load_records, speaker_disjoint_split


def _write_raw_corpus(root: Path, corpus: str, rows: list[dict]) -> None:
    corpus_dir = root / "raw" / corpus
    corpus_dir.mkdir(parents=True, exist_ok=True)
    with (corpus_dir / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "utt_id",
                "path",
                "label",
                "speaker",
                "split",
                "attack",
                "codec",
                "source_corpus",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_telephone_manifest(root: Path, codec: str, corpus: str, files: list[dict]) -> None:
    codec_dir = root / "telephone" / codec / corpus
    codec_dir.mkdir(parents=True, exist_ok=True)
    for entry in files:
        out_path = codec_dir / entry["output_path"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"fake-wav")
    (codec_dir / "manifest.json").write_text(
        json.dumps({"corpus_id": corpus, "codec": codec, "files": files}), encoding="utf-8"
    )


def _build_fixture(root: Path) -> None:
    rows = [
        {
            "utt_id": "u1",
            "path": "u1.flac",
            "label": "bonafide",
            "speaker": "spk1",
            "split": "eval",
            "attack": "",
            "codec": "none",
            "source_corpus": "asvspoof2021_la",
        },
        {
            "utt_id": "u2",
            "path": "u2.flac",
            "label": "spoof",
            "speaker": "spk2",
            "split": "eval",
            "attack": "A01",
            "codec": "none",
            "source_corpus": "asvspoof2021_la",
        },
        {
            "utt_id": "u3",
            "path": "u3.flac",
            "label": "",
            "speaker": "spk3",
            "split": "eval",
            "attack": "",
            "codec": "none",
            "source_corpus": "asvspoof2021_la",
        },
    ]
    _write_raw_corpus(root, "asvspoof2021_la", rows)

    files = [
        {"source_path": "u1.flac", "output_path": "u1.wav", "codec": "none"},
        {"source_path": "u2.flac", "output_path": "u2.wav", "codec": "none"},
        {"source_path": "u3.flac", "output_path": "u3.wav", "codec": "none"},
    ]
    _write_telephone_manifest(root, "none", "asvspoof2021_la", files)


def test_load_records_joins_and_drops_missing_labels(tmp_path):
    _build_fixture(tmp_path)
    records, dropped, hashes = load_records(tmp_path, ["asvspoof2021_la"], codecs=("none",))
    assert dropped == 1
    assert len(records) == 2
    utt_ids = {r.utt_id for r in records}
    assert utt_ids == {"u1", "u2"}
    assert len(hashes) == 1


def test_load_records_wav_path_points_at_degraded_output(tmp_path):
    _build_fixture(tmp_path)
    records, _dropped, _hashes = load_records(tmp_path, ["asvspoof2021_la"], codecs=("none",))
    record = next(r for r in records if r.utt_id == "u1")
    assert record.wav_path == tmp_path / "telephone" / "none" / "asvspoof2021_la" / "u1.wav"
    assert record.wav_path.exists()


def _make_records(speakers: list[str]) -> list[Record]:
    return [
        Record(
            utt_id=f"u{i}",
            corpus="asvspoof2021_la",
            telephony_codec="none",
            source_codec="",
            speaker=speaker,
            label="bonafide",
            wav_path=Path(f"/tmp/u{i}.wav"),
        )
        for i, speaker in enumerate(speakers)
    ]


def test_speaker_disjoint_split_has_no_speaker_overlap():
    speakers = [f"spk{i}" for i in range(40)]
    records = _make_records(speakers)
    split = speaker_disjoint_split(records, test_fraction=0.3, seed=0)
    assert set(split.keys()) == set(speakers)
    assert set(split.values()) <= {"train", "test"}


def test_speaker_disjoint_split_is_deterministic():
    speakers = [f"spk{i}" for i in range(40)]
    records = _make_records(speakers)
    split_a = speaker_disjoint_split(records, test_fraction=0.3, seed=42)
    split_b = speaker_disjoint_split(records, test_fraction=0.3, seed=42)
    assert split_a == split_b


def test_speaker_disjoint_split_different_seed_can_differ():
    speakers = [f"spk{i}" for i in range(40)]
    records = _make_records(speakers)
    split_a = speaker_disjoint_split(records, test_fraction=0.3, seed=1)
    split_b = speaker_disjoint_split(records, test_fraction=0.3, seed=2)
    assert split_a != split_b
