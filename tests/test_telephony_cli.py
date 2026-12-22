"""Tests for shield_smb.telephony_cli's batch resilience, precoded-trial
filter and unknown-codec warning. All audio is synthetic, in-code or garbage
bytes -- nothing here talks to the real internet.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import soundfile as sf

from shield_smb.telephony import CODECS
from shield_smb.telephony_cli import run
from test_corpora import _wav_bytes

_GARBAGE = b"not an audio file, just garbage bytes" * 20


def _write_metadata_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "codec", "source_corpus"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _extracted_dir(tmp_path: Path, corpus_id: str) -> Path:
    extracted = tmp_path / "raw" / corpus_id / "extracted"
    extracted.mkdir(parents=True)
    return extracted


# ---------------------------------------------------------------------------
# Batch resilience: one undecodable file among good ones
# ---------------------------------------------------------------------------


def test_one_undecodable_file_does_not_stop_batch(tmp_path, capsys):
    extracted = _extracted_dir(tmp_path, "corpusA")
    (extracted / "good1.wav").write_bytes(_wav_bytes(freq=300, sr=16000))
    (extracted / "good2.wav").write_bytes(_wav_bytes(freq=500, sr=16000))
    (extracted / "bad.wav").write_bytes(_GARBAGE)

    output_dir = tmp_path / "telephone"
    exit_code = run(extracted, output_dir, list(CODECS), allow_precoded=False)
    assert exit_code == 0

    stderr = capsys.readouterr().err
    assert "bad.wav" in stderr

    for codec in CODECS:
        codec_dir = output_dir / codec / "corpusA"
        for good in ("good1.wav", "good2.wav"):
            info = sf.info(str(codec_dir / good))
            assert info.samplerate == 8000
            assert info.channels == 1
            assert info.subtype == "PCM_16"

        manifest = json.loads((codec_dir / "manifest.json").read_text())
        assert manifest["processed"] == 2
        assert manifest["skipped_undecodable_count"] == 1
        assert [e["source_path"] for e in manifest["skipped_undecodable"]] == ["bad.wav"]
        assert manifest["skipped_undecodable"][0]["error"]
        assert manifest["skipped_undecodable"][0]["source_sha256"]


def test_all_files_undecodable_exits_1_but_still_writes_manifest(tmp_path):
    extracted = _extracted_dir(tmp_path, "corpusB")
    (extracted / "bad1.wav").write_bytes(_GARBAGE)
    (extracted / "bad2.wav").write_bytes(_GARBAGE + b"more garbage")

    output_dir = tmp_path / "telephone"
    exit_code = run(extracted, output_dir, ["none"], allow_precoded=False)
    assert exit_code == 1

    manifest_path = output_dir / "none" / "corpusB" / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text())
    assert manifest["processed"] == 0
    assert manifest["skipped_undecodable_count"] == 2


# ---------------------------------------------------------------------------
# Precoded-trial filter: LA and DF
# ---------------------------------------------------------------------------


def test_la_precoded_rows_excluded_by_default_and_included_with_allow_precoded(tmp_path):
    extracted = _extracted_dir(tmp_path, "asvspoof2021_la")
    (extracted / "clean.wav").write_bytes(_wav_bytes(freq=300, sr=16000))
    (extracted / "precoded.wav").write_bytes(_wav_bytes(freq=500, sr=16000))
    _write_metadata_csv(
        extracted.parent / "metadata.csv",
        [
            {"path": "clean.wav", "codec": "none", "source_corpus": "asvspoof2021_la"},
            {"path": "precoded.wav", "codec": "alaw", "source_corpus": "asvspoof2021_la"},
        ],
    )

    default_output = tmp_path / "telephone_default"
    exit_code = run(extracted, default_output, ["none"], allow_precoded=False)
    assert exit_code == 0
    manifest_path = default_output / "none" / "asvspoof2021_la" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["processed"] == 1
    assert [e["source_path"] for e in manifest["files"]] == ["clean.wav"]
    assert manifest["skipped_precoded_count"] == 1

    allow_output = tmp_path / "telephone_allow"
    exit_code = run(extracted, allow_output, ["none"], allow_precoded=True)
    assert exit_code == 0
    manifest = json.loads((allow_output / "none" / "asvspoof2021_la" / "manifest.json").read_text())
    assert manifest["processed"] == 2
    assert sorted(e["source_path"] for e in manifest["files"]) == ["clean.wav", "precoded.wav"]
    assert manifest["skipped_precoded_count"] == 0


def test_df_precoded_rows_excluded_by_default_and_included_with_allow_precoded(tmp_path):
    extracted = _extracted_dir(tmp_path, "asvspoof2021_df")
    (extracted / "clean.wav").write_bytes(_wav_bytes(freq=300, sr=16000))
    (extracted / "precoded.wav").write_bytes(_wav_bytes(freq=500, sr=16000))
    _write_metadata_csv(
        extracted.parent / "metadata.csv",
        [
            {"path": "clean.wav", "codec": "nocodec", "source_corpus": "asvspoof2021_df"},
            {"path": "precoded.wav", "codec": "g722", "source_corpus": "asvspoof2021_df"},
        ],
    )

    default_output = tmp_path / "telephone_default"
    exit_code = run(extracted, default_output, ["none"], allow_precoded=False)
    assert exit_code == 0
    manifest_path = default_output / "none" / "asvspoof2021_df" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["processed"] == 1
    assert [e["source_path"] for e in manifest["files"]] == ["clean.wav"]
    assert manifest["skipped_precoded_count"] == 1

    allow_output = tmp_path / "telephone_allow"
    exit_code = run(extracted, allow_output, ["none"], allow_precoded=True)
    assert exit_code == 0
    manifest = json.loads((allow_output / "none" / "asvspoof2021_df" / "manifest.json").read_text())
    assert manifest["processed"] == 2
    assert sorted(e["source_path"] for e in manifest["files"]) == ["clean.wav", "precoded.wav"]
    assert manifest["skipped_precoded_count"] == 0


# ---------------------------------------------------------------------------
# Unknown-codec-status warning
# ---------------------------------------------------------------------------


def test_unknown_codec_warning_for_blank_codec_and_unmatched_row(tmp_path, capsys):
    extracted = _extracted_dir(tmp_path, "asvspoof2021_la")
    (extracted / "clean.wav").write_bytes(_wav_bytes(freq=300, sr=16000))
    (extracted / "blank_codec.wav").write_bytes(_wav_bytes(freq=400, sr=16000))
    (extracted / "unmatched.wav").write_bytes(_wav_bytes(freq=500, sr=16000))
    _write_metadata_csv(
        extracted.parent / "metadata.csv",
        [
            {"path": "clean.wav", "codec": "none", "source_corpus": "asvspoof2021_la"},
            {"path": "blank_codec.wav", "codec": "", "source_corpus": "asvspoof2021_la"},
            {"path": "unmatched.wav", "codec": "", "source_corpus": ""},
        ],
    )

    output_dir = tmp_path / "telephone"
    exit_code = run(extracted, output_dir, ["none"], allow_precoded=False)
    assert exit_code == 0

    stderr = capsys.readouterr().err
    warnings = [line for line in stderr.splitlines() if "codec status unknown" in line]
    assert any("blank_codec.wav" in w for w in warnings)
    assert any("unmatched.wav" in w for w in warnings)
    assert not any("clean.wav" in w for w in warnings)

    manifest = json.loads((output_dir / "none" / "asvspoof2021_la" / "manifest.json").read_text())
    assert manifest["unknown_codec_status_count"] == 2
    assert manifest["processed"] == 3


def test_unknown_codec_warning_for_missing_metadata_csv(tmp_path, capsys):
    extracted = _extracted_dir(tmp_path, "corpusC")
    (extracted / "a.wav").write_bytes(_wav_bytes(freq=300, sr=16000))

    output_dir = tmp_path / "telephone"
    exit_code = run(extracted, output_dir, ["none"], allow_precoded=False)
    assert exit_code == 0

    stderr = capsys.readouterr().err
    assert "codec status unknown" in stderr
    assert "a.wav" in stderr

    manifest = json.loads((output_dir / "none" / "corpusC" / "manifest.json").read_text())
    assert manifest["unknown_codec_status_count"] == 1
