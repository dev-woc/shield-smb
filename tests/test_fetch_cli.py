"""End-to-end tests for ``python -m shield_smb.corpora fetch`` against local
synthetic servers -- no real network access. Covers in_the_wild (zip, sample
and full) and asvspoof2021_la (tar.gz keys + sampled audio tar.gz), checking
the raw/<id>/{extracted,metadata.csv,manifest.json,_archives} layout, the
exact CSV header/labels and the manifest's mode/licence/total_rows/per-file
sha256+bytes.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json

from shield_smb.corpora import registry
from shield_smb.corpora.__main__ import main as corpora_main
from shield_smb.corpora.protocols import CSV_FIELDS
from shield_smb.corpora.registry import Archive, Checksum
from test_corpora import _tar_gz_bytes, _wav_bytes, _zip_bytes, serve


def _meta_csv(rows: list[tuple[str, str, str]]) -> bytes:
    lines = ["file,speaker,label"]
    lines.extend(f"{name},{speaker},{label}" for name, speaker, label in rows)
    return ("\n".join(lines) + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# in_the_wild: --sample N with more audio members in the zip than N
# ---------------------------------------------------------------------------


def test_fetch_in_the_wild_sample_produces_exactly_n_files_and_rows(tmp_path, monkeypatch):
    rows = [(f"{i}.wav", f"Speaker{i}", "bona-fide" if i % 2 == 0 else "spoof") for i in range(5)]
    entries = [("release_in_the_wild/meta.csv", _meta_csv(rows))]
    entries += [(f"release_in_the_wild/{i}.wav", _wav_bytes(freq=200 + i * 25)) for i in range(5)]
    archive_bytes = _zip_bytes(entries)

    corpus = registry.CORPORA["in_the_wild"]
    with serve(archive_bytes) as url:
        local_archive = Archive(
            url=url,
            filename="release_in_the_wild.zip",
            kind="audio",
            size_bytes=None,
            checksum=None,
        )
        monkeypatch.setitem(
            registry.CORPORA, "in_the_wild", dataclasses.replace(corpus, archives=(local_archive,))
        )
        root = tmp_path / "data"
        code = corpora_main(
            ["fetch", "in_the_wild", "--sample", "3", "--accept-license", "--root", str(root)]
        )
    assert code == 0

    corpus_root = root / "raw" / "in_the_wild"
    extracted_dir = corpus_root / "extracted"
    metadata_csv = corpus_root / "metadata.csv"
    manifest_path = corpus_root / "manifest.json"
    assert extracted_dir.is_dir()
    assert metadata_csv.is_file()
    assert manifest_path.is_file()
    assert not (corpus_root / "_archives").exists()

    audio_files = sorted(extracted_dir.glob("release_in_the_wild/*.wav"))
    assert len(audio_files) == 3
    assert (extracted_dir / "release_in_the_wild" / "meta.csv").is_file()

    with metadata_csv.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        csv_rows = list(reader)
    assert tuple(header) == CSV_FIELDS
    assert len(csv_rows) == 3
    label_idx = CSV_FIELDS.index("label")
    utt_idx = CSV_FIELDS.index("utt_id")
    labels_by_utt = {r[utt_idx]: r[label_idx] for r in csv_rows}
    assert labels_by_utt == {"0": "bonafide", "1": "spoof", "2": "bonafide"}

    manifest = json.loads(manifest_path.read_text())
    assert manifest["mode"] == "sample"
    assert manifest["sample_n"] == 3
    assert manifest["total_rows"] == 3
    assert manifest["missing_label_count"] == 0
    assert manifest["licence"]["id"] == corpus.licence.id
    audio_archive_entry = next(a for a in manifest["archives"] if a["kind"] == "audio")
    assert audio_archive_entry["mode"] == "sample"
    assert audio_archive_entry["bytes_transferred"] < len(archive_bytes)


# ---------------------------------------------------------------------------
# in_the_wild: full mode, correct size and SHA-256
# ---------------------------------------------------------------------------


def test_fetch_in_the_wild_full_mode_checks_size_and_sha256(tmp_path, monkeypatch):
    rows = [("0.wav", "Alice", "bona-fide"), ("1.wav", "Bob", "spoof")]
    entries = [("release_in_the_wild/meta.csv", _meta_csv(rows))]
    entries += [(f"release_in_the_wild/{i}.wav", _wav_bytes(freq=300 + i * 25)) for i in range(2)]
    archive_bytes = _zip_bytes(entries)
    expected_sha256 = hashlib.sha256(archive_bytes).hexdigest()

    corpus = registry.CORPORA["in_the_wild"]
    with serve(archive_bytes) as url:
        local_archive = Archive(
            url=url,
            filename="release_in_the_wild.zip",
            kind="audio",
            size_bytes=len(archive_bytes),
            checksum=Checksum("sha256", expected_sha256),
        )
        monkeypatch.setitem(
            registry.CORPORA, "in_the_wild", dataclasses.replace(corpus, archives=(local_archive,))
        )
        root = tmp_path / "data"
        code = corpora_main(["fetch", "in_the_wild", "--accept-license", "--root", str(root)])
    assert code == 0

    corpus_root = root / "raw" / "in_the_wild"
    extracted_dir = corpus_root / "extracted"
    audio_files = sorted(extracted_dir.glob("release_in_the_wild/*.wav"))
    assert len(audio_files) == 2

    archive_path = corpus_root / "_archives" / "release_in_the_wild.zip"
    assert archive_path.is_file()
    assert archive_path.stat().st_size == len(archive_bytes)
    assert not (corpus_root / "_archives" / "release_in_the_wild.zip.part").exists()

    manifest = json.loads((corpus_root / "manifest.json").read_text())
    assert manifest["mode"] == "full"
    assert manifest["total_rows"] == 2
    audio_archive_entry = next(a for a in manifest["archives"] if a["kind"] == "audio")
    assert audio_archive_entry["mode"] == "full"
    assert audio_archive_entry["bytes"] == len(archive_bytes)
    assert audio_archive_entry["checksum_computed"] == expected_sha256
    assert audio_archive_entry["verified"] is True
    assert audio_archive_entry["server_size"] == len(archive_bytes)


# ---------------------------------------------------------------------------
# asvspoof2021_la: --sample N, keys tar with both ASV and CM trial_metadata.txt
# ---------------------------------------------------------------------------


def test_fetch_asvspoof2021_la_sample_with_asv_and_cm_keys(tmp_path, monkeypatch):
    cm_text = (
        "SPK1 LA_E_1 none tx - bonafide notrim eval\n"
        "SPK2 LA_E_2 alaw tx A07 spoof notrim eval\n"
        "SPK3 LA_E_3 none tx A08 spoof notrim eval\n"
    )
    asv_text = "SPK1 LA_E_1 target\nSPK2 LA_E_2 nontarget\n"
    keys_bytes = _tar_gz_bytes(
        [
            ("keys/LA/CM/trial_metadata.txt", cm_text.encode("utf-8")),
            ("keys/LA/ASV/trial_metadata.txt", asv_text.encode("utf-8")),
        ]
    )
    audio_bytes = _tar_gz_bytes(
        [
            (f"ASVspoof2021_LA_eval/flac/LA_E_{i}.wav", _wav_bytes(freq=200 + i * 40, sr=16000))
            for i in range(1, 6)
        ]
    )

    corpus = registry.CORPORA["asvspoof2021_la"]
    with serve(keys_bytes) as keys_url, serve(audio_bytes) as audio_url:
        local_keys = Archive(
            url=keys_url,
            filename="LA-keys-full.tar.gz",
            kind="keys",
            size_bytes=len(keys_bytes),
            checksum=Checksum("sha256", hashlib.sha256(keys_bytes).hexdigest()),
        )
        local_audio = Archive(
            url=audio_url,
            filename="ASVspoof2021_LA_eval.tar.gz",
            kind="audio",
            size_bytes=None,
            checksum=None,
        )
        monkeypatch.setitem(
            registry.CORPORA,
            "asvspoof2021_la",
            dataclasses.replace(corpus, archives=(local_audio, local_keys)),
        )
        root = tmp_path / "data"
        code = corpora_main(
            ["fetch", "asvspoof2021_la", "--sample", "3", "--accept-license", "--root", str(root)]
        )
    assert code == 0

    corpus_root = root / "raw" / "asvspoof2021_la"
    extracted_dir = corpus_root / "extracted"
    assert (corpus_root / "_archives" / "LA-keys-full.tar.gz").is_file()
    assert not (corpus_root / "_archives" / "LA-keys-full.tar.gz.part").exists()
    assert (extracted_dir / "keys" / "LA" / "CM" / "trial_metadata.txt").read_text() == cm_text
    assert (extracted_dir / "keys" / "LA" / "ASV" / "trial_metadata.txt").read_text() == asv_text

    audio_files = sorted((extracted_dir / "ASVspoof2021_LA_eval" / "flac").glob("*.wav"))
    assert [p.name for p in audio_files] == ["LA_E_1.wav", "LA_E_2.wav", "LA_E_3.wav"]

    with (corpus_root / "metadata.csv").open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        csv_rows = list(reader)
    assert tuple(header) == CSV_FIELDS
    assert len(csv_rows) == 3
    utt_idx = CSV_FIELDS.index("utt_id")
    label_idx = CSV_FIELDS.index("label")
    codec_idx = CSV_FIELDS.index("codec")
    by_utt = {r[utt_idx]: (r[label_idx], r[codec_idx]) for r in csv_rows}
    assert by_utt == {
        "LA_E_1": ("bonafide", "none"),
        "LA_E_2": ("spoof", "alaw"),
        "LA_E_3": ("spoof", "none"),
    }

    manifest = json.loads((corpus_root / "manifest.json").read_text())
    assert manifest["mode"] == "sample"
    assert manifest["sample_n"] == 3
    assert manifest["total_rows"] == 3
    assert manifest["missing_label_count"] == 0
    keys_entry = next(a for a in manifest["archives"] if a["kind"] == "keys")
    assert keys_entry["mode"] == "full"
    assert keys_entry["bytes"] == len(keys_bytes)
    assert keys_entry["verified"] is True
    assert keys_entry["server_size"] == len(keys_bytes)
    audio_entry = next(a for a in manifest["archives"] if a["kind"] == "audio")
    assert audio_entry["mode"] == "sample"
    assert audio_entry["bytes_transferred"] is None
    for file_info in manifest["files"]:
        full_path = extracted_dir / file_info["path"]
        assert file_info["bytes"] == full_path.stat().st_size
        assert file_info["sha256"] == hashlib.sha256(full_path.read_bytes()).hexdigest()
