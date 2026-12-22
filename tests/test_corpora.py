"""Tests for shield_smb.corpora: parsers, download/extraction safety, and the
licence gate. All network access is a local http.server bound to 127.0.0.1
with synthetic archives -- nothing here talks to the real internet.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import re
import tarfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest
import soundfile as sf

from shield_smb.corpora import download, protocols, registry
from shield_smb.corpora.__main__ import main as corpora_main
from shield_smb.corpora.registry import Checksum

# ---------------------------------------------------------------------------
# Local HTTP server helper
# ---------------------------------------------------------------------------

_RANGE_RE = re.compile(r"bytes=(\d+)-(\d*)")


def _make_handler(content: bytes, *, support_range: bool) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, status: int, body: bytes, extra_headers: dict | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_HEAD(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()

        def do_GET(self) -> None:
            range_header = self.headers.get("Range")
            if range_header and support_range:
                match = _RANGE_RE.match(range_header)
                start = int(match.group(1))
                end = int(match.group(2)) if match.group(2) else len(content) - 1
                end = min(end, len(content) - 1)
                chunk = content[start : end + 1]
                self._send(
                    206,
                    chunk,
                    {"Content-Range": f"bytes {start}-{end}/{len(content)}"},
                )
            else:
                self._send(200, content)

        def log_message(self, fmt: str, *args) -> None:  # silence test output
            pass

    return Handler


@contextlib.contextmanager
def serve(content: bytes, *, support_range: bool = True):
    handler = _make_handler(content, support_range=support_range)
    server = HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        thread.join()


# ---------------------------------------------------------------------------
# Synthetic audio/archive builders
# ---------------------------------------------------------------------------


def _wav_bytes(freq: float = 440.0, seconds: float = 0.05, sr: int = 8000) -> bytes:
    n = int(seconds * sr)
    t = np.arange(n) / sr
    data = (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _tar_gz_bytes(entries: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in entries:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _zip_bytes(entries: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Protocol parsers
# ---------------------------------------------------------------------------


def test_parse_asvspoof2019_la():
    text = "LA_0001 LA_T_001 - - bonafide\nLA_0002 LA_T_002 - A07 spoof\n"
    rows = protocols.parse_asvspoof2019_la(text, split="train")
    assert [r.utt_id for r in rows] == ["LA_T_001", "LA_T_002"]
    assert [r.label for r in rows] == ["bonafide", "spoof"]
    assert all(r.split == "train" for r in rows)


def test_parse_asvspoof2019_la_bad_label():
    with pytest.raises(ValueError, match="unknown label"):
        protocols.parse_asvspoof2019_la("LA_0001 LA_T_001 - - maybe\n", split="train")


def test_parse_asvspoof2019_la_wrong_field_count():
    with pytest.raises(ValueError, match="expected 5"):
        protocols.parse_asvspoof2019_la("LA_0001 LA_T_001 bonafide\n", split="train")


def test_parse_asvspoof2021_la_trial_metadata():
    text = (
        "LA_0009 LA_E_9332881 alaw ita_tx A07 spoof notrim eval\n"
        "LA_0009 LA_E_5656373 alaw ita_tx bonafide bonafide notrim eval\n"
    )
    rows = protocols.parse_asvspoof2021_la_trial_metadata(text)
    assert rows[0].utt_id == "LA_E_9332881"
    assert rows[0].label == "spoof"
    assert rows[0].codec == "alaw"
    assert rows[0].attack == "A07"
    assert rows[1].label == "bonafide"


def test_parse_asvspoof2021_la_bad_label():
    with pytest.raises(ValueError, match="unknown label"):
        protocols.parse_asvspoof2021_la_trial_metadata(
            "LA_0007 LA_E_1 alaw ita_tx bonafide nontarget notrim eval\n"
        )


def test_parse_asvspoof2021_la_wrong_field_count():
    with pytest.raises(ValueError, match="expected 8"):
        protocols.parse_asvspoof2021_la_trial_metadata("LA_0009 LA_E_1 alaw spoof\n")


def test_parse_asvspoof2021_df_trial_metadata():
    text = "DF_0001 DF_E_1 nocodec src A01 spoof notrim eval vocA u1 u2 u3 u4\n"
    rows = protocols.parse_asvspoof2021_df_trial_metadata(text)
    assert rows[0].utt_id == "DF_E_1"
    assert rows[0].codec == "nocodec"
    assert rows[0].label == "spoof"


def test_parse_asvspoof2021_df_wrong_field_count():
    with pytest.raises(ValueError, match="expected 13"):
        protocols.parse_asvspoof2021_df_trial_metadata("DF_0001 DF_E_1 nocodec spoof\n")


def test_parse_asvspoof2021_pa_trial_metadata():
    fields = ["PA_0001", "PA_E_1"] + ["x"] * 7 + ["bonafide", "notrim", "eval"]
    text = " ".join(fields) + "\n"
    rows = protocols.parse_asvspoof2021_pa_trial_metadata(text)
    assert rows[0].utt_id == "PA_E_1"
    assert rows[0].label == "bonafide"
    assert rows[0].split == "eval"


def test_parse_asvspoof2021_pa_wrong_field_count():
    with pytest.raises(ValueError, match="expected 12"):
        protocols.parse_asvspoof2021_pa_trial_metadata("PA_0001 PA_E_1 bonafide\n")


def test_parse_in_the_wild_meta():
    text = "file,speaker,label\n0.wav,Alice,bona-fide\n1.wav,Bob,spoof\n"
    rows = protocols.parse_in_the_wild_meta(text)
    assert rows[0].utt_id == "0"
    assert rows[0].label == "bonafide"
    assert rows[1].label == "spoof"


def test_parse_in_the_wild_bad_label():
    with pytest.raises(ValueError, match="unknown label"):
        protocols.parse_in_the_wild_meta("file,speaker,label\n0.wav,Alice,fake\n")


def test_parse_in_the_wild_wrong_columns():
    with pytest.raises(ValueError, match="expected columns"):
        protocols.parse_in_the_wild_meta("file,label\n0.wav,spoof\n")


def test_merge_metadata_missing_label_is_counted():
    parsed = [
        protocols.MetadataRow(
            utt_id="a",
            label="bonafide",
            speaker="s",
            split="eval",
            attack="bonafide",
            codec="none",
            source_corpus="x",
        )
    ]
    audio_paths = {"a": "flac/a.flac", "b": "flac/b.flac"}
    rows = protocols.merge_metadata(parsed, audio_paths)
    assert len(rows) == 2
    missing = protocols.count_missing_labels(rows)
    assert missing == 1
    by_id = {r.utt_id: r for r in rows}
    assert by_id["a"].label == "bonafide"
    assert by_id["b"].label == ""


# ---------------------------------------------------------------------------
# Safe extraction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_name",
    ["/etc/passwd", "../evil.txt", "a/../../evil.txt", "C:\\evil.txt"],
)
def test_safe_relpath_rejects_traversal(bad_name):
    with pytest.raises(download.UnsafeArchiveMemberError):
        download.safe_relpath(bad_name)


def test_safe_relpath_accepts_normal_path():
    assert download.safe_relpath("a/b/c.flac") == "a/b/c.flac"


# ---------------------------------------------------------------------------
# download_full: resume, ignored Range, checksum mismatch
# ---------------------------------------------------------------------------


def test_download_full_fresh_no_checksum_published(tmp_path):
    content = bytes(range(256)) * 20
    with serve(content) as url:
        result = download.download_full(url, "f.bin", tmp_path)
    assert result.bytes == len(content)
    assert result.verified == "unverified"
    assert (tmp_path / "f.bin").read_bytes() == content
    assert not (tmp_path / "f.bin.part").exists()


def test_download_full_checksum_mismatch_discards_partial(tmp_path):
    content = bytes(range(256)) * 20
    bad_checksum = Checksum("sha256", "0" * 64)
    with serve(content) as url, pytest.raises(download.ChecksumMismatchError):
        download.download_full(url, "f2.bin", tmp_path, checksum=bad_checksum)
    assert not (tmp_path / "f2.bin").exists()
    assert not (tmp_path / "f2.bin.part").exists()


def test_download_full_expected_size_mismatch(tmp_path):
    content = bytes(range(256)) * 20
    with serve(content) as url, pytest.raises(ValueError, match="expected"):
        download.download_full(url, "f3.bin", tmp_path, expected_size=len(content) + 1)


def test_download_full_resumes_from_partial(tmp_path):
    content = bytes(range(256)) * 50
    (tmp_path / "f4.bin.part").write_bytes(content[:2000])
    checksum = Checksum("sha256", hashlib.sha256(content).hexdigest())
    with serve(content, support_range=True) as url:
        result = download.download_full(url, "f4.bin", tmp_path, checksum=checksum)
    assert result.verified is True
    assert (tmp_path / "f4.bin").read_bytes() == content


def test_download_full_restarts_cleanly_when_range_ignored(tmp_path):
    content = bytes(range(256)) * 50
    # Stale/garbage partial content from a previous, unrelated attempt.
    (tmp_path / "f5.bin.part").write_bytes(b"\xff" * 2000)
    checksum = Checksum("sha256", hashlib.sha256(content).hexdigest())
    with serve(content, support_range=False) as url:
        result = download.download_full(url, "f5.bin", tmp_path, checksum=checksum)
    assert result.verified is True
    assert (tmp_path / "f5.bin").read_bytes() == content


# ---------------------------------------------------------------------------
# Sample mode: tar.gz and zip, path-traversal rejection, bytes transferred
# ---------------------------------------------------------------------------


def test_sample_tar_gz_stops_after_n_and_rejects_traversal():
    good = [(f"corpus/audio/{i}.wav", _wav_bytes(freq=200 + i * 10)) for i in range(5)]
    evil = ("../evil.wav", _wav_bytes())
    archive = _tar_gz_bytes([evil, *good])
    with serve(archive) as url:
        result = download.sample_tar_gz(url, 3, frozenset({".wav"}))
    assert len(result["audio"]) == 3
    names = [name for name, _ in result["audio"]]
    assert all(name.startswith("corpus/audio/") for name in names)
    assert all("evil" not in name for name in names)


def test_sample_zip_transfers_less_than_full_archive_and_rejects_traversal():
    good = [(f"corpus/audio/{i}.wav", _wav_bytes(freq=200 + i * 10)) for i in range(8)]
    evil = ("../evil.wav", _wav_bytes())
    meta = ("meta.csv", b"file,speaker,label\n0.wav,Alice,bona-fide\n")
    archive = _zip_bytes([evil, meta, *good])
    with serve(archive) as url:
        result = download.sample_zip(
            url, 3, frozenset({".wav"}), metadata_predicate=lambda n: n == "meta.csv"
        )
    assert len(result["audio"]) == 3
    names = [name for name, _ in result["audio"]]
    assert all("evil" not in name for name in names)
    assert len(result["metadata"]) == 1
    assert result["metadata"][0][0] == "meta.csv"
    assert result["bytes_transferred"] < len(archive)


def test_sample_zip_raises_clear_error_when_range_unsupported():
    good = [("corpus/audio/0.wav", _wav_bytes())]
    archive = _zip_bytes(good)
    with serve(archive, support_range=False) as url:
        with pytest.raises(download.RangeNotSupportedError):
            download.sample_zip(url, 1, frozenset({".wav"}))


def test_is_decodable_audio_rejects_garbage():
    assert download.is_decodable_audio(_wav_bytes()) is True
    assert download.is_decodable_audio(b"not an audio file") is False


# ---------------------------------------------------------------------------
# CLI: licence gate, list
# ---------------------------------------------------------------------------


def test_fetch_without_accept_license_exits_nonzero_and_touches_no_network(monkeypatch, capsys):
    def _boom(*_args, **_kwargs):
        raise AssertionError("network must not be touched before the licence gate")

    monkeypatch.setattr("urllib.request.urlopen", _boom)
    code = corpora_main(["fetch", "asvspoof2019_la"])
    assert code != 0
    captured = capsys.readouterr()
    assert "Licence" in captured.err


def test_list_command_runs(capsys):
    code = corpora_main(["list"])
    assert code == 0
    out = capsys.readouterr().out
    for corpus_id in registry.CORPORA:
        assert corpus_id in out


def test_registry_has_all_six_corpora():
    assert set(registry.CORPORA) == {
        "asvspoof2019_la",
        "asvspoof2019_pa",
        "asvspoof2021_la",
        "asvspoof2021_df",
        "asvspoof2021_pa",
        "in_the_wild",
    }
