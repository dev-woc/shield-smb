"""Tests for shield_smb.corpora.download's size/resume integrity checks:
truncated transfers, a 206 that resumes at the wrong offset, and a 416 on a
.part that's already complete. All network access is a local http.server
bound to 127.0.0.1 with synthetic content -- nothing here talks to the real
internet.
"""

from __future__ import annotations

import contextlib
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from shield_smb.corpora import download
from test_corpora import serve

_RANGE_RE = re.compile(r"bytes=(\d+)-(\d*)")


@contextlib.contextmanager
def _serve_handler(handler_cls: type[BaseHTTPRequestHandler]):
    server = HTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        thread.join()


def _truncating_handler(
    content: bytes, *, truncate_to: int, support_range: bool = True
) -> type[BaseHTTPRequestHandler]:
    """Declares the full Content-Length but only ever writes ``truncate_to``
    bytes of the body before closing the connection."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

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
                self.send_response(206)
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(content)}")
                self.end_headers()
                self.wfile.write(chunk[:truncate_to])
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content[:truncate_to])
            self.close_connection = True

        def log_message(self, fmt: str, *args) -> None:  # silence test output
            pass

    return Handler


def _wrong_offset_handler(content: bytes) -> type[BaseHTTPRequestHandler]:
    """Always resumes one byte later than whatever offset was requested."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_HEAD(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()

        def do_GET(self) -> None:
            range_header = self.headers.get("Range")
            if range_header:
                match = _RANGE_RE.match(range_header)
                requested_start = int(match.group(1))
                wrong_start = requested_start + 1
                end = len(content) - 1
                chunk = content[wrong_start : end + 1]
                self.send_response(206)
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Content-Range", f"bytes {wrong_start}-{end}/{len(content)}")
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

        def log_message(self, fmt: str, *args) -> None:  # silence test output
            pass

    return Handler


def _handler_with_416(content: bytes) -> type[BaseHTTPRequestHandler]:
    """Normal Range support, but replies 416 when the start is out of range."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_HEAD(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()

        def do_GET(self) -> None:
            range_header = self.headers.get("Range")
            if range_header:
                match = _RANGE_RE.match(range_header)
                start = int(match.group(1))
                if start >= len(content):
                    self.send_response(416)
                    self.send_header("Content-Length", "0")
                    self.send_header("Content-Range", f"bytes */{len(content)}")
                    self.end_headers()
                    return
                end = int(match.group(2)) if match.group(2) else len(content) - 1
                end = min(end, len(content) - 1)
                chunk = content[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(content)}")
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

        def log_message(self, fmt: str, *args) -> None:  # silence test output
            pass

    return Handler


# ---------------------------------------------------------------------------
# Truncated 200: no registered size or checksum
# ---------------------------------------------------------------------------


def test_truncated_200_no_registered_size_keeps_part_then_resumes(tmp_path):
    content = bytes(range(256)) * 40
    handler = _truncating_handler(content, truncate_to=1000)
    with _serve_handler(handler) as url, pytest.raises(download.IncompleteDownloadError):
        download.download_full(url, "f.bin", tmp_path)

    part_path = tmp_path / "f.bin.part"
    assert part_path.read_bytes() == content[:1000]
    assert not (tmp_path / "f.bin").exists()

    # A second call against a healthy server resumes from that .part and
    # yields identical content.
    with serve(content, support_range=True) as url:
        result = download.download_full(url, "f.bin", tmp_path)
    assert result.bytes == len(content)
    assert (tmp_path / "f.bin").read_bytes() == content
    assert not part_path.exists()


# ---------------------------------------------------------------------------
# Truncated 206
# ---------------------------------------------------------------------------


def test_truncated_206_keeps_part(tmp_path):
    content = bytes(range(256)) * 40
    part_path = tmp_path / "f2.bin.part"
    part_path.write_bytes(content[:2000])
    handler = _truncating_handler(content, truncate_to=500)
    with _serve_handler(handler) as url, pytest.raises(download.IncompleteDownloadError):
        download.download_full(url, "f2.bin", tmp_path)

    assert part_path.read_bytes() == content[:2000] + content[2000:2500]
    assert not (tmp_path / "f2.bin").exists()


# ---------------------------------------------------------------------------
# 206 with the wrong start offset
# ---------------------------------------------------------------------------


def test_206_wrong_start_offset_leaves_part_unchanged(tmp_path):
    content = bytes(range(256)) * 40
    part_path = tmp_path / "f3.bin.part"
    original_partial = content[:2000]
    part_path.write_bytes(original_partial)
    handler = _wrong_offset_handler(content)
    with _serve_handler(handler) as url, pytest.raises(download.IncompleteDownloadError):
        download.download_full(url, "f3.bin", tmp_path)

    assert part_path.read_bytes() == original_partial
    assert not (tmp_path / "f3.bin").exists()


# ---------------------------------------------------------------------------
# 416 with a complete .part
# ---------------------------------------------------------------------------


def test_416_with_complete_part_finalises_file(tmp_path):
    content = bytes(range(256)) * 40
    part_path = tmp_path / "f4.bin.part"
    part_path.write_bytes(content)
    handler = _handler_with_416(content)
    with _serve_handler(handler) as url:
        result = download.download_full(url, "f4.bin", tmp_path)

    assert result.bytes == len(content)
    assert result.server_size == len(content)
    assert (tmp_path / "f4.bin").read_bytes() == content
    assert not part_path.exists()


# ---------------------------------------------------------------------------
# Total below expected_size
# ---------------------------------------------------------------------------


def test_total_below_expected_size_keeps_part(tmp_path):
    content = bytes(range(256)) * 40
    with serve(content, support_range=True) as url, pytest.raises(ValueError, match="expected"):
        download.download_full(url, "f5.bin", tmp_path, expected_size=len(content) + 1)

    part_path = tmp_path / "f5.bin.part"
    assert part_path.read_bytes() == content
    assert not (tmp_path / "f5.bin").exists()
