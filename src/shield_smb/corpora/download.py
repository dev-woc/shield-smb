"""Download and safe extraction for corpus archives.

Two modes:

- **Full**: stream the whole archive to a ``.part`` file (resumable via HTTP
  Range), verify size and checksum, then rename into place. If the server
  ignores our Range header (replies 200 instead of 206) the partial file is
  discarded and the download restarts from zero rather than silently
  corrupting the file by appending to the wrong offset.
- **Sample**: extract only the first N audio members without ever downloading
  the whole archive. ``.tar.gz`` is read as a forward-only gzip stream
  (``tarfile`` mode ``r|gz``) and we stop as soon as N audio members have been
  read. ``.zip`` needs its central directory, which lives at the end of the
  file, so we instead expose a small seekable file-like object that issues
  HTTP Range requests on demand and hand that to :class:`zipfile.ZipFile`.

Both extraction paths reject absolute paths, ``..`` traversal, symlinks/
hardlinks and device entries before writing anything to disk.
"""

from __future__ import annotations

import hashlib
import io
import stat
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

from shield_smb.corpora.registry import Checksum

DEFAULT_TIMEOUT = 60
CHUNK_SIZE = 1 << 20


class RangeNotSupportedError(RuntimeError):
    """The server did not honor an HTTP Range request."""


class ChecksumMismatchError(ValueError):
    pass


class UnsafeArchiveMemberError(ValueError):
    pass


def safe_relpath(name: str) -> str:
    """Normalise an archive member path, rejecting traversal/absolute paths."""
    normalised = name.replace("\\", "/")
    if normalised.startswith("/") or (len(normalised) > 1 and normalised[1] == ":"):
        raise UnsafeArchiveMemberError(f"unsafe archive member path (absolute): {name!r}")
    parts = [p for p in normalised.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise UnsafeArchiveMemberError(f"unsafe archive member path (traversal): {name!r}")
    if not parts:
        raise UnsafeArchiveMemberError(f"empty archive member path: {name!r}")
    return "/".join(parts)


def is_audio_filename(name: str, audio_exts: frozenset[str]) -> bool:
    return any(name.lower().endswith(ext) for ext in audio_exts)


def is_decodable_audio(data: bytes) -> bool:
    """Best-effort check that ``data`` actually decodes, not just has a valid header.

    Some real-world archives contain files that pass header inspection (e.g.
    ``soundfile.info``) but fail a full decode -- observed in practice with a
    subset of ASVspoof 2021 FLAC files against libsndfile 1.2.2 ("flac decoder
    lost sync" / "unknown error in flac decoder", a known regression in that
    version's embedded FLAC decoder). Sampling skips such files rather than
    silently counting them as part of the requested N.
    """
    try:
        with io.BytesIO(data) as buf:
            sf.read(buf)
    except Exception:
        return False
    return True


def _is_safe_tar_member(member: tarfile.TarInfo) -> bool:
    if member.issym() or member.islnk() or member.isdev():
        return False
    try:
        safe_relpath(member.name)
    except UnsafeArchiveMemberError:
        return False
    return True


def _is_safe_zip_member(info: zipfile.ZipInfo) -> bool:
    try:
        safe_relpath(info.filename)
    except UnsafeArchiveMemberError:
        return False
    mode = (info.external_attr >> 16) & 0xFFFF
    if mode and stat.S_ISLNK(mode):
        return False
    return True


# ---------------------------------------------------------------------------
# Full, resumable download
# ---------------------------------------------------------------------------


@dataclass
class DownloadResult:
    filename: str
    url: str
    bytes: int
    checksum_algorithm: str
    checksum_computed: str
    checksum_expected: str | None
    verified: bool | str  # True, False is never returned (we raise instead); "unverified" otherwise
    path: Path


def download_full(
    url: str,
    filename: str,
    archives_dir: Path,
    *,
    expected_size: int | None = None,
    checksum: Checksum | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> DownloadResult:
    archives_dir.mkdir(parents=True, exist_ok=True)
    final_path = archives_dir / filename
    part_path = archives_dir / f"{filename}.part"

    algo = checksum.algorithm if checksum is not None else "sha256"

    resume_pos = part_path.stat().st_size if part_path.exists() else 0
    hasher = hashlib.new(algo)
    if resume_pos > 0:
        with part_path.open("rb") as existing:
            for chunk in iter(lambda: existing.read(CHUNK_SIZE), b""):
                hasher.update(chunk)

    headers = {"Range": f"bytes={resume_pos}-"} if resume_pos > 0 else {}
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        status = getattr(response, "status", 200)
        if resume_pos > 0 and status == 200:
            # Server ignored our Range header: restart cleanly from scratch.
            resume_pos = 0
            hasher = hashlib.new(algo)
            mode = "wb"
        elif status == 206:
            mode = "ab" if resume_pos > 0 else "wb"
        elif status == 200:
            mode = "wb"
        else:
            raise RuntimeError(f"unexpected HTTP status {status} downloading {url}")

        with part_path.open(mode) as out:
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                out.write(chunk)
                hasher.update(chunk)

    total_bytes = part_path.stat().st_size
    if expected_size is not None and total_bytes != expected_size:
        part_path.unlink(missing_ok=True)
        raise ValueError(
            f"{filename}: expected {expected_size} bytes, got {total_bytes} (download discarded)"
        )

    computed = hasher.hexdigest()
    if checksum is not None:
        if computed.lower() != checksum.value.lower():
            part_path.unlink(missing_ok=True)
            raise ChecksumMismatchError(
                f"{filename}: {algo} mismatch (expected {checksum.value}, got {computed})"
            )
        verified: bool | str = True
    else:
        verified = "unverified"

    part_path.replace(final_path)
    return DownloadResult(
        filename=filename,
        url=url,
        bytes=total_bytes,
        checksum_algorithm=algo,
        checksum_computed=computed,
        checksum_expected=checksum.value if checksum is not None else None,
        verified=verified,
        path=final_path,
    )


# ---------------------------------------------------------------------------
# Sample mode: tar.gz (streaming, forward-only)
# ---------------------------------------------------------------------------


def sample_tar_gz(
    url: str,
    n: int,
    audio_exts: frozenset[str],
    *,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Stream ``url`` as gzip'd tar and collect up to ``n`` decodable audio members.

    Stops reading as soon as ``n`` audio members that actually decode have
    been collected (see :func:`is_decodable_audio`); never buffers the whole
    archive. Returns ``{"audio": [(name, bytes), ...], "skipped": [name, ...]}``
    where "skipped" lists audio-looking members that failed to decode.
    """
    results: list[tuple[str, bytes]] = []
    skipped: list[str] = []
    request = urllib.request.Request(url)
    response = urllib.request.urlopen(request, timeout=timeout)
    try:
        with tarfile.open(fileobj=response, mode="r|gz") as tar:
            for member in tar:
                if len(results) >= n:
                    break
                if not member.isfile():
                    continue
                if not is_audio_filename(member.name, audio_exts):
                    continue
                if not _is_safe_tar_member(member):
                    continue
                extracted = tar.extractfile(member)
                if extracted is None:
                    continue
                data = extracted.read()
                if not is_decodable_audio(data):
                    skipped.append(member.name)
                    continue
                results.append((member.name, data))
    finally:
        response.close()
    return {"audio": results, "skipped": skipped}


# ---------------------------------------------------------------------------
# Sample mode: zip (seekable HTTP Range file object)
# ---------------------------------------------------------------------------


class RangeHTTPFile(io.RawIOBase):
    """A read-only, seekable file-like object backed by HTTP Range requests."""

    def __init__(self, url: str, *, timeout: int = DEFAULT_TIMEOUT) -> None:
        self.url = url
        self.timeout = timeout
        self.pos = 0
        self.bytes_transferred = 0
        self._size = self._fetch_size()

    def _fetch_size(self) -> int:
        request = urllib.request.Request(self.url, method="HEAD")
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            size = response.headers.get("Content-Length")
        if size is None:
            raise RangeNotSupportedError(
                f"{self.url}: server did not report Content-Length on HEAD; "
                "cannot sample a zip without a known length"
            )
        return int(size)

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self._size + offset
        else:
            raise ValueError(f"invalid whence {whence}")
        return self.pos

    def readinto(self, b: bytearray) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)

    def read(self, n: int | None = -1) -> bytes:
        if self.pos >= self._size:
            return b""
        if n is None or n < 0:
            end = self._size - 1
        else:
            if n == 0:
                return b""
            end = min(self.pos + n - 1, self._size - 1)
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            status = getattr(response, "status", 200)
            if status != 206:
                raise RangeNotSupportedError(
                    f"{self.url}: server replied {status} to a Range request "
                    "(expected 206); cannot sample this zip"
                )
            data = response.read()
        self.pos += len(data)
        self.bytes_transferred += len(data)
        return data


def sample_zip(
    url: str,
    n: int,
    audio_exts: frozenset[str],
    *,
    metadata_predicate=lambda name: False,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Sample a remote zip without downloading it in full.

    Reads the central directory, then the files matched by
    ``metadata_predicate`` plus the first ``n`` decodable audio members (see
    :func:`is_decodable_audio`), via HTTP Range requests. Returns a dict with
    "audio", "metadata" ((name, bytes) lists), "skipped" (audio-looking
    members that failed to decode) and "bytes_transferred".
    """
    range_file = RangeHTTPFile(url, timeout=timeout)
    with zipfile.ZipFile(range_file) as zf:
        names = zf.namelist()
        audio_candidates = [nm for nm in names if is_audio_filename(nm, audio_exts)]
        metadata_names = [nm for nm in names if metadata_predicate(nm)]

        audio_files = []
        skipped = []
        for name in audio_candidates:
            if len(audio_files) >= n:
                break
            info = zf.getinfo(name)
            if not _is_safe_zip_member(info):
                continue
            data = zf.read(name)
            if not is_decodable_audio(data):
                skipped.append(name)
                continue
            audio_files.append((name, data))

        metadata_files = []
        for name in metadata_names:
            info = zf.getinfo(name)
            if not _is_safe_zip_member(info):
                continue
            metadata_files.append((name, zf.read(name)))

    return {
        "audio": audio_files,
        "metadata": metadata_files,
        "skipped": skipped,
        "bytes_transferred": range_file.bytes_transferred,
    }


def write_extracted_member(dest_root: Path, member_name: str, data: bytes) -> Path:
    relpath = safe_relpath(member_name)
    dest_path = dest_root / relpath
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(data)
    return dest_path


# ---------------------------------------------------------------------------
# Full extraction of an already-downloaded archive
# ---------------------------------------------------------------------------


def extract_archive_full(archive_path: Path, dest_root: Path) -> list[str]:
    """Safely extract every member of a local archive; returns extracted relpaths."""
    name = archive_path.name.lower()
    if name.endswith(".tar.gz") or name.endswith(".tgz"):
        return _extract_tar_full(archive_path, dest_root)
    if name.endswith(".zip"):
        return _extract_zip_full(archive_path, dest_root)
    raise ValueError(f"don't know how to extract {archive_path.name!r}")


def _extract_tar_full(archive_path: Path, dest_root: Path) -> list[str]:
    extracted = []
    with tarfile.open(archive_path, mode="r:gz") as tar:
        for member in tar:
            if not (member.isfile() or member.isdir()):
                continue
            if not _is_safe_tar_member(member) and member.isfile():
                continue
            if member.isdir():
                try:
                    relpath = safe_relpath(member.name)
                except UnsafeArchiveMemberError:
                    continue
                (dest_root / relpath).mkdir(parents=True, exist_ok=True)
                continue
            extracted_file = tar.extractfile(member)
            if extracted_file is None:
                continue
            path = write_extracted_member(dest_root, member.name, extracted_file.read())
            extracted.append(str(path.relative_to(dest_root)))
    return extracted


def _extract_zip_full(archive_path: Path, dest_root: Path) -> list[str]:
    extracted = []
    with zipfile.ZipFile(archive_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if not _is_safe_zip_member(info):
                continue
            data = zf.read(info.filename)
            path = write_extracted_member(dest_root, info.filename, data)
            extracted.append(str(path.relative_to(dest_root)))
    return extracted
