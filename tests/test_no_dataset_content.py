"""Guard rail: dataset audio/archives must never be committed to the repo."""

from __future__ import annotations

import subprocess
from pathlib import Path

_BLOCKED_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg", ".zip", ".tar", ".gz")
_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_no_audio_archive_or_data_dir_content_is_tracked():
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = result.stdout.splitlines()
    offenders = [
        path
        for path in tracked
        if path.lower().endswith(_BLOCKED_SUFFIXES) or path.startswith("data/")
    ]
    assert offenders == []
