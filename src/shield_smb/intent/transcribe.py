"""Telephone-band degradation + faster-whisper transcription of TTS clips.

The classifier is trained and evaluated on what Whisper actually hears after
a clip has been pushed through :func:`shield_smb.telephony.degrade`, not on
the original script text -- see scripts/intent_corpus/README.md. faster-
whisper's feature extractor expects a 1-D float32 array sampled at 16 kHz
(the model itself never sees 8 kHz phone-band audio directly), so the 8 kHz
output of ``degrade`` is upsampled back to 16 kHz with
``scipy.signal.resample_poly(x, 2, 1)`` before transcription.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from shield_smb.telephony import degrade

DEFAULT_WHISPER_MODEL = "small.en"
DEFAULT_CODEC = "g711_ulaw"
WHISPER_SAMPLE_RATE = 16000
TRANSCRIPT_CACHE_ROOT = Path("data/intent/transcripts")


def load_whisper_model(
    model_size: str = DEFAULT_WHISPER_MODEL, download_root: Path | str | None = None
):
    """Load a faster-whisper model for CPU int8 inference.

    Imports ``faster_whisper`` lazily so modules that only need the
    classifier can be used without the optional ``asr`` dependency group.
    """
    from faster_whisper import WhisperModel

    return WhisperModel(
        model_size,
        device="cpu",
        compute_type="int8",
        download_root=str(download_root) if download_root else None,
    )


def _load_audio(path_or_array: str | Path | np.ndarray, sample_rate: int | None):
    if isinstance(path_or_array, np.ndarray):
        if sample_rate is None:
            raise ValueError("sample_rate is required when passing an array")
        return path_or_array, sample_rate
    audio, sr = sf.read(str(path_or_array), dtype="float64")
    return audio, sr


def transcribe(
    path_or_array: str | Path | np.ndarray,
    model: Any,
    *,
    sample_rate: int | None = None,
    codec: str = DEFAULT_CODEC,
) -> str:
    """Degrade, upsample and transcribe a clip; return the joined text.

    ``model`` is a ``faster_whisper.WhisperModel`` (or anything with the same
    ``.transcribe(array, language=..., beam_size=...)`` -> ``(segments,
    info)`` interface, which is what the tests substitute a fake for).
    """
    audio, sr = _load_audio(path_or_array, sample_rate)
    degraded, degraded_sr = degrade(audio, sr, codec)
    resampled = resample_poly(degraded, 2, 1).astype(np.float32)
    assert degraded_sr * 2 == WHISPER_SAMPLE_RATE

    segments, _info = model.transcribe(resampled, language="en", beam_size=5)
    # segments is a generator: must be iterated to actually run inference.
    return " ".join(segment.text.strip() for segment in segments).strip()


def sha256_of_file(path: str | Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def transcript_cache_path(
    script_id: str, codec: str, root: Path | str = TRANSCRIPT_CACHE_ROOT
) -> Path:
    return Path(root) / codec / f"{script_id}.json"


def read_transcript_cache(path: Path | str) -> dict[str, Any] | None:
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_transcript_cache(
    path: Path | str,
    *,
    text: str,
    model_name: str,
    codec: str,
    audio_sha256: str,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "text": text,
                "model_name": model_name,
                "codec": codec,
                "audio_sha256": audio_sha256,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
