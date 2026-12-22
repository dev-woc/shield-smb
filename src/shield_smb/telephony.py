"""Telephone-band degradation: resample, band-limit and (optionally) codec a clip.

Pipeline: validate -> downmix to mono -> anti-aliased resample to 8 kHz ->
300-3400 Hz Butterworth band-pass (G.712, ITU-T G.712 11/96) -> clip to
[-1, 1] -> an optional real codec round trip through libsndfile (G.711 mu-law/
A-law, or GSM 06.10).

What this does NOT simulate: packet loss, jitter/reordering, AMR, or Opus.
Those matter for real VoIP calls but are out of scope here -- this module only
covers the PSTN-era codecs libsndfile can round-trip losslessly in-process.
"""

from __future__ import annotations

import io
import math

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

TARGET_SAMPLE_RATE = 8000
BAND_LOW_HZ = 300
BAND_HIGH_HZ = 3400
BUTTERWORTH_ORDER = 4

CODEC_SUBTYPES: dict[str, str] = {
    "g711_ulaw": "ULAW",
    "g711_alaw": "ALAW",
    "gsm_fr": "GSM610",
}
CODECS: tuple[str, ...] = ("none", *CODEC_SUBTYPES)

_BANDPASS_SOS = butter(
    BUTTERWORTH_ORDER,
    [BAND_LOW_HZ, BAND_HIGH_HZ],
    btype="bandpass",
    fs=TARGET_SAMPLE_RATE,
    output="sos",
)


def _validate(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float64)
    if audio.size == 0:
        raise ValueError("audio is empty")
    if not np.isfinite(audio).all():
        raise ValueError("audio contains NaN or infinite samples")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    return audio


def _downmix(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio
    if audio.ndim == 2:
        return audio.mean(axis=1)
    raise ValueError(f"expected mono or (n_samples, n_channels) audio, got shape {audio.shape}")


def _resample_to_8k(mono: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate == TARGET_SAMPLE_RATE:
        return mono
    g = math.gcd(TARGET_SAMPLE_RATE, sample_rate)
    up, down = TARGET_SAMPLE_RATE // g, sample_rate // g
    return resample_poly(mono, up, down)


def _bandpass(mono_8k: np.ndarray) -> np.ndarray:
    if mono_8k.size <= 1:
        return mono_8k
    default_padlen = 3 * (2 * _BANDPASS_SOS.shape[0] + 1)
    padlen = min(default_padlen, mono_8k.size - 1)
    return sosfiltfilt(_BANDPASS_SOS, mono_8k, padlen=padlen)


def _match_length(signal: np.ndarray, n: int) -> np.ndarray:
    if signal.size == n:
        return signal
    if signal.size > n:
        return signal[:n]
    return np.pad(signal, (0, n - signal.size))


def _codec_roundtrip(signal: np.ndarray, subtype: str) -> np.ndarray:
    if not sf.check_format("WAV", subtype):
        raise RuntimeError(
            f"The installed libsndfile/soundfile cannot write WAV subtype {subtype!r}; "
            "refusing to silently fall back to an unencoded signal."
        )
    buf = io.BytesIO()
    sf.write(buf, signal, TARGET_SAMPLE_RATE, format="WAV", subtype=subtype)
    buf.seek(0)
    decoded, sr = sf.read(buf, dtype="float32")
    assert sr == TARGET_SAMPLE_RATE
    return decoded


def degrade(audio: np.ndarray, sample_rate: int, codec: str) -> tuple[np.ndarray, int]:
    """Degrade ``audio`` (captured at ``sample_rate`` Hz) to telephone band.

    Returns ``(samples, 8000)`` where ``samples`` is float32 mono, clipped to
    [-1, 1]. ``codec`` is one of ``"none"``, ``"g711_ulaw"``, ``"g711_alaw"``,
    or ``"gsm_fr"``.
    """
    if codec not in CODECS:
        raise ValueError(f"Unknown codec {codec!r}; expected one of {CODECS}")

    validated = _validate(audio, sample_rate)
    mono = _downmix(validated)
    resampled = _resample_to_8k(mono, sample_rate)
    filtered = _bandpass(resampled)
    clipped = np.clip(filtered, -1.0, 1.0).astype(np.float32)

    if codec == "none":
        return clipped, TARGET_SAMPLE_RATE

    subtype = CODEC_SUBTYPES[codec]
    coded = _codec_roundtrip(clipped, subtype)
    coded = _match_length(coded, clipped.size)
    coded = np.clip(coded, -1.0, 1.0).astype(np.float32)
    return coded, TARGET_SAMPLE_RATE
