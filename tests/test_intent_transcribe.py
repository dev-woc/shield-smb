"""Tests for shield_smb.intent.transcribe using a fake WhisperModel.

The real faster-whisper and piper-tts packages live in the optional ``asr``
dependency group that CI never installs, so every test here either uses a
fake model or is guarded with ``pytest.importorskip``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from shield_smb.intent.transcribe import WHISPER_SAMPLE_RATE, transcribe


@dataclass
class _FakeSegment:
    text: str


class _FakeWhisperModel:
    """Records the array it was called with and returns canned segments."""

    def __init__(self, segment_texts: list[str]):
        self.segment_texts = segment_texts
        self.received_array: np.ndarray | None = None
        self.received_kwargs: dict | None = None

    def transcribe(self, array, **kwargs):
        self.received_array = array
        self.received_kwargs = kwargs

        def _segments():
            for text in self.segment_texts:
                yield _FakeSegment(text=text)

        return _segments(), {"language": "en"}


def test_transcribe_passes_16khz_float32_array_to_model():
    sr = 16000
    n = int(0.3 * sr)
    t = np.arange(n) / sr
    tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float64)

    model = _FakeWhisperModel([" hello ", "world "])
    transcribe(tone, model, sample_rate=sr, codec="none")

    assert model.received_array is not None
    assert model.received_array.dtype == np.float32
    assert model.received_array.ndim == 1
    # degrade() resamples to 8kHz; transcribe() must upsample back to 16kHz.
    expected_len = n * WHISPER_SAMPLE_RATE // sr
    assert abs(len(model.received_array) - expected_len) <= 2
    assert model.received_kwargs["language"] == "en"
    assert model.received_kwargs["beam_size"] == 5


def test_transcribe_joins_segments_generator():
    sr = 16000
    tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)).astype(np.float64)
    model = _FakeWhisperModel(["Hello,", "this is a test."])
    text = transcribe(tone, model, sample_rate=sr, codec="none")
    assert text == "Hello, this is a test."


def test_transcribe_requires_sample_rate_for_array_input():
    tone = np.zeros(1000, dtype=np.float64)
    model = _FakeWhisperModel(["x"])
    with pytest.raises(ValueError):
        transcribe(tone, model, codec="none")


def test_real_faster_whisper_importable():
    pytest.importorskip("faster_whisper")
    from shield_smb.intent.transcribe import load_whisper_model

    assert callable(load_whisper_model)


def test_real_piper_importable():
    pytest.importorskip("piper_tts")
    from shield_smb.intent.tts import synthesize

    assert callable(synthesize)
