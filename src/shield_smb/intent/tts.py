"""Offline TTS synthesis of corpus scripts via Piper.

Piper (``piper-tts``, GPL-3.0-or-later) is a data-generation tool only: it is
never imported by the shipped classifier, only by this module and the
``synthesize`` CLI subcommand, both of which live in the optional ``asr``
dependency group that CI never installs. The default voice,
``en_US-ljspeech-medium``, was trained on the public-domain LJ Speech
dataset -- see scripts/intent_corpus/README.md for the licensing rationale
(and why ``en_US-lessac-medium`` must not be substituted).
"""

from __future__ import annotations

import os
import wave
from pathlib import Path

DEFAULT_VOICE_PATH = Path("models/piper/en_US-ljspeech-medium.onnx")
VOICE_ENV_VAR = "SHIELD_SMB_PIPER_VOICE"


def default_voice_path() -> Path:
    env = os.environ.get(VOICE_ENV_VAR)
    return Path(env) if env else DEFAULT_VOICE_PATH


def synthesize(text: str, out_path: Path, voice_path: Path | None = None) -> Path:
    """Synthesize ``text`` to a 16-bit mono WAV file at ``out_path``.

    Imports ``piper_tts`` lazily so that modules which don't need TTS (the
    classifier, the eval harness's non-synthesize subcommands) can be used
    without the optional ``asr`` dependency group installed.
    """
    from piper_tts import PiperVoice

    path = voice_path or default_voice_path()
    voice = PiperVoice.load(str(path))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)
    return out_path
