"""Tests for shield_smb.telephony, using only synthetic, in-code audio."""

from __future__ import annotations

import math

import numpy as np
import pytest

from shield_smb.telephony import CODEC_SUBTYPES, CODECS, degrade


def _tone(freq: float, seconds: float, sr: int, amplitude: float = 0.5) -> np.ndarray:
    n = int(seconds * sr)
    t = np.arange(n) / sr
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float64)


def _noise(seconds: float, sr: int, seed: int = 0, amplitude: float = 0.3) -> np.ndarray:
    n = int(seconds * sr)
    rng = np.random.default_rng(seed)
    return (amplitude * rng.standard_normal(n)).astype(np.float64)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def _fft_magnitude_at(signal: np.ndarray, sr: int, freq: float) -> float:
    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(len(signal), 1 / sr)
    idx = int(np.argmin(np.abs(freqs - freq)))
    return float(np.abs(spectrum[idx]))


@pytest.mark.parametrize("sr", [16000, 44100, 48000])
def test_output_rate_and_length(sr):
    n = int(0.37 * sr)
    signal = _tone(1000, n / sr, sr)
    out, out_sr = degrade(signal, sr, "none")
    assert out_sr == 8000
    expected_len = math.ceil(n * 8000 / sr)
    assert abs(len(out) - expected_len) <= 1


def test_1khz_tone_survives():
    sr = 16000
    signal = _tone(1000, 0.5, sr, amplitude=0.5)
    out, _ = degrade(signal, sr, "none")
    assert _rms(out) > 0.2  # most of the passband energy should remain


def test_out_of_band_tones_strongly_attenuated():
    sr = 16000
    in_band, _ = degrade(_tone(1000, 0.5, sr), sr, "none")
    low, _ = degrade(_tone(100, 0.5, sr), sr, "none")
    high, _ = degrade(_tone(6000, 0.5, sr), sr, "none")
    assert _rms(low) < 0.1 * _rms(in_band)
    assert _rms(high) < 0.1 * _rms(in_band)


def test_high_tone_does_not_alias_into_band():
    # A 6 kHz tone resampled to 8 kHz without anti-aliasing would fold to
    # |6000 - 8000| = 2000 Hz, which sits inside the 300-3400 Hz passband.
    # resample_poly's built-in anti-alias filter must suppress it first.
    sr = 16000
    reference, out_sr = degrade(_tone(1000, 1.0, sr), sr, "none")
    aliased_candidate, _ = degrade(_tone(6000, 1.0, sr), sr, "none")
    reference_peak = _fft_magnitude_at(reference, out_sr, 1000)
    alias_peak = _fft_magnitude_at(aliased_candidate, out_sr, 2000)
    assert alias_peak < 0.1 * reference_peak


_MIN_CORRELATION = {"g711_ulaw": 0.85, "g711_alaw": 0.85, "gsm_fr": 0.5}


@pytest.mark.parametrize("codec", list(CODEC_SUBTYPES))
def test_codec_differs_from_none_but_stays_correlated(codec):
    sr = 8000
    signal = _noise(1.0, sr, seed=1)
    baseline, _ = degrade(signal, sr, "none")
    coded, _ = degrade(signal, sr, codec)
    error = _rms(coded - baseline)
    assert error > 1e-4
    correlation = np.corrcoef(coded, baseline)[0, 1]
    assert correlation > _MIN_CORRELATION[codec]


def test_g711_quantizes_to_at_most_256_levels():
    sr = 8000
    signal = _noise(1.0, sr, seed=2)
    none_out, _ = degrade(signal, sr, "none")
    ulaw_out, _ = degrade(signal, sr, "g711_ulaw")
    alaw_out, _ = degrade(signal, sr, "g711_alaw")
    assert len(np.unique(ulaw_out)) <= 256
    assert len(np.unique(alaw_out)) <= 256
    assert len(np.unique(none_out)) > 256


def test_gsm_error_exceeds_g711_and_codecs_differ_from_each_other():
    sr = 8000
    signal = _noise(1.0, sr, seed=3)
    none_out, _ = degrade(signal, sr, "none")
    ulaw_out, _ = degrade(signal, sr, "g711_ulaw")
    alaw_out, _ = degrade(signal, sr, "g711_alaw")
    gsm_out, _ = degrade(signal, sr, "gsm_fr")

    err_ulaw = _rms(ulaw_out - none_out)
    err_alaw = _rms(alaw_out - none_out)
    err_gsm = _rms(gsm_out - none_out)
    assert err_gsm > err_ulaw
    assert err_gsm > err_alaw

    assert not np.allclose(ulaw_out, alaw_out)
    assert not np.allclose(ulaw_out, gsm_out)
    assert not np.allclose(alaw_out, gsm_out)


@pytest.mark.parametrize("codec", list(CODECS))
def test_output_is_deterministic(codec):
    sr = 16000
    signal = _noise(0.3, sr, seed=4)
    out1, sr1 = degrade(signal, sr, codec)
    out2, sr2 = degrade(signal, sr, codec)
    assert sr1 == sr2
    assert np.array_equal(out1, out2)


def test_rejects_empty_input():
    with pytest.raises(ValueError):
        degrade(np.array([]), 16000, "none")


def test_rejects_non_finite_input():
    with pytest.raises(ValueError):
        degrade(np.array([0.1, float("nan"), 0.2]), 16000, "none")
    with pytest.raises(ValueError):
        degrade(np.array([0.1, float("inf"), 0.2]), 16000, "none")


def test_rejects_unknown_codec():
    with pytest.raises(ValueError):
        degrade(_tone(1000, 0.1, 16000), 16000, "opus")


def test_rejects_non_positive_sample_rate():
    with pytest.raises(ValueError):
        degrade(_tone(1000, 0.1, 16000), 0, "none")


def test_handles_clip_too_short_for_sosfiltfilt_padding():
    sr = 8000
    tiny = np.array([0.1, 0.2, -0.1], dtype=np.float64)
    out, out_sr = degrade(tiny, sr, "none")
    assert out_sr == 8000
    assert len(out) == len(tiny)
    assert np.isfinite(out).all()


def test_handles_single_sample_input():
    out, out_sr = degrade(np.array([0.5]), 8000, "none")
    assert out_sr == 8000
    assert len(out) == 1


def test_input_already_at_8khz():
    signal = _tone(1000, 0.25, 8000)
    out, out_sr = degrade(signal, 8000, "none")
    assert out_sr == 8000
    assert abs(len(out) - len(signal)) <= 1


def test_stereo_input_is_downmixed():
    sr = 16000
    mono = _tone(1000, 0.2, sr)
    stereo = np.stack([mono, mono], axis=1)
    out_mono, _ = degrade(mono, sr, "none")
    out_stereo, _ = degrade(stereo, sr, "none")
    assert np.allclose(out_mono, out_stereo)


def test_output_is_clipped_to_unit_range():
    sr = 8000
    loud = _tone(1000, 0.2, sr, amplitude=5.0)
    out, _ = degrade(loud, sr, "none")
    assert out.max() <= 1.0
    assert out.min() >= -1.0
