"""Pitch and onset methods on signals whose answers are known by construction."""

import numpy as np

from mir_demo.onset import spectral_flux_onsets
from mir_demo.pitch import autocorrelation_f0, yin_f0


def _tone(frequency, seconds=1.0, sample_rate=22050, amplitude=0.2):
    times = np.arange(int(sample_rate * seconds)) / sample_rate
    return amplitude * np.sin(2 * np.pi * frequency * times)


def _middle_errors(result, frequency):
    times = result["times_s"]
    middle = (times > 0.25) & (times < 0.75)
    voiced = result["voiced"][middle] & (result["f0_hz"][middle] > 0)
    # Fraction of the middle frames, not of the whole file.
    assert np.mean(voiced) > 0.9
    cents = np.abs(1200 * np.log2(result["f0_hz"][middle][voiced] / frequency))
    return cents


def test_autocorrelation_on_440_hz():
    cents = _middle_errors(autocorrelation_f0(_tone(440.0)), 440.0)
    assert np.median(cents) < 10


def test_yin_on_440_hz():
    cents = _middle_errors(yin_f0(_tone(440.0)), 440.0)
    assert np.median(cents) < 10


def test_spectral_flux_finds_two_bursts():
    sample_rate = 22050
    audio = np.zeros(int(sample_rate * 2.0))
    rng = np.random.default_rng(1)
    expected = [0.40, 1.30]
    for onset in expected:
        start = int(onset * sample_rate)
        length = int(0.03 * sample_rate)
        audio[start : start + length] += 0.8 * rng.normal(size=length)
    found = spectral_flux_onsets(audio, sample_rate=sample_rate)["onset_times_s"]
    assert found.size == 2
    for onset in expected:
        assert np.min(np.abs(found - onset)) < 0.05
