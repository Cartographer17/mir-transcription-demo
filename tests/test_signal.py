"""DFT matches the FFT, and the STFT matches librosa on a known tone."""

import numpy as np
import librosa

from mir_demo.signal import direct_dft, fft_spectrum, magnitude_spectrogram, stft


def test_direct_dft_matches_numpy_fft():
    rng = np.random.default_rng(0)
    frame = rng.normal(size=64)
    direct = direct_dft(frame)
    fast = fft_spectrum(frame)
    assert np.max(np.abs(direct - fast)) < 1e-8


def test_stft_matches_librosa_and_peaks_at_440_hz():
    sample_rate = 22050
    times = np.arange(int(sample_rate * 0.5)) / sample_rate
    tone = 0.2 * np.sin(2 * np.pi * 440 * times)
    ours, freqs, _frame_times = stft(tone)
    reference = librosa.stft(
        tone,
        n_fft=2048,
        hop_length=220,
        win_length=2048,
        window="hann",
        center=True,
        pad_mode="constant",
    )
    assert ours.shape == reference.shape
    assert np.allclose(ours, reference, rtol=1e-5, atol=1e-6)
    magnitude, spec_freqs, _times = magnitude_spectrogram(tone)
    # A middle frame should peak at the bin nearest 440 Hz.
    middle = magnitude.shape[1] // 2
    peak_hz = float(spec_freqs[int(np.argmax(magnitude[:, middle]))])
    assert abs(peak_hz - 440.0) <= (sample_rate / 2048)
