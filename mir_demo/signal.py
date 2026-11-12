"""DFT, FFT, and STFT.

The direct DFT is the definition students can read. The FFT is NumPy's
implementation of the same transform. The STFT is a sequence of windowed FFTs.
None of these three emits notes.
"""

from __future__ import annotations

import numpy as np
from scipy.signal.windows import hann

from mir_demo.constants import FRAME_LENGTH, HOP_LENGTH, N_FFT, SAMPLE_RATE


def direct_dft(samples: np.ndarray) -> np.ndarray:
    """Compute the length-N DFT by the definition.

    ``X[k] = sum_n x[n] exp(-2 π i k n / N)``.
    This is O(N²). Use it on short frames to show the definition, not on
    whole recordings.
    """
    x = np.asarray(samples, dtype=np.float64)
    n = x.shape[0]
    indices = np.arange(n)
    k = indices.reshape(-1, 1)
    twiddle = np.exp(-2j * np.pi * k * indices / n)
    return twiddle @ x


def fft_spectrum(samples: np.ndarray) -> np.ndarray:
    """NumPy FFT of a real frame, matching ``direct_dft`` on the full spectrum."""
    return np.fft.fft(np.asarray(samples, dtype=np.float64))


def rfft_magnitude_db(frame: np.ndarray, sample_rate: int = SAMPLE_RATE) -> tuple[np.ndarray, np.ndarray]:
    """One-sided magnitude spectrum in dB of a single frame, with a Hann window."""
    window = hann(frame.shape[0], sym=False)
    spectrum = np.fft.rfft(np.asarray(frame, dtype=np.float64) * window)
    magnitude = np.abs(spectrum)
    db = 20.0 * np.log10(np.maximum(magnitude, 1e-12))
    freqs = np.fft.rfftfreq(frame.shape[0], d=1.0 / sample_rate)
    return freqs, db


def frame_signal(
    audio: np.ndarray,
    frame_length: int = FRAME_LENGTH,
    hop_length: int = HOP_LENGTH,
    center: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return frames shaped ``(frame_length, n_frames)`` and center times in seconds.

    With ``center=True`` the signal is zero-padded by ``frame_length // 2`` on
    each side, so frame ``t`` is centered at sample ``t * hop_length``.
    """
    y = np.asarray(audio, dtype=np.float64)
    if center:
        pad = frame_length // 2
        y = np.pad(y, (pad, pad), mode="constant")
    if y.shape[0] < frame_length:
        raise ValueError("Audio is shorter than one frame even after padding.")
    n_frames = 1 + (y.shape[0] - frame_length) // hop_length
    frames = np.lib.stride_tricks.sliding_window_view(y, frame_length)[::hop_length]
    frames = frames[:n_frames].T.copy()
    times = np.arange(n_frames, dtype=np.float64) * hop_length / SAMPLE_RATE
    return frames, times


def stft(
    audio: np.ndarray,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    center: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hann-windowed real STFT.

    Returns complex STFT shaped ``(n_fft // 2 + 1, n_frames)``, frequencies in
    Hz, and frame-center times in seconds. Each column is ``rfft(frame * hann)``.
    There is no extra scale factor.
    """
    frames, times = frame_signal(audio, frame_length=n_fft, hop_length=hop_length, center=center)
    # Periodic Hann, the same window an STFT uses so that overlapping frames
    # form a constant overlap-add family. ``sym=False`` is the periodic form.
    window = hann(n_fft, sym=False).reshape(-1, 1)
    spectrum = np.fft.rfft(frames * window, axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / SAMPLE_RATE)
    return spectrum, freqs, times


def magnitude_spectrogram(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    spectrum, freqs, times = stft(audio)
    return np.abs(spectrum), freqs, times
