"""Monophonic fundamental-frequency estimators.

Autocorrelation and YIN each return one frequency per frame, or unvoiced.
They are not transcription systems and they are not scored on chords.
pYIN is ``librosa.pyin`` (librosa's implementation of Mauch and Dixon, 2014).
"""

from __future__ import annotations

import numpy as np
from scipy.signal.windows import hann

from mir_demo.constants import (
    AUTOCORR_VOICING_THRESHOLD,
    FRAME_LENGTH,
    HOP_LENGTH,
    PITCH_FMAX_HZ,
    PITCH_FMIN_HZ,
    SAMPLE_RATE,
    SILENCE_RMS,
    YIN_THRESHOLD,
)
from mir_demo.signal import frame_signal


def _parabolic_peak(values: np.ndarray, index: int) -> float:
    """Sub-sample shift of a peak or trough at ``index``. Returns the shift."""
    if index <= 0 or index >= values.shape[0] - 1:
        return 0.0
    left, center, right = float(values[index - 1]), float(values[index]), float(values[index + 1])
    denominator = left - 2.0 * center + right
    if denominator == 0.0:
        return 0.0
    shift = 0.5 * (left - right) / denominator
    if abs(shift) > 1.0:
        return 0.0
    return float(shift)


def autocorrelation_f0(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    fmin: float = PITCH_FMIN_HZ,
    fmax: float = PITCH_FMAX_HZ,
    frame_length: int = FRAME_LENGTH,
    hop_length: int = HOP_LENGTH,
    voicing_threshold: float = AUTOCORR_VOICING_THRESHOLD,
) -> dict:
    """Estimate one F0 per frame from the normalized autocorrelation.

    The frame is mean-centered and Hann-windowed. The autocorrelation is the
    inverse FFT of the power spectrum. The search is restricted to lags
    between ``sample_rate / fmax`` and ``sample_rate / fmin``. A frame is
    voiced when its RMS is at least ``SILENCE_RMS`` and the normalized
    autocorrelation at the chosen lag is at least ``voicing_threshold``.
    """
    frames, times = frame_signal(audio, frame_length=frame_length, hop_length=hop_length, center=True)
    window = hann(frame_length, sym=False)
    tau_min = max(1, int(np.floor(sample_rate / fmax)))
    tau_max = min(frame_length - 2, int(np.ceil(sample_rate / fmin)))
    if tau_min >= tau_max:
        raise ValueError(f"Empty lag range: tau_min={tau_min}, tau_max={tau_max}")

    n_frames = frames.shape[1]
    f0 = np.zeros(n_frames, dtype=np.float64)
    voiced = np.zeros(n_frames, dtype=bool)
    peak = np.zeros(n_frames, dtype=np.float64)
    nfft = 1 << int(np.ceil(np.log2(2 * frame_length)))

    for index in range(n_frames):
        frame = frames[:, index]
        rms = float(np.sqrt(np.mean(frame**2)))
        if rms < SILENCE_RMS:
            continue
        centered = (frame - np.mean(frame)) * window
        spectrum = np.fft.rfft(centered, nfft)
        acf = np.fft.irfft(spectrum * np.conj(spectrum), nfft)[:frame_length]
        if acf[0] <= 0.0:
            continue
        acf = acf / acf[0]
        local = acf[tau_min : tau_max + 1]
        lag = tau_min + int(np.argmax(local))
        shift = _parabolic_peak(acf, lag)
        lag_hat = lag + shift
        if lag_hat <= 0.0:
            continue
        f0[index] = sample_rate / lag_hat
        peak[index] = float(acf[lag])
        voiced[index] = peak[index] >= voicing_threshold

    return {
        "times_s": times,
        "f0_hz": f0,
        "voiced": voiced,
        "acf_peak": peak,
        "method": "autocorrelation",
    }


def _yin_difference(frame: np.ndarray, tau_max: int) -> np.ndarray:
    """YIN difference function.

    ``d(τ) = sum_{j=0}^{W-1} (x[j] - x[j+τ])²`` with ``W = len(frame) - tau_max``.
    ``d(0) = 0``. This is equation 6 of de Cheveigné and Kawahara (2002),
    up to their choice of summation limits.
    """
    window = frame.shape[0] - tau_max
    if window <= 8:
        raise ValueError("Frame is too short for the requested maximum lag.")
    windows = np.lib.stride_tricks.sliding_window_view(frame, window)[: tau_max + 1]
    delta = windows[0] - windows
    difference = np.sum(delta * delta, axis=1)
    difference[0] = 0.0
    return difference


def _cumulative_mean_normalized(difference: np.ndarray) -> np.ndarray:
    """Equation 8 of de Cheveigné and Kawahara (2002). ``d'(0) = 1``."""
    prime = np.empty_like(difference)
    prime[0] = 1.0
    cumulative = np.cumsum(difference)
    taus = np.arange(1, difference.shape[0])
    prime[1:] = difference[1:] * taus / (cumulative[1:] + 1e-12)
    return prime


def yin_f0(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    fmin: float = PITCH_FMIN_HZ,
    fmax: float = PITCH_FMAX_HZ,
    frame_length: int = FRAME_LENGTH,
    hop_length: int = HOP_LENGTH,
    threshold: float = YIN_THRESHOLD,
) -> dict:
    """YIN fundamental-frequency tracker with an explicit voicing decision.

    For each frame the cumulative mean normalized difference ``d'`` is
    computed. The estimate is the smallest local minimum of ``d'`` that is
    below ``threshold`` (the paper's absolute threshold). If no such minimum
    exists, the frame is unvoiced. The period is refined by parabolic
    interpolation on ``d'`` and converted with ``f0 = sample_rate / period``.
    """
    frames, times = frame_signal(audio, frame_length=frame_length, hop_length=hop_length, center=True)
    tau_min = max(2, int(np.floor(sample_rate / fmax)))
    tau_max = min(frame_length // 2, int(np.ceil(sample_rate / fmin)))
    n_frames = frames.shape[1]
    f0 = np.zeros(n_frames, dtype=np.float64)
    voiced = np.zeros(n_frames, dtype=bool)
    aperiodicity = np.ones(n_frames, dtype=np.float64)

    for index in range(n_frames):
        frame = frames[:, index]
        rms = float(np.sqrt(np.mean(frame**2)))
        if rms < SILENCE_RMS:
            continue
        difference = _yin_difference(frame, tau_max)
        prime = _cumulative_mean_normalized(difference)
        search = prime[tau_min:tau_max]
        if search.size < 3:
            continue
        # Local minima strictly inside the search range.
        is_min = (search[1:-1] < search[:-2]) & (search[1:-1] <= search[2:])
        below = is_min & (search[1:-1] < threshold)
        if np.any(below):
            local = int(np.argmax(below))  # first True, because argmax on bool
            # argmax returns the first maximum; True > False, so the first True.
            tau = tau_min + 1 + local
            chosen_value = float(prime[tau])
            is_voiced = True
        else:
            local = int(np.argmin(search))
            tau = tau_min + local
            chosen_value = float(prime[tau])
            is_voiced = False
        shift = _parabolic_peak(-prime, tau)  # interpolate the trough as a peak of -d'
        period = tau + shift
        if period <= 0.0:
            continue
        f0[index] = sample_rate / period
        aperiodicity[index] = chosen_value
        voiced[index] = is_voiced

    return {
        "times_s": times,
        "f0_hz": f0,
        "voiced": voiced,
        "aperiodicity": aperiodicity,
        "method": "yin",
    }


def pyin_f0(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    fmin: float = PITCH_FMIN_HZ,
    fmax: float = PITCH_FMAX_HZ,
    frame_length: int = FRAME_LENGTH,
    hop_length: int = HOP_LENGTH,
) -> dict:
    """pYIN via librosa. This function does not reimplement the HMM."""
    import librosa

    f0, voiced_flag, voiced_prob = librosa.pyin(
        np.asarray(audio, dtype=np.float64),
        fmin=fmin,
        fmax=fmax,
        sr=sample_rate,
        frame_length=frame_length,
        hop_length=hop_length,
        center=True,
        pad_mode="constant",
        fill_na=np.nan,
    )
    times = librosa.times_like(f0, sr=sample_rate, hop_length=hop_length)
    voiced = np.asarray(voiced_flag, dtype=bool)
    f0_hz = np.asarray(f0, dtype=np.float64)
    f0_hz = np.where(voiced & np.isfinite(f0_hz), f0_hz, 0.0)
    return {
        "times_s": np.asarray(times, dtype=np.float64),
        "f0_hz": f0_hz,
        "voiced": voiced,
        "voiced_probability": np.asarray(voiced_prob, dtype=np.float64),
        "method": "pyin",
        "implementation": f"librosa.pyin {librosa.__version__}",
    }
