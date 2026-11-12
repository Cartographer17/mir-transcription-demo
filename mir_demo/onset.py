"""Half-wave-rectified spectral flux onset detection.

This estimates attack times. It does not estimate pitch and it does not
produce note offsets.
"""

from __future__ import annotations

import numpy as np

from mir_demo.constants import FLUX_LOCAL_RADIUS, FLUX_PEAK_FRACTION, HOP_LENGTH, SAMPLE_RATE
from mir_demo.signal import magnitude_spectrogram


def spectral_flux_onsets(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    hop_length: int = HOP_LENGTH,
    local_radius: int = FLUX_LOCAL_RADIUS,
    peak_fraction: float = FLUX_PEAK_FRACTION,
) -> dict:
    """Detect onsets from the positive change in spectral magnitude.

    Let ``S`` be the magnitude STFT. The half-wave-rectified flux is

        flux[0] = 0
        flux[t] = sum_k max(0, S[k, t] - S[k, t-1])

    A local median over ``± local_radius`` frames is subtracted. A frame is an
    onset when that residual is a local maximum and is at least
    ``peak_fraction`` times the maximum residual. Times are frame centers,
    ``t * hop_length / sample_rate``.
    """
    magnitude, freqs, times = magnitude_spectrogram(audio)
    flux = np.zeros(times.shape[0], dtype=np.float64)
    if times.shape[0] >= 2:
        delta = magnitude[:, 1:] - magnitude[:, :-1]
        flux[1:] = np.sum(np.maximum(delta, 0.0), axis=0)

    residual = np.empty_like(flux)
    radius = int(local_radius)
    for index in range(flux.shape[0]):
        left = max(0, index - radius)
        right = min(flux.shape[0], index + radius + 1)
        residual[index] = flux[index] - float(np.median(flux[left:right]))

    maximum = float(np.max(residual)) if residual.size else 0.0
    threshold = peak_fraction * maximum
    peaks = []
    for index in range(1, residual.shape[0] - 1):
        if residual[index] >= residual[index - 1] and residual[index] > residual[index + 1]:
            if residual[index] >= threshold and residual[index] > 0.0:
                peaks.append(index)
    onset_times = times[np.asarray(peaks, dtype=int)] if peaks else np.zeros(0, dtype=np.float64)
    return {
        "times_s": times,
        "flux": flux,
        "residual": residual,
        "onset_times_s": np.asarray(onset_times, dtype=np.float64),
        "threshold": threshold,
        "frequencies_hz": freqs,
        "method": "spectral_flux",
    }
