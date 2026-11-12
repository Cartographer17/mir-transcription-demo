"""Nonnegative matrix factorization of a magnitude spectrogram.

The scored quantity for NMF itself is the reconstruction error. Note events
produced here come from a naive decoder written for this demo. That decoder
is not Lee and Seung's algorithm and it is not a published transcription system.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import NMF

from mir_demo.constants import (
    NMF_MAX_ITER,
    NMF_RANDOM_STATE,
    NMF_RANK,
    NMF_TOL,
    SAMPLE_RATE,
)
from mir_demo.signal import magnitude_spectrogram


def decompose(magnitude: np.ndarray, n_components: int) -> dict:
    """Factor ``V ≈ W @ H`` with squared-error NMF.

    ``magnitude`` is shaped ``(frequency, time)``. sklearn sees time as the
    sample axis and frequency as the feature axis, so

        activations = fit_transform(V.T)   # (time, components)
        components = components_            # (components, frequency)
        reconstruction.T = activations @ components

    ``relative_frobenius`` is ``||V - WH||_F / ||V||_F``.
    ``sklearn_reconstruction_err`` is sklearn's absolute Frobenius norm of
    the residual of the matrix that was passed to ``fit``.
    """
    if n_components < 1:
        raise ValueError("n_components must be positive")
    matrix = np.asarray(magnitude, dtype=np.float64)
    if np.any(matrix < 0.0):
        raise ValueError("NMF requires a nonnegative magnitude spectrogram.")
    model = NMF(
        n_components=n_components,
        init="nndsvda",
        solver="cd",
        beta_loss="frobenius",
        max_iter=NMF_MAX_ITER,
        tol=NMF_TOL,
        random_state=NMF_RANDOM_STATE,
    )
    activations = model.fit_transform(matrix.T)
    components = model.components_
    reconstruction = (activations @ components).T
    numerator = float(np.linalg.norm(matrix - reconstruction))
    denominator = float(np.linalg.norm(matrix))
    relative = numerator / denominator if denominator > 0.0 else None
    return {
        "n_components": int(n_components),
        "activations": activations,
        "components": components,
        "reconstruction": reconstruction,
        "relative_frobenius": relative,
        "sklearn_reconstruction_err": float(model.reconstruction_err_),
        "n_iter": int(model.n_iter_),
        "converged": bool(model.n_iter_ < NMF_MAX_ITER),
        "init": "nndsvda",
        "solver": "cd",
        "beta_loss": "frobenius",
        "max_iter": NMF_MAX_ITER,
        "tol": NMF_TOL,
        "random_state": NMF_RANDOM_STATE,
    }


def naive_note_decoder(
    components: np.ndarray,
    activations: np.ndarray,
    frequencies_hz: np.ndarray,
    times_s: np.ndarray,
    min_duration_s: float = 0.05,
) -> list[dict]:
    """Turn each NMF component into notes at one frequency.

    The frequency is the bin where that component's spectrum is largest.
    That bin is often a harmonic, not the fundamental. This is a limitation
    of the decoder, not a result about NMF as a factorization.

    A frame is active when its activation is at least the midpoint of the
    component's median and its maximum. Consecutive active frames become one
    note. Notes shorter than ``min_duration_s`` are dropped.
    """
    notes = []
    for component in range(components.shape[0]):
        spectrum = components[component]
        peak_bin = int(np.argmax(spectrum))
        hz = float(frequencies_hz[peak_bin])
        if hz <= 0.0:
            continue
        midi = int(np.clip(np.round(69.0 + 12.0 * np.log2(hz / 440.0)), 0, 127))
        activation = activations[:, component]
        median = float(np.median(activation))
        maximum = float(np.max(activation))
        threshold = median + 0.5 * (maximum - median)
        active = activation >= threshold
        start = None
        for index, flag in enumerate(active):
            if flag and start is None:
                start = index
            elif not flag and start is not None:
                _append_note(notes, times_s, start, index, midi, hz, component, activation, min_duration_s)
                start = None
        if start is not None:
            _append_note(notes, times_s, start, len(active), midi, hz, component, activation, min_duration_s)
    notes.sort(key=lambda note: (note["start"], note["pitch"]))
    return notes


def _append_note(notes, times_s, start, end, midi, hz, component, activation, min_duration_s):
    start_s = float(times_s[start])
    if end >= times_s.shape[0]:
        if times_s.shape[0] >= 2:
            hop = float(times_s[1] - times_s[0])
        else:
            hop = 0.01
        end_s = float(times_s[-1] + hop)
    else:
        end_s = float(times_s[end])
    if end_s - start_s < min_duration_s:
        return
    peak = float(np.max(activation[start:end])) if end > start else 0.0
    notes.append(
        {
            "start": start_s,
            "end": end_s,
            "pitch": int(midi),
            "hz": float(hz),
            "component": int(component),
            "activation_peak": peak,
            "decoder": "naive_argmax_bin",
        }
    )


def nmf_on_audio(audio: np.ndarray, n_components: int = NMF_RANK, rank_sweep: tuple[int, ...] | None = None) -> dict:
    magnitude, frequencies, times = magnitude_spectrogram(audio)
    scored = decompose(magnitude, n_components)
    notes = naive_note_decoder(scored["components"], scored["activations"], frequencies, times)
    sweep = []
    if rank_sweep:
        for rank in rank_sweep:
            if rank == n_components:
                sweep.append(
                    {
                        "n_components": rank,
                        "relative_frobenius": scored["relative_frobenius"],
                        "sklearn_reconstruction_err": scored["sklearn_reconstruction_err"],
                        "n_iter": scored["n_iter"],
                        "converged": scored["converged"],
                    }
                )
            else:
                result = decompose(magnitude, rank)
                sweep.append(
                    {
                        "n_components": rank,
                        "relative_frobenius": result["relative_frobenius"],
                        "sklearn_reconstruction_err": result["sklearn_reconstruction_err"],
                        "n_iter": result["n_iter"],
                        "converged": result["converged"],
                    }
                )
    return {
        "method": "nmf",
        "times_s": times,
        "frequencies_hz": frequencies,
        "relative_frobenius": scored["relative_frobenius"],
        "sklearn_reconstruction_err": scored["sklearn_reconstruction_err"],
        "n_iter": scored["n_iter"],
        "converged": scored["converged"],
        "n_components": n_components,
        "notes": notes,
        "activations": scored["activations"],
        "components": scored["components"],
        "rank_sweep": sweep,
        "decoder": "naive_argmax_bin",
        "decoder_caveat": (
            "Note events are produced by a decoder in this repository. "
            "Each component is assigned the frequency of its largest bin. "
            "The NMF metric is the relative Frobenius reconstruction error."
        ),
    }
