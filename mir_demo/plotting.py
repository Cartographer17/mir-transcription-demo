"""Matplotlib figures for the demo. The Agg backend writes files and Streamlit images."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


def _finish(fig, title: str):
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


def plot_waveform(audio: np.ndarray, sample_rate: int, title: str = "Waveform"):
    times = np.arange(audio.shape[0]) / sample_rate
    fig, axis = plt.subplots(figsize=(9, 2.6))
    axis.plot(times, audio, color="#1f4e79", linewidth=0.6)
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Amplitude")
    axis.set_xlim(0, times[-1] if times.size else 1)
    return _finish(fig, title)


def plot_spectrum(freqs: np.ndarray, db: np.ndarray, title: str):
    fig, axis = plt.subplots(figsize=(9, 2.8))
    axis.plot(freqs, db, color="#1f4e79", linewidth=0.8)
    axis.set_xlabel("Frequency (Hz)")
    axis.set_ylabel("Magnitude (dB)")
    axis.set_xlim(0, min(4000, float(freqs[-1]) if freqs.size else 4000))
    return _finish(fig, title)


def plot_spectrogram(magnitude: np.ndarray, times: np.ndarray, freqs: np.ndarray, title: str):
    fig, axis = plt.subplots(figsize=(9, 3.2))
    db = 20.0 * np.log10(np.maximum(magnitude, 1e-8))
    image = axis.pcolormesh(times, freqs, db, shading="auto", cmap="magma")
    axis.set_ylim(0, 4000)
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Frequency (Hz)")
    fig.colorbar(image, ax=axis, label="dB")
    return _finish(fig, title)


def plot_pitch(times, f0, voiced, ref_times, ref_f0, title: str):
    fig, axis = plt.subplots(figsize=(9, 3.2))
    ref = np.where(ref_f0 > 0, ref_f0, np.nan)
    est = np.where(np.asarray(voiced) & (np.asarray(f0) > 0), f0, np.nan)
    axis.plot(ref_times, ref, color="#888888", linewidth=2.0, label="Reference MIDI")
    axis.plot(times, est, color="#c45c26", linewidth=1.2, label="Estimate, voiced frames")
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Frequency (Hz)")
    axis.legend(loc="upper right", fontsize=8)
    return _finish(fig, title)


def plot_onsets(times, flux, onset_times, reference_times, title: str):
    fig, axis = plt.subplots(figsize=(9, 3.2))
    axis.plot(times, flux, color="#1f4e79", linewidth=0.8, label="Spectral flux")
    for index, onset in enumerate(np.asarray(onset_times)):
        axis.axvline(onset, color="#c45c26", alpha=0.8, linewidth=1.0, label="Estimate" if index == 0 else None)
    for index, onset in enumerate(np.asarray(reference_times)):
        axis.axvline(onset, color="#2e7d32", alpha=0.5, linestyle="--", linewidth=1.0, label="Reference" if index == 0 else None)
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Flux")
    axis.legend(loc="upper right", fontsize=8)
    return _finish(fig, title)


def plot_piano_roll(reference_notes, estimated_notes, title: str, duration: float | None = None):
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
    _draw_roll(axes[0], reference_notes, "#1f4e79")
    _draw_roll(axes[1], estimated_notes, "#c45c26")
    axes[0].set_ylabel("MIDI pitch")
    axes[1].set_ylabel("MIDI pitch")
    axes[1].set_xlabel("Time (s)")
    axes[0].set_title("Reference")
    axes[1].set_title("Estimate")
    if duration:
        axes[1].set_xlim(0, duration)
    return _finish(fig, title)


def _draw_roll(axis, notes, color):
    if not notes:
        axis.text(0.5, 0.5, "No notes", transform=axis.transAxes, ha="center")
        return
    pitches = [int(note["pitch"]) for note in notes]
    for note in notes:
        axis.add_patch(
            Rectangle(
                (float(note["start"]), int(note["pitch"]) - 0.4),
                max(0.01, float(note["end"]) - float(note["start"])),
                0.8,
                facecolor=color,
                edgecolor="none",
                alpha=0.85,
            )
        )
    axis.set_ylim(min(pitches) - 2, max(pitches) + 2)


def plot_bars(labels, values, ylabel: str, title: str, ylim=None):
    fig, axis = plt.subplots(figsize=(9, 3.4))
    positions = np.arange(len(labels))
    axis.bar(positions, values, color="#1f4e79")
    axis.set_xticks(positions, labels, rotation=30, ha="right")
    axis.set_ylabel(ylabel)
    if ylim is not None:
        axis.set_ylim(*ylim)
    return _finish(fig, title)
