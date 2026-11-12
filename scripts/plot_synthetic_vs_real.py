#!/usr/bin/env python3
"""Compare cached synthetic scores with the two real excerpts. Reads only."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mir_demo.constants import REPO_ROOT

SLIDES = REPO_ROOT / "outputs" / "slides"
REAL = REPO_ROOT / "outputs" / "real_audio" / "scores.csv"


def _style():
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "figure.figsize": (13.33, 7.5), "savefig.dpi": 120})


def _onset(frame, example_id, method):
    hit = frame[(frame["example_id"] == example_id) & (frame["method"] == method)]
    return float(hit["f1"].iloc[0])


def _note(frame, example_id, method, column):
    hit = frame[(frame["example_id"] == example_id) & (frame["method"] == method)]
    return float(hit[column].iloc[0])


def main() -> None:
    _style()
    SLIDES.mkdir(exist_ok=True)
    onset = pd.read_csv(REPO_ROOT / "outputs" / "metrics" / "comparisons" / "onset_comparison.csv")
    notes = pd.read_csv(REPO_ROOT / "outputs" / "metrics" / "comparisons" / "nmf_vs_basic_pitch.csv")
    oaf = pd.read_csv(REPO_ROOT / "outputs" / "metrics" / "neural_models" / "onsets_and_frames" / "scores.csv")
    mt3 = pd.read_csv(REPO_ROOT / "outputs" / "metrics" / "neural_models" / "mt3" / "scores.csv")
    real = pd.read_csv(REAL)

    onset_labels = [
        "Synthetic A1\nclean",
        "Synthetic B1\nclean",
        "Real Bach\nBWV 850",
        "Real Chopin\nOp. 15 No. 1",
    ]
    flux = [
        _onset(onset, "A1_scale_piano", "spectral_flux"),
        _onset(onset, "B1_block_chords", "spectral_flux"),
        float(real[(real.excerpt_id == "bach_bwv850_2017") & (real.method == "spectral_flux")]["f1"].iloc[0]),
        float(real[(real.excerpt_id == "chopin_op15_no1_2015") & (real.method == "spectral_flux")]["f1"].iloc[0]),
    ]
    bp_on = [
        _onset(onset, "A1_scale_piano", "basic_pitch_onsets"),
        _onset(onset, "B1_block_chords", "basic_pitch_onsets"),
        float(real[(real.excerpt_id == "bach_bwv850_2017") & (real.method == "basic_pitch_onsets")]["f1"].iloc[0]),
        float(real[(real.excerpt_id == "chopin_op15_no1_2015") & (real.method == "basic_pitch_onsets")]["f1"].iloc[0]),
    ]
    fig, axis = plt.subplots()
    import numpy as np

    x = np.arange(4)
    axis.bar(x - 0.18, flux, 0.36, label="Spectral flux", color="#1f4e79")
    axis.bar(x + 0.18, bp_on, 0.36, label="Basic Pitch note starts", color="#c45c26")
    axis.set_xticks(x, onset_labels)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Onset F1 after the 30 ms merge")
    axis.legend()
    axis.set_title("Onset detection only. Synthetic clips are controlled FluidSynth, not these recordings.")
    fig.tight_layout()
    fig.savefig(SLIDES / "synthetic_vs_real_onsets.png")
    plt.close(fig)

    note_labels = ["Synthetic B1\nclean", "Real Bach\nBWV 850", "Real Chopin\nOp. 15 No. 1"]
    methods = [
        ("nmf_naive_decoder", "NMF decoder"),
        ("basic_pitch", "Basic Pitch"),
        ("onsets_and_frames", "Onsets and Frames"),
        ("mt3", "MT3"),
    ]

    def synthetic_note(method, column):
        if method == "nmf_naive_decoder":
            return _note(notes, "B1_block_chords", method, "f1_without_offsets" if "without" in column else "f1_with_offsets")
        if method == "basic_pitch":
            return _note(notes, "B1_block_chords", method, "f1_without_offsets" if "without" in column else "f1_with_offsets")
        if method == "onsets_and_frames":
            return float(oaf.set_index("example_id").loc["B1_block_chords", column])
        return float(mt3.set_index("example_id").loc["B1_block_chords", column])

    def real_note(excerpt, method, column):
        hit = real[(real.excerpt_id == excerpt) & (real.method == method)].iloc[0]
        return float(hit[column])

    without = []
    with_off = []
    for method, _label in methods:
        without.append(
            [
                synthetic_note(method, "f1_without_offsets"),
                real_note("bach_bwv850_2017", method, "f1"),
                real_note("chopin_op15_no1_2015", method, "f1"),
            ]
        )
        with_off.append(
            [
                synthetic_note(method, "f1_with_offsets"),
                real_note("bach_bwv850_2017", method, "f1_with_offsets"),
                real_note("chopin_op15_no1_2015", method, "f1_with_offsets"),
            ]
        )
    drums = [
        int(mt3.set_index("example_id").loc["B1_block_chords", "n_drum_notes"]),
        int(real[(real.excerpt_id == "bach_bwv850_2017") & (real.method == "mt3")]["n_drum_notes"].iloc[0]),
        int(real[(real.excerpt_id == "chopin_op15_no1_2015") & (real.method == "mt3")]["n_drum_notes"].iloc[0]),
    ]
    fig, axes = plt.subplots(1, 2, sharey=True)
    x = np.arange(3)
    width = 0.18
    colors = ["#6b4f2a", "#c45c26", "#2e7d32", "#1f4e79"]
    for axis, block, title in (
        (axes[0], without, "Note F1, offsets ignored"),
        (axes[1], with_off, "Note F1, offsets required"),
    ):
        for index, ((method, label), values) in enumerate(zip(methods, block)):
            axis.bar(x + (index - 1.5) * width, values, width, label=label, color=colors[index])
        axis.set_xticks(x, note_labels)
        axis.set_ylim(0, 1.15)
        axis.set_title(title)
    for index, count in enumerate(drums):
        axes[0].annotate(f"MT3 {count} drums", (index, 1.02), ha="center", fontsize=9)
    axes[0].set_ylabel("Note F1")
    axes[1].legend(fontsize=9)
    fig.suptitle("Note transcription only. Real bars are two MAESTRO excerpts, not a population.")
    fig.tight_layout()
    fig.savefig(SLIDES / "synthetic_vs_real_notes.png")
    plt.close(fig)
    print("onsets flux", [round(v, 3) for v in flux])
    print("onsets bp", [round(v, 3) for v in bp_on])
    print("drums", drums)
    for (method, label), values, values_off in zip(methods, without, with_off):
        print(label, [round(v, 3) for v in values], [round(v, 3) for v in values_off])


if __name__ == "__main__":
    main()
