#!/usr/bin/env python3
"""16:9 figures and CSV summaries for the talk. Reads existing result files only."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mir_demo.constants import REPO_ROOT

OUT = REPO_ROOT / "outputs" / "slides"
COMP = REPO_ROOT / "outputs" / "metrics" / "comparisons"


def _style():
    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.titlesize": 16,
            "axes.labelsize": 14,
            "legend.fontsize": 11,
            "figure.figsize": (13.33, 7.5),
            "savefig.dpi": 120,
        }
    )


def _save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)


def onset_figure() -> None:
    frame = pd.read_csv(COMP / "onset_comparison.csv")
    families = ["A1_scale_piano", "B1_block_chords", "C1_piano_bass", "C2_flute_piano"]
    order = ["clean", "20 dB", "10 dB", "0 dB"]
    fig, axes = plt.subplots(1, 2, sharey=True)
    for axis, family in zip(axes, ["A1_scale_piano", "C2_flute_piano"]):
        part = frame[frame["example_id"].str.startswith(family) | (frame["example_id"] == family)]
        # C2 has no noise copies; A1 does. Handle both.
        if family == "C2_flute_piano":
            part = frame[frame["example_id"] == family]
            labels = ["clean"]
            xs = [0]
            for method, style in (("spectral_flux", "-o"), ("basic_pitch_onsets", "--s")):
                ys = part[part["method"] == method]["f1"].tolist()
                axis.plot(xs[: len(ys)], ys, style, label=method)
            axis.set_xticks(xs, labels)
        else:
            members = []
            for label in order:
                hit = part[part["snr"] == label]
                if not hit.empty:
                    members.append(label)
            xs = list(range(len(members)))
            for method, style in (("spectral_flux", "-o"), ("basic_pitch_onsets", "--s")):
                ys = [float(part[(part["snr"] == label) & (part["method"] == method)]["f1"].iloc[0]) for label in members]
                axis.plot(xs, ys, style, label=method.replace("_", " "))
            axis.set_xticks(xs, members)
        axis.set_ylim(-0.05, 1.05)
        axis.set_title(family)
        axis.set_xlabel("Noise condition")
    axes[0].set_ylabel("Onset F1 (50 ms)")
    axes[0].legend()
    fig.suptitle("Onset detection: spectral flux vs Basic Pitch note starts")
    _save(fig, "onset_f1.png")
    # also copy the three-family plot already made, redrawn wide below
    fig, axis = plt.subplots()
    for family, style in (
        ("A1_scale_piano", "-o"),
        ("B1_block_chords", "-s"),
        ("C1_piano_bass", "-^"),
    ):
        part = frame[frame["example_id"].str.replace("__snr.*", "", regex=True) == family]
        # the replace above doesn't work that way on example_id. filter properly.
    # rewrite simply
    plt.close(fig)
    fig, axis = plt.subplots()
    for family in ("A1_scale_piano", "B1_block_chords", "C1_piano_bass"):
        for method, style in (("spectral_flux", "-"), ("basic_pitch_onsets", "--")):
            ys = []
            labels = []
            for label in order:
                eid = family if label == "clean" else f"{family}__snr{int(label.split()[0]):02d}db"
                hit = frame[(frame["example_id"] == eid) & (frame["method"] == method)]
                if hit.empty:
                    continue
                ys.append(float(hit["f1"].iloc[0]))
                labels.append(label)
            axis.plot(range(len(ys)), ys, style, marker="o", label=f"{family.split('_')[0]} {method.split('_')[0]}")
    axis.set_xticks(range(4), order)
    axis.set_ylim(-0.05, 1.05)
    axis.set_ylabel("Onset F1 (50 ms)")
    axis.set_xlabel("Noise condition")
    axis.legend(ncol=2)
    axis.set_title("Onset F1 versus noise")
    _save(fig, "onset_f1_vs_noise.png")


def note_figure() -> None:
    frame = pd.read_csv(COMP / "monophonic_pipeline.csv")
    order = ["clean", "20 dB", "10 dB", "0 dB"]
    fig, axes = plt.subplots(1, 2, sharey=True)
    for axis, column, title in (
        (axes[0], "f1_without_offsets", "F1, offsets ignored"),
        (axes[1], "f1_with_offsets", "F1, offsets required"),
    ):
        for method, style in (("pyin_plus_spectral_flux", "-o"), ("basic_pitch", "--s")):
            ys = []
            for label in order:
                hit = frame[(frame["snr"] == label) & (frame["method"] == method) & (frame["example_id"].str.startswith("A1_"))]
                ys.append(float(hit[column].iloc[0]))
            axis.plot(range(4), ys, style, label=method.replace("_", " "))
        axis.set_xticks(range(4), order)
        axis.set_ylim(-0.05, 1.05)
        axis.set_title(title)
        axis.set_xlabel("Noise condition, A1 scale")
    axes[0].set_ylabel("Note F1")
    axes[0].legend()
    fig.suptitle("Monophonic transcription: pYIN + flux vs Basic Pitch")
    _save(fig, "monophonic_note_f1_vs_noise.png")
    shutil.copy(COMP / "monophonic_pipeline.csv", OUT / "monophonic_notes.csv")


def pitch_figure() -> None:
    frame = pd.read_csv(COMP / "monophonic_pitch.csv")
    order = ["clean", "20 dB", "10 dB", "0 dB"]
    fig, axis = plt.subplots()
    part = frame[frame["example_id"].str.startswith("A1_scale_piano")]
    for method in ("autocorrelation", "yin", "pyin", "basic_pitch"):
        ys = []
        for label in order:
            hit = part[(part["snr"] == label) & (part["method"] == method)]
            ys.append(float(hit["raw_pitch_accuracy"].iloc[0]))
        axis.plot(range(4), ys, marker="o", label=method)
    axis.set_xticks(range(4), order)
    axis.set_ylim(-0.05, 1.05)
    axis.set_ylabel("Raw pitch accuracy (50 cents)")
    axis.set_xlabel("Noise condition, A1 scale")
    axis.legend()
    axis.set_title("Monophonic pitch. Basic Pitch F0 is note-derived, not a regression.")
    _save(fig, "pitch_accuracy_vs_noise.png")
    part.to_csv(OUT / "pitch_A1.csv", index=False)


def poly_figure() -> None:
    frame = pd.read_csv(COMP / "nmf_vs_basic_pitch.csv")
    order = ["clean", "20 dB", "10 dB", "0 dB"]
    fig, axis = plt.subplots()
    for family in ("B1_block_chords", "C1_piano_bass"):
        for method, style in (("nmf_naive_decoder", "-"), ("basic_pitch", "--")):
            ys = []
            for label in order:
                eid = family if label == "clean" else f"{family}__snr{int(label.split()[0]):02d}db"
                hit = frame[(frame["example_id"] == eid) & (frame["method"] == method)]
                ys.append(float(hit["f1_without_offsets"].iloc[0]))
            axis.plot(range(4), ys, style, marker="o", label=f"{family.split('_')[0]} {method.split('_')[0]}")
    axis.set_xticks(range(4), order)
    axis.set_ylim(-0.05, 1.05)
    axis.set_ylabel("Note F1, offsets ignored")
    axis.set_xlabel("Noise condition")
    axis.legend(ncol=2)
    axis.set_title("Polyphonic / multi-instrument notes. NMF decoder is naive, not a published system.")
    _save(fig, "polyphonic_note_f1_vs_noise.png")
    frame.to_csv(OUT / "nmf_vs_basic_pitch.csv", index=False)
    frame[frame["example_id"].str.startswith("C")].to_csv(OUT / "multi_instrument_notes.csv", index=False)


def copy_sources() -> None:
    shutil.copy(COMP / "onset_comparison.csv", OUT / "onsets.csv")


def mt3_figure() -> None:
    path = REPO_ROOT / "outputs" / "metrics" / "neural_models" / "mt3" / "scores.csv"
    if not path.is_file():
        return
    frame = pd.read_csv(path)
    order = ["clean", "20 dB", "10 dB", "0 dB"]
    fig, axis = plt.subplots()
    for family in ("A1_scale_piano", "B1_block_chords", "C1_piano_bass"):
        ys = []
        for label in order:
            eid = family if label == "clean" else f"{family}__snr{int(label.split()[0]):02d}db"
            hit = frame[frame["example_id"] == eid]
            ys.append(float(hit["f1_without_offsets"].iloc[0]))
        axis.plot(range(4), ys, marker="o", label=family.split("_")[0])
    axis.set_xticks(range(4), order)
    axis.set_ylim(-0.05, 1.05)
    axis.set_ylabel("Note F1, offsets ignored, drums excluded")
    axis.set_xlabel("Noise condition")
    axis.legend()
    axis.set_title("MT3 pitched-note F1. Drum hits are not in this score.")
    _save(fig, "mt3_note_f1_vs_noise.png")
    frame.to_csv(OUT / "mt3_scores.csv", index=False)


def main() -> None:
    _style()
    onset_figure()
    note_figure()
    pitch_figure()
    poly_figure()
    mt3_figure()
    copy_sources()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
