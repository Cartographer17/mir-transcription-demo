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


def mt3_drums_figure() -> None:
    """Pitched F1 with the drum count written on the same point. New file."""
    path = REPO_ROOT / "outputs" / "metrics" / "neural_models" / "mt3" / "scores.csv"
    if not path.is_file():
        return
    frame = pd.read_csv(path)
    order = ["clean", "20 dB", "10 dB", "0 dB"]
    families = (
        ("A1_scale_piano", (0, 9)),
        ("B1_block_chords", (0, -14)),
        ("C1_piano_bass", (0, 11)),
    )
    fig, axes = plt.subplots(1, 2)
    for family, offset in families:
        ys = []
        drums = []
        for label in order:
            eid = family if label == "clean" else f"{family}__snr{int(label.split()[0]):02d}db"
            hit = frame[frame["example_id"] == eid].iloc[0]
            ys.append(float(hit["f1_without_offsets"]))
            drums.append(int(hit["n_drum_notes"]))
        axes[0].plot(range(4), ys, marker="o", label=family.split("_")[0])
        for x, y, count in zip(range(4), ys, drums):
            if count:
                axes[0].annotate(
                    f"{count} drums",
                    (x, y),
                    textcoords="offset points",
                    xytext=offset,
                    ha="center",
                    fontsize=9,
                )
        axes[1].plot(range(4), drums, marker="s", label=family.split("_")[0])
    axes[0].set_xticks(range(4), order)
    axes[0].set_ylim(-0.05, 1.22)
    axes[0].set_ylabel("Pitched-note F1, offsets ignored")
    axes[0].set_xlabel("Noise condition")
    axes[0].legend(loc="lower left")
    axes[0].set_title("Pitched F1. Each label is that point's drum count.")
    axes[1].set_xticks(range(4), order)
    axes[1].set_ylabel("Spurious drum events")
    axes[1].set_xlabel("Noise condition")
    axes[1].legend()
    axes[1].set_title("Drum counts for the same three files.")
    _save(fig, "mt3_pitched_f1_and_drum_counts.png")


def taxonomy_figure() -> None:
    fig, axis = plt.subplots()
    axis.set_xlim(0, 16)
    axis.set_ylim(0, 9)
    axis.axis("off")
    boxes = [
        (0.3, 6.2, 3.0, 2.2, "Transform\nDFT / FFT\nSTFT"),
        (3.6, 6.2, 3.2, 2.2, "Feature\nautocorrelation\nYIN / pYIN\nspectral flux"),
        (7.1, 6.2, 3.0, 2.2, "Decomposition\nNMF\nV ≈ WH"),
        (10.4, 6.2, 5.2, 2.2, "Neural model\nBasic Pitch: CNN\nOnsets and Frames: CNN+LSTM\nMT3: encoder-decoder"),
        (0.3, 1.2, 7.4, 3.4, "Traditional pipeline\npYIN track + spectral-flux onsets\n→ one note at a time\nNaive NMF decoder is separate:\nloudest bin, not this pipeline"),
        (8.2, 1.2, 7.4, 3.4, "What was run here\nBasic Pitch: in the repo, CPU\nMT3 and Onsets and Frames:\ncached VM MIDI only\nNeither is loaded by start.sh"),
    ]
    for x, y, w, h, text in boxes:
        axis.add_patch(plt.Rectangle((x, y), w, h, fill=False, linewidth=1.5))
        axis.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=12)
    axis.set_title("Method taxonomy. These are different retrieval objectives.")
    _save(fig, "method_taxonomy.png")


def workflow_figure() -> None:
    fig, axis = plt.subplots()
    axis.set_xlim(0, 16)
    axis.set_ylim(0, 9)
    axis.axis("off")
    steps = [
        (0.4, 3.2, "1. WAV\ntrimmed by\n2.177 ms"),
        (3.5, 3.2, "2. STFT\nHann 2048\nhop 10 ms"),
        (6.6, 3.2, "3. Feature\nor network"),
        (9.7, 3.2, "4. Notes\npitch, start, end"),
        (12.8, 3.2, "5. MIDI\nfor a later\nsymbolic tool"),
    ]
    for x, y, text in steps:
        axis.add_patch(plt.Rectangle((x, y), 2.6, 2.4, fill=False, linewidth=1.5))
        axis.text(x + 1.3, y + 1.2, text, ha="center", va="center", fontsize=12)
        if x < 12:
            axis.annotate(
                "",
                xy=(x + 3.05, y + 1.2),
                xytext=(x + 2.65, y + 1.2),
                arrowprops={"arrowstyle": "->", "lw": 1.4},
            )
    axis.text(
        8,
        1.3,
        "A1 example used in the app workflow view. The MIDI symmetry app is not in this repository.",
        ha="center",
        fontsize=12,
    )
    axis.set_title("Audio to MIDI. Analysis is not the same step as writing a note list.")
    _save(fig, "audio_to_midi_workflow.png")


def piano_methods_figure() -> None:
    """Note F1 versus noise where the piano methods overlap. New file."""
    mono = pd.read_csv(REPO_ROOT / "outputs" / "metrics" / "like_for_like" / "monophonic_notes.csv")
    poly = pd.read_csv(REPO_ROOT / "outputs" / "metrics" / "like_for_like" / "polyphonic_piano_notes.csv")
    order = ["clean", "20 dB", "10 dB", "0 dB"]
    fig, axes = plt.subplots(1, 2, sharey=True)
    panels = (
        (axes[0], mono, "A1_scale_piano", "Monophonic A1. Offsets ignored."),
        (axes[1], poly, "B1_block_chords", "Polyphonic B1. Offsets ignored."),
    )
    for axis, frame, family, title in panels:
        methods = list(dict.fromkeys(frame["method"]))
        for method in methods:
            ys = []
            for label in order:
                eid = family if label == "clean" else f"{family}__snr{int(label.split()[0]):02d}db"
                hit = frame[(frame["example_id"] == eid) & (frame["method"] == method)]
                ys.append(float(hit["f1_without_offsets"].iloc[0]) if len(hit) else float("nan"))
            axis.plot(range(4), ys, marker="o", label=method)
        axis.set_xticks(range(4), order)
        axis.set_ylim(-0.05, 1.05)
        axis.set_xlabel("Noise condition")
        axis.set_title(title)
        axis.legend(fontsize=9)
    axes[0].set_ylabel("Note F1, offsets ignored")
    fig.suptitle("Piano clips only. MT3 drum counts are in the other MT3 figure, not in these F1 values.")
    _save(fig, "piano_note_f1_by_method.png")


def write_slide_tables() -> None:
    joined = REPO_ROOT / "outputs" / "metrics" / "like_for_like"
    lines = [
        "# Like-for-like note tables",
        "",
        "Generated from the CSVs below. MT3 drum counts are a column on the same row as F1.",
        "These are this corpus only.",
        "",
    ]
    for name in ("monophonic_notes.csv", "polyphonic_piano_notes.csv", "multi_instrument_notes.csv"):
        frame = pd.read_csv(joined / name)
        lines.append(f"## {name}")
        lines.append("")
        lines.append("| " + " | ".join(frame.columns) + " |")
        lines.append("| " + " | ".join("---" for _ in frame.columns) + " |")
        for _, row in frame.iterrows():
            cells = []
            for column in frame.columns:
                value = row[column]
                if isinstance(value, float):
                    cells.append(f"{value:.3f}")
                else:
                    cells.append(str(value))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    (OUT / "like_for_like.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    _style()
    onset_figure()
    note_figure()
    pitch_figure()
    poly_figure()
    mt3_figure()
    mt3_drums_figure()
    taxonomy_figure()
    workflow_figure()
    piano_methods_figure()
    copy_sources()
    write_slide_tables()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
