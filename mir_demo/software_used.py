"""Software named on the lecture page.

Versions come from requirements.txt, setup.sh, and docs/NEURAL_MODELS.md.
The page does not list tools that this repository does not pin or import.
"""

from __future__ import annotations

# (group, [(tool, one sentence)])
SOFTWARE_GROUPS: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "App and interface",
        [
            ("Python 3.12.3", "Runs the app. setup.sh does not change the system python3."),
            ("Streamlit 1.67.0", "Draws the pages, controls, and audio players."),
            ("pandas 3.1.1", "Reads the cached score tables."),
        ],
    ),
    (
        "Audio and signal processing",
        [
            ("NumPy 2.2.6", "Arrays and the FFTs behind the spectrogram."),
            ("SciPy 1.18.1", "Window functions for spectra and the YIN pitch path."),
            ("librosa 0.11.0", "pYIN pitch tracking and audio resampling."),
            ("soundfile 0.14.0 and libsndfile1", "Read and write WAV files. libsndfile1 is the apt library."),
        ],
    ),
    (
        "MIDI",
        [
            ("pretty_midi 0.2.11.post0", "Reads and writes note lists and MIDI files."),
            ("mido 1.3.3", "Pinned MIDI library used with pretty_midi."),
        ],
    ),
    (
        "Evaluation",
        [
            ("mir_eval 0.8.2", "Precision, recall, and F1 for onsets and notes."),
        ],
    ),
    (
        "Plotting",
        [
            ("matplotlib 3.11.2", "Spectrograms and piano-roll figures."),
        ],
    ),
    (
        "Synthesis",
        [
            ("FluidSynth and fluid-soundfont-gm", "Apt packages. They render MIDI to WAV. Committed recordings play without them."),
            ("FluidR3_GM", "Soundfont that setup.sh checks by SHA-256 before any regeneration."),
        ],
    ),
    (
        "Transcription models",
        [
            (
                "Naive NMF, scikit-learn 1.9.1",
                "Classical baseline, not a neural model. This repository's loudest-bin decoder, not a published system.",
            ),
            (
                "Spotify Basic Pitch, basic-pitch 0.4.0",
                "ONNX checkpoint nmp.onnx through onnxruntime 1.31.1. Installed by setup.sh.",
            ),
            (
                "Google Magenta Onsets and Frames, magenta 2.1.4",
                "MAESTRO piano checkpoint. Ran only in an isolated environment on Python 3.8.20. Not installed on this laptop.",
            ),
            (
                "Google MT3 (Magenta)",
                "Isolated environment only: Python 3.12.3, JAX 0.12.0.1, TensorFlow 2.21.0, note-seq 0.0.5, T5X. Not installed on this laptop.",
            ),
        ],
    ),
    (
        "Data",
        [
            ("MAESTRO v3.0.0, CC BY-NC-SA 4.0", "The two piano excerpts. Cached in this repository, not synthesized."),
        ],
    ),
]


def software_lines() -> list[str]:
    lines = []
    for _group, rows in SOFTWARE_GROUPS:
        for tool, sentence in rows:
            lines.append(f"{tool}. {sentence}")
    return lines
