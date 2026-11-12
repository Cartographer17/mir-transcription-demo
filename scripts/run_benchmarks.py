#!/usr/bin/env python3
"""Run every Phase 1 method on the corpus and write real outputs.

This script is the only writer of ``outputs/metrics/results.json``. The
Streamlit "cached genuine results" view reads that file. It does not
download models.
"""

from __future__ import annotations

import csv
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mir_demo.basic_pitch_runner import BasicPitchSession
from mir_demo.constants import (
    BASIC_PITCH_FRAME_THRESHOLD,
    BASIC_PITCH_MELODIA_TRICK,
    BASIC_PITCH_MINIMUM_NOTE_LENGTH_MS,
    BASIC_PITCH_ONNX,
    BASIC_PITCH_ONSET_THRESHOLD,
    CENT_TOLERANCE,
    FIGURES_DIR,
    METRICS_CSV_PATH,
    METRICS_PATH,
    NMF_RANK,
    NOTE_OFFSET_MIN_TOLERANCE_S,
    NOTE_OFFSET_RATIO,
    NOTE_ONSET_TOLERANCE_S,
    NOTE_PITCH_TOLERANCE_CENTS,
    ONSET_TOLERANCE_S,
    PREDICTIONS_DIR,
    REPO_ROOT,
)
from mir_demo.evaluate import run_method
from mir_demo.hardware import hardware_dict, package_versions
from mir_demo.metrics import reference_onsets
from mir_demo.plotting import plot_bars, plot_onsets, plot_piano_roll, plot_pitch, plot_spectrogram
from mir_demo.serialize import strip_estimates, write_json
from mir_demo.signal import magnitude_spectrogram
from mir_demo.synthesis import load_example_audio, load_manifest

METHODS = ("autocorrelation", "yin", "pyin", "spectral_flux", "nmf", "basic_pitch")


def _write_f0(path: Path, estimate: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s", "f0_hz", "voiced"])
        voiced = np.asarray(estimate["voiced"], dtype=bool)
        for time_s, f0, is_voiced in zip(estimate["times_s"], estimate["f0_hz"], voiced):
            writer.writerow([f"{float(time_s):.6f}", f"{float(f0):.6f}", int(bool(is_voiced))])


def _write_onsets(path: Path, times: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["onset_s"])
        for onset in np.asarray(times, dtype=np.float64):
            writer.writerow([f"{float(onset):.6f}"])


def _write_notes(path: Path, notes: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["start_s", "end_s", "pitch_midi", "amplitude", "hz", "component", "decoder"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for note in notes:
            writer.writerow(
                {
                    "start_s": f"{float(note['start']):.6f}",
                    "end_s": f"{float(note['end']):.6f}",
                    "pitch_midi": int(note["pitch"]),
                    "amplitude": "" if "amplitude" not in note else f"{float(note['amplitude']):.6f}",
                    "hz": "" if "hz" not in note else f"{float(note['hz']):.6f}",
                    "component": "" if "component" not in note else int(note["component"]),
                    "decoder": note.get("decoder", ""),
                }
            )


def _save_prediction(example_id: str, method: str, record: dict) -> None:
    if record.get("status") != "ok":
        return
    estimate = record.get("estimate") or {}
    directory = PREDICTIONS_DIR / example_id
    if "f0_hz" in estimate:
        _write_f0(directory / f"{method}_f0.csv", estimate)
    derived = estimate.get("derived_f0") or {}
    if derived.get("times_s") is not None:
        _write_f0(directory / "basic_pitch_note_derived_f0.csv", derived)
    if "onset_times_s" in estimate:
        _write_onsets(directory / f"{method}_onsets.csv", estimate["onset_times_s"])
    if "notes" in estimate:
        _write_notes(directory / f"{method}_notes.csv", estimate["notes"])
    midi = estimate.get("midi")
    if midi is not None:
        directory.mkdir(parents=True, exist_ok=True)
        midi.write(str(directory / "basic_pitch.mid"))
    if method == "nmf" and "components" in estimate:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            directory / "nmf_rank8.npz",
            components=estimate["components"],
            activations=estimate["activations"],
            frequencies_hz=estimate["frequencies_hz"],
            times_s=estimate["times_s"],
        )


def _metric_rows(record: dict) -> list[dict]:
    rows = []
    base = {
        "example_id": record["example_id"],
        "condition": record["condition"],
        "polyphony": record["polyphony"],
        "method": record["method"],
        "status": record.get("status"),
    }

    def add(task, metric, value, unit, tolerance, note):
        rows.append(
            {
                **base,
                "task": task,
                "metric": metric,
                "value": "" if value is None else value,
                "unit": unit,
                "tolerance": tolerance,
                "note": note,
            }
        )

    pitch = record.get("pitch") or {}
    if pitch.get("status") == "ok":
        add("monophonic_pitch", "raw_pitch_accuracy", pitch["raw_pitch_accuracy"], "fraction", f"{CENT_TOLERANCE} cents", "mir_eval.melody")
        add("monophonic_pitch", "raw_chroma_accuracy", pitch["raw_chroma_accuracy"], "fraction", f"{CENT_TOLERANCE} cents", "mir_eval.melody")
        add("monophonic_pitch", "overall_accuracy", pitch["overall_accuracy"], "fraction", f"{CENT_TOLERANCE} cents", "includes voicing")
        add("monophonic_pitch", "voicing_recall", pitch["voicing_recall"], "fraction", "", "mir_eval.melody.voicing_measures")
        add("monophonic_pitch", "voicing_false_alarm", pitch["voicing_false_alarm"], "fraction", "", "0 if no unvoiced reference frames")
        add("monophonic_pitch", "voicing_accuracy", pitch["voicing_accuracy"], "fraction", "", "frame agreement, this repository")
        add("monophonic_pitch", "median_abs_cents_error_both_voiced", pitch["median_abs_cents_error_both_voiced"], "cents", "both voiced", "not mir_eval")
        add("monophonic_pitch", "mean_abs_cents_error_both_voiced", pitch["mean_abs_cents_error_both_voiced"], "cents", "both voiced", "not mir_eval")
    onset = record.get("onset") or {}
    if onset.get("status") == "ok":
        add("onset_detection", "precision", onset["precision"], "fraction", f"{ONSET_TOLERANCE_S} s", "mir_eval.onset")
        add("onset_detection", "recall", onset["recall"], "fraction", f"{ONSET_TOLERANCE_S} s", "mir_eval.onset")
        add("onset_detection", "f1", onset["f1"], "fraction", f"{ONSET_TOLERANCE_S} s", "mir_eval.onset")
        add("onset_detection", "mean_abs_timing_error_s", onset["mean_abs_timing_error_s"], "seconds", f"{ONSET_TOLERANCE_S} s matches", "matched onsets only")
    notes = record.get("notes") or {}
    if notes.get("status") == "ok":
        caveat = notes.get("caveat") or "Basic Pitch note events"
        for kind, block in (("with_offsets", notes["with_offsets"]), ("without_offsets", notes["without_offsets"])):
            tolerance = (
                f"onset {NOTE_ONSET_TOLERANCE_S} s, pitch {NOTE_PITCH_TOLERANCE_CENTS} cents, "
                f"offset max({NOTE_OFFSET_RATIO} * duration, {NOTE_OFFSET_MIN_TOLERANCE_S} s)"
                if kind == "with_offsets"
                else f"onset {NOTE_ONSET_TOLERANCE_S} s, pitch {NOTE_PITCH_TOLERANCE_CENTS} cents, offsets ignored"
            )
            add("note_transcription", f"{kind}_precision", block["precision"], "fraction", tolerance, caveat)
            add("note_transcription", f"{kind}_recall", block["recall"], "fraction", tolerance, caveat)
            add("note_transcription", f"{kind}_f1", block["f1"], "fraction", tolerance, caveat)
        timing = notes.get("timing_on_onset_pitch_matches") or {}
        add("note_transcription", "mean_abs_onset_error_s", timing.get("mean_abs_onset_error_s"), "seconds", "matches ignoring offsets", caveat)
        add("note_transcription", "mean_abs_offset_error_s", timing.get("mean_abs_offset_error_s"), "seconds", "matches ignoring offsets", caveat)
    nmf = record.get("nmf") or {}
    if nmf.get("status") == "ok":
        add("spectrogram_factorization", "relative_frobenius", nmf["relative_frobenius"], "ratio", f"rank {nmf['n_components']}", "||V-WH||_F / ||V||_F")
        add("spectrogram_factorization", "sklearn_reconstruction_err", nmf["sklearn_reconstruction_err"], "frobenius", f"rank {nmf['n_components']}", "sklearn NMF")
    if record.get("runtime_s_excluding_model_load") is not None:
        add("runtime", "seconds_excluding_model_load", record["runtime_s_excluding_model_load"], "seconds", "", "time.perf_counter")
        add("runtime", "python_tracemalloc_peak_bytes", record.get("python_tracemalloc_peak_bytes"), "bytes", "", "tracemalloc, not RSS")
    return rows


def _save_figures(manifest, records) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    by_id = {example["id"]: example for example in manifest["examples"]}
    by_key = {(record["example_id"], record["method"]): record for record in records}

    example = by_id["A1_scale_piano"]
    audio, sample_rate = load_example_audio(example)
    magnitude, freqs, times = magnitude_spectrogram(audio)
    fig = plot_spectrogram(magnitude, times, freqs, "A1 scale, magnitude spectrogram")
    fig.savefig(FIGURES_DIR / "A1_spectrogram.png", dpi=120)
    import matplotlib.pyplot as plt
    plt.close(fig)

    yin = by_key[("A1_scale_piano", "yin")]
    if yin.get("status") == "ok":
        ref_f0 = []
        # Rebuild reference on the saved grid by reading the csv we just wrote.
        times_list, f0_list, voiced_list = _read_f0(PREDICTIONS_DIR / "A1_scale_piano" / "yin_f0.csv")
        from mir_demo.metrics import notes_to_f0

        ref, _voiced, _poly = notes_to_f0(example["notes"], times_list)
        fig = plot_pitch(times_list, f0_list, voiced_list, times_list, ref, "A1 YIN versus reference MIDI")
        fig.savefig(FIGURES_DIR / "A1_yin_pitch.png", dpi=120)
        plt.close(fig)

    flux = by_key[("A1_scale_piano", "spectral_flux")]
    if flux.get("status") == "ok":
        estimate = flux["estimate"]
        fig = plot_onsets(
            estimate["times_s"],
            estimate["flux"],
            estimate["onset_times_s"],
            reference_onsets(example["notes"]),
            "A1 spectral flux",
        )
        fig.savefig(FIGURES_DIR / "A1_spectral_flux.png", dpi=120)
        plt.close(fig)

    basic = by_key.get(("B1_block_chords", "basic_pitch"))
    if basic and basic.get("status") == "ok":
        fig = plot_piano_roll(
            by_id["B1_block_chords"]["notes"],
            basic["estimate"]["notes"],
            "B1 Basic Pitch versus reference",
            duration=by_id["B1_block_chords"]["midi_end_s"] + 0.5,
        )
        fig.savefig(FIGURES_DIR / "B1_basic_pitch_piano_roll.png", dpi=120)
        plt.close(fig)

    _bar_pitch(records)
    _bar_onset(records)
    _bar_notes(records)


def _read_f0(path: Path):
    times, f0, voiced = [], [], []
    with path.open() as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            times.append(float(row["time_s"]))
            f0.append(float(row["f0_hz"]))
            voiced.append(bool(int(row["voiced"])))
    return np.asarray(times), np.asarray(f0), np.asarray(voiced)


def _bar_pitch(records):
    import matplotlib.pyplot as plt

    labels, values = [], []
    for record in records:
        pitch = record.get("pitch") or {}
        if pitch.get("status") != "ok":
            continue
        if record["condition"] not in {"A", "D"}:
            continue
        if record["method"] not in {"autocorrelation", "yin", "pyin", "basic_pitch"}:
            continue
        if not str(record["example_id"]).startswith("A1"):
            continue
        labels.append(f"{record['method']}\n{record['example_id'].replace('A1_scale_piano', 'A1')}")
        values.append(pitch["raw_pitch_accuracy"])
    if not labels:
        return
    fig = plot_bars(labels, values, "Raw pitch accuracy", "A1 family, monophonic raw pitch accuracy (50 cents)", (0, 1))
    fig.savefig(FIGURES_DIR / "compare_A1_raw_pitch_accuracy.png", dpi=120)
    plt.close(fig)


def _bar_onset(records):
    import matplotlib.pyplot as plt

    labels, values = [], []
    for record in records:
        onset = record.get("onset") or {}
        if onset.get("status") != "ok" or record["method"] != "spectral_flux":
            continue
        if record["example_id"] not in {"A1_scale_piano", "B1_block_chords", "C1_piano_bass"}:
            continue
        labels.append(record["example_id"])
        values.append(onset["f1"])
    if labels:
        fig = plot_bars(labels, values, "Onset F1", "Spectral flux onset F1 (50 ms). Not a note score.", (0, 1))
        fig.savefig(FIGURES_DIR / "compare_spectral_flux_onset_f1.png", dpi=120)
        plt.close(fig)


def _bar_notes(records):
    import matplotlib.pyplot as plt

    labels, values = [], []
    for record in records:
        notes = record.get("notes") or {}
        if notes.get("status") != "ok" or record["method"] != "basic_pitch":
            continue
        if record["condition"] == "D" and "snr00" not in record["example_id"]:
            continue
        if record["condition"] == "D" and not record["example_id"].startswith("A1"):
            continue
        if record["condition"] not in {"A", "B", "C", "D"}:
            continue
        if record["example_id"] not in {
            "A1_scale_piano",
            "B1_block_chords",
            "C1_piano_bass",
            "A1_scale_piano__snr00db",
        }:
            continue
        labels.append(record["example_id"].replace("_scale_piano", "").replace("_block_chords", "").replace("_piano_bass", ""))
        values.append(notes["without_offsets"]["f1"])
    if labels:
        fig = plot_bars(
            labels,
            values,
            "Note F1, offsets ignored",
            "Basic Pitch note F1 without offsets (50 ms, 50 cents). Synthetic corpus.",
            (0, 1),
        )
        fig.savefig(FIGURES_DIR / "compare_basic_pitch_note_f1.png", dpi=120)
        plt.close(fig)


def main() -> None:
    manifest = load_manifest()
    root = REPO_ROOT
    for example in manifest["examples"]:
        audio_path = root / example["audio"]
        if not audio_path.is_file():
            raise FileNotFoundError(f"Missing corpus audio {audio_path}")

    started = time.perf_counter()
    basic_pitch = None
    load_error = None
    load_s = None
    try:
        t0 = time.perf_counter()
        basic_pitch = BasicPitchSession(BASIC_PITCH_ONNX)
        load_s = time.perf_counter() - t0
        print(f"Basic Pitch ONNX loaded in {load_s:.3f} s, backend {basic_pitch.backend}")
    except Exception as exc:  # noqa: BLE001
        load_error = f"{type(exc).__name__}: {exc}"
        print("Basic Pitch failed to load:", load_error)
        traceback.print_exc()

    records = []
    for example in manifest["examples"]:
        audio, sample_rate = load_example_audio(example)
        audio_path = root / example["audio"]
        print(f"== {example['id']} ==")
        for method in METHODS:
            if method == "basic_pitch" and basic_pitch is None:
                records.append(
                    {
                        "example_id": example["id"],
                        "method": method,
                        "condition": example["condition"],
                        "polyphony": example["polyphony"],
                        "status": "error",
                        "error": load_error,
                    }
                )
                print(f"  {method}: error (model did not load)")
                continue
            record = run_method(
                example,
                method,
                audio,
                sample_rate,
                basic_pitch=basic_pitch,
                audio_path=audio_path,
            )
            _save_prediction(example["id"], method, record)
            status = record.get("status")
            extra = ""
            if status == "ok" and "runtime_s_excluding_model_load" in record:
                extra = f" {record['runtime_s_excluding_model_load']:.3f}s"
            print(f"  {method}: {status}{extra}")
            if status != "ok":
                print("   ", record.get("error"))
            records.append(record)

    rows = []
    for record in records:
        rows.extend(_metric_rows(record))
    METRICS_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_CSV_PATH.open("w", newline="") as handle:
        fieldnames = ["example_id", "condition", "polyphony", "method", "status", "task", "metric", "value", "unit", "tolerance", "note"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "label": "CACHED GENUINE RESULT",
        "warning": (
            "These numbers were computed by scripts/run_benchmarks.py on the "
            "machine in hardware. They are not live inference, and they are "
            "not a real-world transcription benchmark. The audio is FluidSynth "
            "output from reference MIDI."
        ),
        "hardware": hardware_dict(),
        "packages": package_versions(),
        "basic_pitch": {
            "package": "basic-pitch",
            "implemented": basic_pitch is not None,
            "onnx": str(BASIC_PITCH_ONNX.relative_to(REPO_ROOT)),
            "sha256": None if basic_pitch is None else basic_pitch.sha256,
            "backend": None if basic_pitch is None else basic_pitch.backend,
            "model_load_s": load_s,
            "load_error": load_error,
            "onset_threshold": BASIC_PITCH_ONSET_THRESHOLD,
            "frame_threshold": BASIC_PITCH_FRAME_THRESHOLD,
            "minimum_note_length_ms": BASIC_PITCH_MINIMUM_NOTE_LENGTH_MS,
            "melodia_trick": BASIC_PITCH_MELODIA_TRICK,
            "runtime_note": (
                "Per-example basic_pitch runtime_s_excluding_model_load is "
                "predict() only. model_load_s is paid once per process. Adding "
                "it to every example would count the load more than once."
            ),
        },
        "tolerances": {
            "pitch_cents": CENT_TOLERANCE,
            "onset_s": ONSET_TOLERANCE_S,
            "note_onset_s": NOTE_ONSET_TOLERANCE_S,
            "note_pitch_cents": NOTE_PITCH_TOLERANCE_CENTS,
            "note_offset_ratio": NOTE_OFFSET_RATIO,
            "note_offset_min_tolerance_s": NOTE_OFFSET_MIN_TOLERANCE_S,
            "nmf_rank": NMF_RANK,
        },
        "alignment": manifest.get("alignment"),
        "wall_time_s": time.perf_counter() - started,
        "results": [strip_estimates(record) for record in records],
    }
    write_json(METRICS_PATH, payload)
    _save_figures(manifest, records)
    print(f"Wrote {METRICS_PATH}")
    print(f"Wall time {payload['wall_time_s']:.1f} s")


if __name__ == "__main__":
    main()
