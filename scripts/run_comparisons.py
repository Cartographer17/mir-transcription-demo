#!/usr/bin/env python3
"""Write like-for-like comparisons without touching the baseline metric files.

Outputs go to outputs/metrics/comparisons/. They are a new run and are not
part of the reviewed baseline.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mir_demo.basic_pitch_runner import BasicPitchSession
from mir_demo.comparisons import (
    ONSET_MERGE_WINDOW_S,
    merge_onsets,
    note_start_times,
    onset_error_examples,
    segment_monophonic_notes,
)
from mir_demo.constants import (
    BASIC_PITCH_ONNX,
    METRICS_CSV_PATH,
    METRICS_PATH,
    ONSET_TOLERANCE_S,
    REPO_ROOT,
)
from mir_demo.hardware import hardware_dict, package_versions
from mir_demo.metrics import note_metrics, notes_to_f0, onset_metrics, pitch_metrics
from mir_demo.onset import spectral_flux_onsets
from mir_demo.pitch import autocorrelation_f0, pyin_f0, yin_f0
from mir_demo.serialize import json_ready, write_json
from mir_demo.synthesis import load_example_audio, load_manifest

OUT_DIR = REPO_ROOT / "outputs" / "metrics" / "comparisons"
LABEL = "NEW / not yet independently reviewed"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _round_list(values, digits=6):
    return [round(float(value), digits) for value in np.asarray(values, dtype=np.float64)]


def _baseline_runtime(baseline_rows, example_id, method):
    for row in baseline_rows:
        if row.get("example_id") == example_id and row.get("method") == method:
            return row.get("runtime_s_excluding_model_load")
    return None


def _snr_label(example: dict) -> str:
    if example.get("noise_snr_db_target") is None:
        return "clean"
    return f"{int(example['noise_snr_db_target'])} dB"


def compare_onsets(example, audio, sample_rate, session: BasicPitchSession, audio_path: Path) -> dict:
    started = time.perf_counter()
    flux = spectral_flux_onsets(audio, sample_rate=sample_rate)
    flux_s = time.perf_counter() - started
    flux_onsets = merge_onsets(flux["onset_times_s"])
    predict_started = time.perf_counter()
    predicted = session.predict(audio_path)
    predict_s = time.perf_counter() - predict_started
    raw_note_onsets = note_start_times(predicted["notes"])
    basic_onsets = merge_onsets(raw_note_onsets)
    reference = merge_onsets(note_start_times(example["notes"]))
    flux_scores = onset_metrics(reference, flux_onsets)
    basic_scores = onset_metrics(reference, basic_onsets)
    return {
        "example_id": example["id"],
        "condition": example["condition"],
        "polyphony": example["polyphony"],
        "snr": _snr_label(example),
        "noise_snr_db_target": example.get("noise_snr_db_target"),
        "reference_onsets_s": _round_list(reference),
        "spectral_flux_onsets_s": _round_list(flux_onsets),
        "basic_pitch_onsets_s": _round_list(basic_onsets),
        "basic_pitch_raw_note_onsets_s": _round_list(raw_note_onsets),
        "n_basic_pitch_notes": len(predicted["notes"]),
        "flux_times_s": _round_list(flux["times_s"]),
        "flux": [round(float(value), 6) for value in flux["flux"]],
        "spectral_flux": flux_scores,
        "basic_pitch": basic_scores,
        "spectral_flux_errors": onset_error_examples(reference, flux_onsets),
        "basic_pitch_errors": onset_error_examples(reference, basic_onsets),
        "spectral_flux_runtime_s": flux_s,
        "basic_pitch_predict_runtime_s": predict_s,
        "basic_pitch_notes": predicted["notes"],
    }


def compare_pipeline(example, audio, sample_rate, basic_pitch_notes, basic_pitch_runtime_s) -> dict:
    started = time.perf_counter()
    track = pyin_f0(audio, sample_rate=sample_rate)
    flux = spectral_flux_onsets(audio, sample_rate=sample_rate)
    onsets = merge_onsets(flux["onset_times_s"])
    notes = segment_monophonic_notes(
        onsets,
        track["times_s"],
        track["f0_hz"],
        track["voiced"],
        audio_duration_s=float(audio.shape[0] / sample_rate),
    )
    pipeline_s = time.perf_counter() - started
    traditional = note_metrics(example["notes"], notes)
    neural = note_metrics(example["notes"], basic_pitch_notes)
    return {
        "example_id": example["id"],
        "condition": example["condition"],
        "polyphony": example["polyphony"],
        "snr": _snr_label(example),
        "noise_snr_db_target": example.get("noise_snr_db_target"),
        "pipeline_notes": notes,
        "basic_pitch_notes": basic_pitch_notes,
        "pipeline": traditional,
        "basic_pitch": neural,
        "pipeline_runtime_s": pipeline_s,
        "basic_pitch_predict_runtime_s": basic_pitch_runtime_s,
        "pipeline_errors": _note_error_examples(example["notes"], notes),
        "basic_pitch_errors": _note_error_examples(example["notes"], basic_pitch_notes),
    }


def _note_error_examples(reference_notes, estimated_notes) -> dict:
    import mir_eval
    from mir_demo.metrics import _note_arrays

    ref_intervals, ref_pitches = _note_arrays(reference_notes)
    est_intervals, est_pitches = _note_arrays(estimated_notes)
    ref_sorted = [reference_notes[int(i)] for i in np.argsort([float(note["start"]) for note in reference_notes])]
    est_sorted = [estimated_notes[int(i)] for i in np.argsort([float(note["start"]) for note in estimated_notes])]
    if ref_pitches.size == 0 or est_pitches.size == 0:
        return {
            "n_missed": int(ref_pitches.size),
            "n_extra": int(est_pitches.size),
            "n_shifted": 0,
            "missed": [],
            "extra": [],
            "shifted": [],
        }
    matching = mir_eval.transcription.match_notes(
        ref_intervals,
        ref_pitches,
        est_intervals,
        est_pitches,
        onset_tolerance=0.05,
        pitch_tolerance=50.0,
        offset_ratio=None,
    )
    matched_ref = {int(i) for i, _j in matching}
    matched_est = {int(j) for _i, j in matching}
    missed = [
        {"start": float(ref_sorted[i]["start"]), "pitch": int(ref_sorted[i]["pitch"])}
        for i in range(len(ref_sorted))
        if i not in matched_ref
    ]
    extra = [
        {"start": float(est_sorted[j]["start"]), "pitch": int(est_sorted[j]["pitch"])}
        for j in range(len(est_sorted))
        if j not in matched_est
    ]
    shifted = []
    for ref_i, est_i in matching:
        error = float(est_intervals[est_i, 0] - ref_intervals[ref_i, 0])
        if abs(error) > 0.01:
            shifted.append(
                {
                    "reference_start": float(ref_intervals[ref_i, 0]),
                    "estimate_start": float(est_intervals[est_i, 0]),
                    "reference_pitch": int(ref_sorted[ref_i]["pitch"]),
                    "estimate_pitch": int(est_sorted[est_i]["pitch"]),
                    "onset_error_s": error,
                }
            )
    return {
        "n_missed": len(missed),
        "n_extra": len(extra),
        "n_shifted": len(shifted),
        "missed": missed[:8],
        "extra": extra[:8],
        "shifted": shifted[:8],
    }


def _write_onset_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "example_id",
        "condition",
        "polyphony",
        "snr",
        "method",
        "precision",
        "recall",
        "f1",
        "mean_abs_timing_error_s",
        "median_abs_timing_error_s",
        "n_reference",
        "n_estimated",
        "n_matched",
        "n_missed",
        "n_extra",
        "n_shifted",
        "runtime_s",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            for method, score_key, runtime_key, error_key in (
                ("spectral_flux", "spectral_flux", "spectral_flux_runtime_s", "spectral_flux_errors"),
                ("basic_pitch_onsets", "basic_pitch", "basic_pitch_predict_runtime_s", "basic_pitch_errors"),
            ):
                score = row[score_key]
                errors = row[error_key]
                writer.writerow(
                    {
                        "example_id": row["example_id"],
                        "condition": row["condition"],
                        "polyphony": row["polyphony"],
                        "snr": row["snr"],
                        "method": method,
                        "precision": score["precision"],
                        "recall": score["recall"],
                        "f1": score["f1"],
                        "mean_abs_timing_error_s": score["mean_abs_timing_error_s"],
                        "median_abs_timing_error_s": score["median_abs_timing_error_s"],
                        "n_reference": score["n_reference"],
                        "n_estimated": score["n_estimated"],
                        "n_matched": score["n_matched"],
                        "n_missed": errors["n_missed"],
                        "n_extra": errors["n_extra"],
                        "n_shifted": errors["n_shifted"],
                        "runtime_s": row[runtime_key],
                    }
                )


def _write_note_csv(path: Path, rows: list[dict], pairs: tuple) -> None:
    fieldnames = [
        "example_id",
        "snr",
        "method",
        "f1_with_offsets",
        "f1_without_offsets",
        "precision_without_offsets",
        "recall_without_offsets",
        "mean_abs_onset_error_s",
        "mean_abs_offset_error_s",
        "n_reference",
        "n_estimated",
        "n_missed",
        "n_extra",
        "runtime_s",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            for name, score_key, runtime_key, error_key in pairs:
                score = row[score_key]
                errors = row[error_key]
                timing = score.get("timing_on_onset_pitch_matches") or {}
                writer.writerow(
                    {
                        "example_id": row["example_id"],
                        "snr": row["snr"],
                        "method": name,
                        "f1_with_offsets": score["with_offsets"]["f1"],
                        "f1_without_offsets": score["without_offsets"]["f1"],
                        "precision_without_offsets": score["without_offsets"]["precision"],
                        "recall_without_offsets": score["without_offsets"]["recall"],
                        "mean_abs_onset_error_s": timing.get("mean_abs_onset_error_s"),
                        "mean_abs_offset_error_s": timing.get("mean_abs_offset_error_s"),
                        "n_reference": score["n_reference"],
                        "n_estimated": score["n_estimated"],
                        "n_missed": errors["n_missed"],
                        "n_extra": errors["n_extra"],
                        "runtime_s": row[runtime_key],
                    }
                )


def _plot_snr(path: Path, rows: list[dict], metric_of, title: str, ylabel: str) -> None:
    families = []
    for row in rows:
        source = row["example_id"].split("__snr")[0]
        if source not in families and any(
            item["example_id"] == source or item["example_id"].startswith(source + "__snr") for item in rows
        ):
            if any(item.get("noise_snr_db_target") is not None and item["example_id"].startswith(source) for item in rows):
                families.append(source)
    if not families:
        return
    fig, axis = plt.subplots(figsize=(8, 4.2))
    order = ["clean", "20 dB", "10 dB", "0 dB"]
    for family in families:
        members = [row for row in rows if row["example_id"] == family or row["example_id"].startswith(family + "__snr")]
        members = sorted(members, key=lambda row: order.index(row["snr"]) if row["snr"] in order else 99)
        xs = list(range(len(members)))
        for method, color in metric_of:
            ys = [method(row) for row in members]
            axis.plot(xs, ys, marker="o", label=f"{family.split('_')[0]} {method.__name__}", color=color)
        axis.set_xticks(xs, [row["snr"] for row in members])
    axis.set_ylabel(ylabel)
    axis.set_xlabel("Noise condition (clean is not assigned a numeric SNR)")
    axis.set_ylim(-0.05, 1.05)
    axis.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _snr_onset_plot(path: Path, rows: list[dict]) -> None:
    families = []
    for row in rows:
        source = row["example_id"].split("__snr")[0]
        if any(item.get("noise_snr_db_target") is not None and item["example_id"].startswith(source + "__") for item in rows):
            if source not in families:
                families.append(source)
    order = ["clean", "20 dB", "10 dB", "0 dB"]
    fig, axis = plt.subplots(figsize=(8.2, 4.4))
    markers = {"spectral_flux": "o", "basic_pitch": "s"}
    for family in families:
        members = sorted(
            [row for row in rows if row["example_id"] == family or row["example_id"].startswith(family + "__snr")],
            key=lambda row: order.index(row["snr"]),
        )
        xs = np.arange(len(members))
        axis.plot(xs, [row["spectral_flux"]["f1"] for row in members], marker="o", label=f"{family} spectral flux")
        axis.plot(xs, [row["basic_pitch"]["f1"] for row in members], marker="s", linestyle="--", label=f"{family} Basic Pitch onsets")
        axis.set_xticks(xs, [row["snr"] for row in members])
    axis.set_ylim(-0.05, 1.05)
    axis.set_ylabel("Onset F1 (50 ms)")
    axis.set_xlabel("Noise condition")
    axis.legend(fontsize=7, ncol=2)
    fig.suptitle("Onset detection versus noise. Not a note score.")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    del markers


def _snr_note_plot(path: Path, rows: list[dict], title: str) -> None:
    order = ["clean", "20 dB", "10 dB", "0 dB"]
    families = []
    for row in rows:
        source = row["example_id"].split("__snr")[0]
        if any(item.get("noise_snr_db_target") is not None and str(item["example_id"]).startswith(source + "__") for item in rows):
            if source not in families:
                families.append(source)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for axis, key, subtitle in (
        (axes[0], "without_offsets", "F1, offsets ignored"),
        (axes[1], "with_offsets", "F1, offsets required"),
    ):
        for family in families:
            members = sorted(
                [row for row in rows if row["example_id"] == family or row["example_id"].startswith(family + "__snr")],
                key=lambda row: order.index(row["snr"]) if row["snr"] in order else 99,
            )
            if not members:
                continue
            xs = np.arange(len(members))
            axis.plot(xs, [row["pipeline"][key]["f1"] if "pipeline" in row else row["nmf"][key]["f1"] for row in members], marker="o", label=f"{family.split('_')[0]} traditional/NMF")
            axis.plot(xs, [row["basic_pitch"][key]["f1"] for row in members], marker="s", linestyle="--", label=f"{family.split('_')[0]} Basic Pitch")
            axis.set_xticks(xs, [row["snr"] for row in members])
            axis.set_ylim(-0.05, 1.05)
            axis.set_title(subtitle)
        axis.legend(fontsize=7)
    axes[0].set_ylabel("Note F1")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _pitch_from_saved(example, method) -> dict | None:
    path = REPO_ROOT / "outputs" / "predictions" / example["id"] / f"{method}_f0.csv"
    if method == "basic_pitch":
        path = REPO_ROOT / "outputs" / "predictions" / example["id"] / "basic_pitch_note_derived_f0.csv"
    if not path.is_file():
        return None
    times, f0, voiced = [], [], []
    with path.open() as handle:
        reader = csv.DictReader(handle)
        for record in reader:
            times.append(float(record["time_s"]))
            f0.append(float(record["f0_hz"]))
            voiced.append(bool(int(record["voiced"])))
    times_a = np.asarray(times)
    f0_a = np.asarray(f0)
    voiced_a = np.asarray(voiced)
    ref, _flag, polyphonic = notes_to_f0(example["notes"], times_a)
    if polyphonic:
        return None
    scores = pitch_metrics(times_a, ref, times_a, f0_a, voiced_a)
    scores["source_file"] = str(path.relative_to(REPO_ROOT))
    return scores


def _notes_from_csv(path: Path) -> list[dict]:
    notes = []
    with path.open() as handle:
        for record in csv.DictReader(handle):
            notes.append(
                {
                    "start": float(record["start_s"]),
                    "end": float(record["end_s"]),
                    "pitch": int(record["pitch_midi"]),
                }
            )
    return notes


def build_pitch_table(manifest, baseline_rows) -> list[dict]:
    rows = []
    for example in manifest["examples"]:
        if example["polyphony"] != "monophonic":
            continue
        for method in ("autocorrelation", "yin", "pyin", "basic_pitch"):
            scores = _pitch_from_saved(example, method)
            if scores is None:
                continue
            rows.append(
                {
                    "example_id": example["id"],
                    "snr": _snr_label(example),
                    "method": method,
                    "scores": scores,
                    "runtime_s": _baseline_runtime(baseline_rows, example["id"], method),
                    "runtime_source": "outputs/metrics/results.json from the reviewed baseline run",
                    "f0_source": (
                        "Discrete Basic Pitch note events sampled onto the frame grid, not a continuous F0 regression."
                        if method == "basic_pitch"
                        else "Frame tracker saved in the baseline prediction CSV."
                    ),
                }
            )
    return rows


def build_nmf_table(manifest) -> list[dict]:
    rows = []
    for example in manifest["examples"]:
        nmf_path = REPO_ROOT / "outputs" / "predictions" / example["id"] / "nmf_notes.csv"
        basic_path = REPO_ROOT / "outputs" / "predictions" / example["id"] / "basic_pitch_notes.csv"
        if not nmf_path.is_file() or not basic_path.is_file():
            continue
        nmf_notes = _notes_from_csv(nmf_path)
        basic_notes = _notes_from_csv(basic_path)
        nmf_scores = note_metrics(example["notes"], nmf_notes)
        basic_scores = note_metrics(example["notes"], basic_notes)
        rows.append(
            {
                "example_id": example["id"],
                "condition": example["condition"],
                "polyphony": example["polyphony"],
                "snr": _snr_label(example),
                "noise_snr_db_target": example.get("noise_snr_db_target"),
                "nmf": nmf_scores,
                "basic_pitch": basic_scores,
                "nmf_errors": _note_error_examples(example["notes"], nmf_notes),
                "basic_pitch_errors": _note_error_examples(example["notes"], basic_notes),
                "nmf_notes": nmf_notes,
                "basic_pitch_notes": basic_notes,
                "nmf_runtime_s": None,
                "basic_pitch_predict_runtime_s": None,
                "measurement": "recomputed from saved baseline note CSV files; not a new model run",
                "nmf_label": "Naive argmax-bin decoder written for this demo, not a published transcription system.",
            }
        )
    return rows


def _plot_pitch_snr(path: Path, rows: list[dict]) -> None:
    order = ["clean", "20 dB", "10 dB", "0 dB"]
    methods = ("autocorrelation", "yin", "pyin", "basic_pitch")
    a1 = [row for row in rows if row["example_id"].startswith("A1_scale_piano")]
    fig, axis = plt.subplots(figsize=(8, 4.2))
    snrs = []
    for method in methods:
        members = sorted(
            [row for row in a1 if row["method"] == method],
            key=lambda row: order.index(row["snr"]),
        )
        if not snrs:
            snrs = [row["snr"] for row in members]
        axis.plot(
            np.arange(len(members)),
            [row["scores"]["raw_pitch_accuracy"] for row in members],
            marker="o",
            label=method,
        )
    axis.set_xticks(np.arange(len(snrs)), snrs)
    axis.set_ylim(-0.05, 1.05)
    axis.set_ylabel("Raw pitch accuracy (50 cents)")
    axis.set_xlabel("Noise condition on A1 only")
    axis.legend(fontsize=8)
    fig.suptitle("Monophonic pitch versus noise. Basic Pitch F0 is note-derived.")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    before_csv = _sha256(METRICS_CSV_PATH)
    before_json = _sha256(METRICS_PATH)
    manifest = load_manifest()
    baseline = json.loads(METRICS_PATH.read_text())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    load_started = time.perf_counter()
    session = BasicPitchSession(BASIC_PITCH_ONNX)
    load_s = time.perf_counter() - load_started
    onset_rows = []
    pipeline_rows = []
    for example in manifest["examples"]:
        audio, sample_rate = load_example_audio(example)
        audio_path = REPO_ROOT / example["audio"]
        print(f"onset {example['id']}")
        onset = compare_onsets(example, audio, sample_rate, session, audio_path)
        onset_rows.append(onset)
        if example["polyphony"] == "monophonic":
            print(f"pipeline {example['id']}")
            pipeline_rows.append(
                compare_pipeline(
                    example,
                    audio,
                    sample_rate,
                    onset["basic_pitch_notes"],
                    onset["basic_pitch_predict_runtime_s"],
                )
            )
    header = {
        "label": LABEL,
        "cached_genuine": True,
        "not_the_reviewed_baseline": True,
        "hardware": hardware_dict(),
        "packages": package_versions(),
        "basic_pitch_model_load_s": load_s,
        "basic_pitch_sha256": session.sha256,
        "basic_pitch_backend": session.backend,
        "onset_merge_window_s": ONSET_MERGE_WINDOW_S,
        "onset_tolerance_s": ONSET_TOLERANCE_S,
        "merge_rule": (
            "Sort onset times. A time joins the current cluster only when it is "
            "within 30 ms of that cluster's first time. The reported onset is "
            "the median. The same rule is applied to reference note starts, "
            "spectral-flux peaks, and Basic Pitch note starts. Basic Pitch "
            "onsets ignore pitch. Evaluation then uses mir_eval onset F-measure "
            "with a 50 ms window."
        ),
        "pipeline_rule": (
            "pYIN was chosen over YIN because its voicing track remains defined "
            "when YIN's fixed 0.1 threshold marks every frame unvoiced, which "
            "happened on A1 at 0 dB in the baseline. Each merged spectral-flux "
            "onset starts a note. MIDI pitch is the nearest note to the median "
            "voiced F0 in the first 50 ms of voicing. The note ends at the next "
            "onset, the first unvoiced frame after voicing begins, or the first "
            "frame with a different rounded MIDI pitch, whichever is earliest. "
            "Notes shorter than 50 ms are dropped. A pitch change does not "
            "create an onset. Reference notes are not an input."
        ),
        "baseline_results_csv_sha256": before_csv,
        "baseline_results_json_sha256": before_json,
    }
    write_json(OUT_DIR / "onset_comparison.json", {**header, "rows": onset_rows})
    write_json(OUT_DIR / "monophonic_pipeline.json", {**header, "rows": pipeline_rows})
    _write_onset_csv(OUT_DIR / "onset_comparison.csv", onset_rows)
    _write_note_csv(
        OUT_DIR / "monophonic_pipeline.csv",
        pipeline_rows,
        (
            ("pyin_plus_spectral_flux", "pipeline", "pipeline_runtime_s", "pipeline_errors"),
            ("basic_pitch", "basic_pitch", "basic_pitch_predict_runtime_s", "basic_pitch_errors"),
        ),
    )
    _snr_onset_plot(OUT_DIR / "onset_f1_vs_noise.png", onset_rows)
    _snr_note_plot(
        OUT_DIR / "monophonic_note_f1_vs_noise.png",
        pipeline_rows,
        "Monophonic note F1 versus noise. pYIN + spectral flux versus Basic Pitch.",
    )

    pitch_rows = build_pitch_table(manifest, baseline["results"])
    write_json(
        OUT_DIR / "monophonic_pitch.json",
        {
            **header,
            "measurement": "Metrics recomputed from the reviewed baseline prediction CSVs. Runtimes are copied from results.json and were not re-timed.",
            "rows": pitch_rows,
        },
    )
    with (OUT_DIR / "monophonic_pitch.csv").open("w", newline="") as handle:
        fieldnames = [
            "example_id",
            "snr",
            "method",
            "raw_pitch_accuracy",
            "voicing_recall",
            "voicing_false_alarm",
            "median_abs_cents_error_both_voiced",
            "runtime_s",
            "f0_source",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in pitch_rows:
            scores = row["scores"]
            writer.writerow(
                {
                    "example_id": row["example_id"],
                    "snr": row["snr"],
                    "method": row["method"],
                    "raw_pitch_accuracy": scores["raw_pitch_accuracy"],
                    "voicing_recall": scores["voicing_recall"],
                    "voicing_false_alarm": scores["voicing_false_alarm"],
                    "median_abs_cents_error_both_voiced": scores["median_abs_cents_error_both_voiced"],
                    "runtime_s": row["runtime_s"],
                    "f0_source": row["f0_source"],
                }
            )
    _plot_pitch_snr(OUT_DIR / "monophonic_pitch_vs_noise.png", pitch_rows)

    nmf_rows = build_nmf_table(manifest)
    # Runtimes from the baseline, labeled as such.
    for row in nmf_rows:
        row["nmf_runtime_s"] = _baseline_runtime(baseline["results"], row["example_id"], "nmf")
        row["basic_pitch_predict_runtime_s"] = _baseline_runtime(baseline["results"], row["example_id"], "basic_pitch")
    write_json(
        OUT_DIR / "nmf_vs_basic_pitch.json",
        {
            **header,
            "measurement": "Note metrics recomputed from the reviewed baseline note CSVs. NMF is the naive decoder, not a published system. Runtimes are from results.json.",
            "rows": nmf_rows,
        },
    )
    _write_note_csv(
        OUT_DIR / "nmf_vs_basic_pitch.csv",
        nmf_rows,
        (
            ("nmf_naive_decoder", "nmf", "nmf_runtime_s", "nmf_errors"),
            ("basic_pitch", "basic_pitch", "basic_pitch_predict_runtime_s", "basic_pitch_errors"),
        ),
    )
    _snr_note_plot(
        OUT_DIR / "nmf_note_f1_vs_noise.png",
        nmf_rows,
        "Naive NMF decoder versus Basic Pitch. Not the monophonic pipeline.",
    )
    after_csv = _sha256(METRICS_CSV_PATH)
    after_json = _sha256(METRICS_PATH)
    if after_csv != before_csv or after_json != before_json:
        raise SystemExit("Baseline metric files changed. That is not allowed.")
    print("baseline csv", after_csv)
    print("baseline json", after_json)
    print("wrote", OUT_DIR)


if __name__ == "__main__":
    main()
