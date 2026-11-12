#!/usr/bin/env python3
"""Score two MAESTRO v3 excerpts. Does not touch the synthetic result files.

Spectral flux is scored only as onset detection. Note F1 is reserved for the
naive NMF decoder, Basic Pitch, Onsets and Frames, and MT3.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pretty_midi
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mir_demo.basic_pitch_runner import BasicPitchSession
from mir_demo.comparisons import merge_onsets
from mir_demo.constants import REPO_ROOT, SAMPLE_RATE
from mir_demo.hardware import hardware_dict
from mir_demo.metrics import note_metrics, onset_metrics, reference_onsets
from mir_demo.nmf_decompose import nmf_on_audio
from mir_demo.onset import spectral_flux_onsets
from mir_demo.real_audio import (
    apply_sustain,
    check_metric_category,
    crop_audio,
    crop_notes,
    notes_from_pretty_midi,
    notes_to_pretty_midi,
)
from mir_demo.signal import magnitude_spectrogram

OUT_ROOT = REPO_ROOT / "outputs" / "real_audio"
FULL_WAV = {
    "bach_bwv850_2017": Path("/tmp/maestro/wav/bwv850.wav"),
    "chopin_op15_no1_2015": Path("/tmp/maestro/wav/chopin_op9_3.wav"),
}
FULL_MIDI = {
    "bach_bwv850_2017": Path("/tmp/maestro/midi/bwv850.mid"),
    "chopin_op15_no1_2015": Path("/tmp/maestro/midi/chopin_op9_3.mid"),
}

LICENSE_QUOTE = (
    "The dataset is made available by Google LLC under a Creative Commons "
    "Attribution Non-Commercial Share-Alike 4.0 (CC BY-NC-SA 4.0) license."
)
ATTRIBUTION = (
    "Excerpt from the MAESTRO v3.0.0 dataset, made available by Google LLC "
    "under CC BY-NC-SA 4.0. Cite Hawthorne, Stasyuk, Roberts, Simon, Huang, "
    "Dieleman, Elsen, Engel, and Eck, \"Enabling Factorized Piano Music Modeling "
    "and Generation with the MAESTRO Dataset,\" ICLR 2019. "
    "Classroom demonstration, non-commercial. https://magenta.tensorflow.org/datasets/maestro"
)

EXCERPTS = [
    {
        "excerpt_id": "bach_bwv850_2017",
        "composer": "Johann Sebastian Bach",
        "title": "Prelude and Fugue in D Major, WTC I, BWV 850",
        "year": "2017",
        "split": "test",
        "audio_filename": "2017/MIDI-Unprocessed_053_PIANO053_MID--AUDIO-split_07-06-17_Piano-e_3-04_wav--1.wav",
        "midi_filename": "2017/MIDI-Unprocessed_053_PIANO053_MID--AUDIO-split_07-06-17_Piano-e_3-04_wav--1.midi",
        "tfrecord_shard": "maestro-v3.0.0_ns_wav_test.tfrecord-00016-of-00025",
        "nominal_t0": 95.0,
        "nominal_t1": 120.0,
        "why": (
            "Test-split performance of a recognizable public-domain work. "
            "The 25 s window starts at 95 s, in the fugue, after the prelude. "
            "The prelude's first 25 s has about 280 note onsets of very short duration. "
            "That arpeggiated opening is the more pattern-like texture. "
            "The window at 95–120 s has 161 onsets, mean written duration about 0.37 s "
            "before sustain, which is enough polyphony to point at a missed voice "
            "without being the densest stretch. It was not chosen by looking at model scores."
        ),
    },
    {
        "excerpt_id": "chopin_op15_no1_2015",
        "composer": "Frédéric Chopin",
        "title": "Nocturne Op. 15 No. 1 in F Major",
        "year": "2015",
        "split": "test",
        "audio_filename": "2015/MIDI-Unprocessed_R1_D1-9-12_mid--AUDIO-from_mp3_12_R1_2015_wav--3.wav",
        "midi_filename": "2015/MIDI-Unprocessed_R1_D1-9-12_mid--AUDIO-from_mp3_12_R1_2015_wav--3.midi",
        "tfrecord_shard": "maestro-v3.0.0_ns_wav_test.tfrecord-00012-of-00025",
        "nominal_t0": 70.0,
        "nominal_t1": 95.0,
        "why": (
            "Second MAESTRO test-split piano excerpt, used because the MusicNet audio "
            "archive is one 11 GB tar with no per-file WAV. This is not a multi-instrument "
            "recording. The window is 70–95 s, where the note density rises out of the "
            "lyrical opening into the faster middle section (232 onsets). "
            "The opening 25 s is the quieter nocturne texture. "
            "The densest 25 s, 110–135 s, has 451 onsets and would be hard to read note by note. "
            "The window was chosen from the MIDI density, before model scores."
        ),
    },
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _blank_note_fields() -> dict:
    return {
        "precision_with_offsets": "",
        "recall_with_offsets": "",
        "f1_with_offsets": "",
        "mean_abs_offset_error_s": "",
        "n_drum_notes": "",
        "program_aware_f1_without_offsets": "",
        "program_aware_f1_with_offsets": "",
        "programs_estimated": "",
    }


def prepare(spec: dict) -> dict:
    excerpt_dir = OUT_ROOT / spec["excerpt_id"]
    excerpt_dir.mkdir(parents=True, exist_ok=True)
    audio, sample_rate = sf.read(FULL_WAV[spec["excerpt_id"]], always_2d=True, dtype="float32")
    cropped, actual_t0, actual_t1 = crop_audio(audio, sample_rate, spec["nominal_t0"], spec["nominal_t1"])
    excerpt_path = excerpt_dir / "excerpt.wav"
    sf.write(excerpt_path, cropped, sample_rate, subtype="PCM_16")
    infer_dir = Path("/tmp/maestro/infer")
    infer_dir.mkdir(parents=True, exist_ok=True)
    infer_path = infer_dir / f"{spec['excerpt_id']}.wav"
    shutil.copy(excerpt_path, infer_path)
    mono = np.mean(cropped, axis=1)
    mono_22050 = librosa.resample(mono, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
    mono_path = excerpt_dir / "excerpt_22050_mono.wav"
    sf.write(mono_path, mono_22050, SAMPLE_RATE, subtype="PCM_16")

    raw = pretty_midi.PrettyMIDI(str(FULL_MIDI[spec["excerpt_id"]]))
    sustained = apply_sustain(raw)
    reference, _drums = notes_from_pretty_midi(sustained)
    reference = crop_notes(reference, actual_t0, actual_t1)
    reference_path = excerpt_dir / "reference.mid"
    notes_to_pretty_midi(reference).write(str(reference_path))
    unsustained, _ = notes_from_pretty_midi(raw)
    unsustained = crop_notes(unsustained, actual_t0, actual_t1)

    provenance = {
        "label": "REAL RECORDING",
        "not_controlled_synthetic": True,
        "dataset": "MAESTRO",
        "dataset_version": "v3.0.0",
        "split": spec["split"],
        "composer": spec["composer"],
        "title": spec["title"],
        "year": spec["year"],
        "audio_filename": spec["audio_filename"],
        "midi_filename": spec["midi_filename"],
        "csv_url": "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.csv",
        "midi_zip_url": "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip",
        "full_archive_url_not_downloaded": "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.zip",
        "audio_source": (
            "Individual WAV objects are not in the public bucket. "
            f"This recording was read from {spec['tfrecord_shard']} "
            "under https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/ "
            "by scripts/extract_maestro_tfrecord.py. The 108 GB zip was not downloaded."
        ),
        "license": "CC BY-NC-SA 4.0",
        "license_quote": LICENSE_QUOTE,
        "license_source": "https://magenta.tensorflow.org/datasets/maestro",
        "attribution": ATTRIBUTION,
        "nominal_interval_s": [spec["nominal_t0"], spec["nominal_t1"]],
        "sample_interval_s": [actual_t0, actual_t1],
        "why": spec["why"],
        "boundary_rule": (
            "Include notes whose onset is in [t0, t1), clip the offset to t1, "
            "exclude notes that start before t0, then subtract t0. "
            "t0 and t1 are the sample-grid times of the audio crop."
        ),
        "sustain": (
            "CC64 >= 64 extends a note until the pedal lifts or the next same-pitch "
            "note on that instrument, matching note_seq.apply_sustain_control_changes. "
            "Sustain is applied to the full performance before the crop, and to every "
            "prediction MIDI before its crop. With-offset F1 uses those offsets."
        ),
        "models_saw": "The cropped excerpt only. No padded context was passed to the models.",
        "traditional_resample": (
            f"Mono mean, then librosa.resample to {SAMPLE_RATE} Hz for spectral flux and "
            "the naive NMF decoder, because those functions use the project's 22050 Hz STFT. "
            "Basic Pitch, Onsets and Frames, and MT3 receive excerpt.wav at the file's "
            "native rate and resample inside their own code (22050, 16000, and 16000 Hz)."
        ),
        "full_audio_sha256": _sha256(FULL_WAV[spec["excerpt_id"]]),
        "full_midi_sha256": _sha256(FULL_MIDI[spec["excerpt_id"]]),
        "excerpt_sha256": _sha256(excerpt_path),
        "excerpt_22050_sha256": _sha256(mono_path),
        "reference_midi_sha256": _sha256(reference_path),
        "native_sample_rate": int(sample_rate),
        "native_channels": int(cropped.shape[1]),
        "n_reference_notes_after_sustain": len(reference),
        "n_reference_notes_before_sustain": len(unsustained),
        "hardware": hardware_dict(),
    }
    (excerpt_dir / "ATTRIBUTION.txt").write_text(ATTRIBUTION + "\n" + LICENSE_QUOTE + "\n")
    (excerpt_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    np.save(excerpt_dir / "reference_notes.npy", np.array(reference, dtype=object))
    (excerpt_dir / "reference_notes.json").write_text(json.dumps(reference) + "\n")
    return {
        "dir": excerpt_dir,
        "excerpt": excerpt_path,
        "infer_wav": infer_path,
        "mono": mono_path,
        "reference": reference,
        "duration": actual_t1 - actual_t0,
        "provenance": provenance,
    }


def _prediction_notes(midi_path: Path, duration: float) -> tuple[list[dict], int]:
    midi = apply_sustain(pretty_midi.PrettyMIDI(str(midi_path)))
    notes, drums = notes_from_pretty_midi(midi)
    return crop_notes(notes, 0.0, duration), drums


def _write_notes(path: Path, notes: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    notes_to_pretty_midi(notes).write(str(path))


def run_local(bundle: dict, pitch_session: BasicPitchSession | None) -> tuple[BasicPitchSession, dict]:
    """Flux, naive NMF, and Basic Pitch. Returns timings."""
    audio, sample_rate = sf.read(bundle["mono"], always_2d=False, dtype="float64")
    if audio.ndim != 1:
        audio = np.mean(audio, axis=1)
    duration = bundle["duration"]
    pred = bundle["dir"] / "predictions"
    pred.mkdir(exist_ok=True)

    t0 = time.perf_counter()
    flux = spectral_flux_onsets(np.asarray(audio), sample_rate=sample_rate)
    flux_s = time.perf_counter() - t0
    np.save(bundle["dir"] / "flux_onsets.npy", flux["onset_times_s"])

    t0 = time.perf_counter()
    nmf = nmf_on_audio(np.asarray(audio))
    nmf_s = time.perf_counter() - t0
    nmf_notes = crop_notes(nmf["notes"], 0.0, duration)
    _write_notes(pred / "nmf_naive.mid", nmf_notes)
    (bundle["dir"] / "nmf_notes.json").write_text(json.dumps(nmf_notes) + "\n")

    load_s = 0.0
    if pitch_session is None:
        t0 = time.perf_counter()
        pitch_session = BasicPitchSession()
        load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    result = pitch_session.predict(bundle["excerpt"])
    predict_s = time.perf_counter() - t0
    if result["midi"] is not None:
        result["midi"].write(str(pred / "basic_pitch_raw.mid"))
    bp_notes = crop_notes(result["notes"], 0.0, duration)
    for note in bp_notes:
        note.pop("amplitude", None)
    _write_notes(pred / "basic_pitch.mid", bp_notes)
    (bundle["dir"] / "basic_pitch_notes.json").write_text(json.dumps(bp_notes) + "\n")
    return pitch_session, {
        "flux_inference_s": flux_s,
        "nmf_inference_s": nmf_s,
        "nmf_load_s": 0.0,
        "basic_pitch_load_s": load_s,
        "basic_pitch_inference_s": predict_s,
        "flux_onsets": flux["onset_times_s"],
        "nmf_notes": nmf_notes,
        "basic_pitch_notes": bp_notes,
    }


def run_onsets_and_frames(bundles: list[dict]) -> dict:
    log_path = OUT_ROOT / "onsets_and_frames_run.log"
    wavs = [str(bundle["infer_wav"]) for bundle in bundles]
    command = [
        "/tmp/oaf38/bin/python",
        "-m",
        "magenta.models.onsets_frames_transcription.onsets_frames_transcription_transcribe",
        "--model_dir=/tmp/oaf-ckpt/train",
        "--config=onsets_frames",
        *wavs,
    ]
    started = time.perf_counter()
    with log_path.open("w") as handle:
        proc = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=False)
    wall = time.perf_counter() - started
    if proc.returncode != 0:
        raise RuntimeError(f"Onsets and Frames failed. See {log_path}")
    timings = {"per_file_s": _oaf_file_times(log_path)}
    for bundle in bundles:
        produced = Path(str(bundle["infer_wav"]) + ".midi")
        target = bundle["dir"] / "predictions" / "onsets_and_frames.mid"
        shutil.move(str(produced), target)
        notes, drums = _prediction_notes(target, bundle["duration"])
        _write_notes(target, notes)
        (bundle["dir"] / "onsets_and_frames_notes.json").write_text(json.dumps(notes) + "\n")
        timings[bundle["dir"].name] = {"notes": notes, "n_drum_notes": drums}
    timings["process_wall_s"] = wall
    timings["log"] = str(log_path)
    return timings


def _oaf_file_times(log_path: Path) -> dict[str, float]:
    """Seconds from 'Starting transcription' to 'Transcription written' for each file."""
    import re
    from datetime import datetime

    events = []
    pattern = re.compile(r"I\d+ (\d\d:\d\d:\d\d\.\d+).*(Starting transcription for|Transcription written to) (.*)")
    for line in log_path.read_text(errors="replace").splitlines():
        match = pattern.search(line)
        if not match:
            continue
        stamp = datetime.strptime(match.group(1), "%H:%M:%S.%f")
        events.append((stamp, match.group(2), match.group(3).strip()))
    pending = None
    found = {}
    for stamp, kind, rest in events:
        if kind.startswith("Starting"):
            pending = (rest.split()[0].rstrip("."), stamp)
        elif kind.startswith("Transcription") and pending is not None:
            path, started = pending
            found[Path(path).stem] = (stamp - started).total_seconds()
            pending = None
    return found


def run_mt3(bundles: list[dict]) -> dict:
    out_dir = OUT_ROOT / "_mt3_tmp"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    command = [
        "/tmp/mt3-312/bin/python",
        str(REPO_ROOT / "scripts" / "mt3_transcribe.py"),
        str(out_dir),
        *[str(bundle["infer_wav"]) for bundle in bundles],
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = "/tmp/mt3-src" + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    log_path = OUT_ROOT / "mt3_run.log"
    with log_path.open("w") as handle:
        proc = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=False, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"MT3 failed. See {log_path}")
    text = log_path.read_text()
    load_s = None
    for line in text.splitlines():
        if line.startswith("load_s"):
            load_s = float(line.split()[1])
    timings = {"load_s": load_s, "log": str(log_path)}
    for bundle in bundles:
        produced = out_dir / (bundle["infer_wav"].stem + ".mid")
        target = bundle["dir"] / "predictions" / "mt3.mid"
        notes, drums = _prediction_notes(produced, bundle["duration"])
        _write_notes(target, notes)
        (bundle["dir"] / "mt3_notes.json").write_text(json.dumps({"notes": notes, "n_drum_notes": drums}) + "\n")
        predict_s = None
        for line in text.splitlines():
            if line.startswith(bundle["infer_wav"].stem) and "predict_s" in line:
                predict_s = float(line.split("predict_s")[1].strip())
        timings[bundle["dir"].name] = {"notes": notes, "n_drum_notes": drums, "predict_s": predict_s}
    return timings


def _program_aware(reference, estimated) -> dict:
    import importlib.util

    path = REPO_ROOT / "scripts" / "score_mt3.py"
    spec = importlib.util.spec_from_file_location("score_mt3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.program_aware(reference, estimated)


def score_excerpt(bundle: dict, local: dict, oaf_notes: list[dict], mt3_payload: dict) -> list[dict]:
    reference = bundle["reference"]
    duration = bundle["duration"]
    ref_onsets = merge_onsets(reference_onsets(reference))
    rows = []

    def add_onset(method: str, times, inference_s: float, load_s: float) -> None:
        check_metric_category(method, "onset_detection")
        merged = merge_onsets(times)
        metrics = onset_metrics(ref_onsets, merged)
        row = {
            "excerpt_id": bundle["dir"].name,
            "corpus": "REAL RECORDING",
            "category": "onset_detection",
            "method": method,
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "n_reference": metrics["n_reference"],
            "n_estimated": metrics["n_estimated"],
            "mean_abs_onset_error_s": metrics["mean_abs_timing_error_s"],
            "inference_s": inference_s,
            "load_s": load_s,
        }
        row.update(_blank_note_fields())
        rows.append(row)

    def add_notes(method: str, notes: list[dict], inference_s: float, load_s: float, drums: int = 0, programs=None) -> None:
        check_metric_category(method, "note_transcription")
        metrics = note_metrics(reference, notes)
        row = {
            "excerpt_id": bundle["dir"].name,
            "corpus": "REAL RECORDING",
            "category": "note_transcription",
            "method": method,
            "precision": metrics["without_offsets"]["precision"],
            "recall": metrics["without_offsets"]["recall"],
            "f1": metrics["without_offsets"]["f1"],
            "precision_with_offsets": metrics["with_offsets"]["precision"],
            "recall_with_offsets": metrics["with_offsets"]["recall"],
            "f1_with_offsets": metrics["with_offsets"]["f1"],
            "n_reference": metrics["n_reference"],
            "n_estimated": metrics["n_estimated"],
            "mean_abs_onset_error_s": metrics["timing_on_onset_pitch_matches"]["mean_abs_onset_error_s"],
            "mean_abs_offset_error_s": metrics["timing_on_onset_pitch_matches"]["mean_abs_offset_error_s"],
            "inference_s": inference_s,
            "load_s": load_s,
            "n_drum_notes": drums if method == "mt3" else "",
            "program_aware_f1_without_offsets": "",
            "program_aware_f1_with_offsets": "",
            "programs_estimated": "" if not programs else " ".join(str(p) for p in programs),
        }
        if method == "mt3":
            aware = _program_aware(reference, notes)
            row["program_aware_f1_without_offsets"] = aware["without_offsets"]["f1"]
            row["program_aware_f1_with_offsets"] = aware["with_offsets"]["f1"]
            row["n_drum_notes"] = drums
        rows.append(row)

    add_onset("spectral_flux", local["flux_onsets"], local["flux_inference_s"], 0.0)
    add_onset(
        "basic_pitch_onsets",
        [note["start"] for note in local["basic_pitch_notes"]],
        local["basic_pitch_inference_s"],
        local["basic_pitch_load_s"],
    )
    add_notes("nmf_naive_decoder", local["nmf_notes"], local["nmf_inference_s"], 0.0)
    add_notes(
        "basic_pitch",
        local["basic_pitch_notes"],
        local["basic_pitch_inference_s"],
        local["basic_pitch_load_s"],
    )
    add_notes("onsets_and_frames", oaf_notes, "", "")
    mt3_notes = mt3_payload["notes"]
    programs = sorted({int(note.get("program", 0)) for note in mt3_notes})
    add_notes(
        "mt3",
        mt3_notes,
        mt3_payload.get("predict_s") or "",
        "",
        drums=int(mt3_payload["n_drum_notes"]),
        programs=programs,
    )
    return rows


def _fmt(value) -> str:
    if value == "" or value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def write_scores(rows: list[dict]) -> None:
    fieldnames = list(rows[0].keys())
    for excerpt_id in sorted({row["excerpt_id"] for row in rows}):
        subset = [row for row in rows if row["excerpt_id"] == excerpt_id]
        path = OUT_ROOT / excerpt_id / "scores.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in subset:
                writer.writerow({key: _fmt(row[key]) for key in fieldnames})
    combined = OUT_ROOT / "scores.csv"
    with combined.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _fmt(row[key]) for key in fieldnames})


def _match_sets(reference, estimated):
    import mir_eval
    from mir_demo.metrics import _note_arrays

    ref_i, ref_p = _note_arrays(reference)
    est_i, est_p = _note_arrays(estimated)
    if ref_p.size == 0 or est_p.size == 0:
        return set(), set()
    onset = mir_eval.transcription.match_notes(
        ref_i, ref_p, est_i, est_p, onset_tolerance=0.05, pitch_tolerance=50.0, offset_ratio=None
    )
    both = mir_eval.transcription.match_notes(
        ref_i,
        ref_p,
        est_i,
        est_p,
        onset_tolerance=0.05,
        pitch_tolerance=50.0,
        offset_ratio=0.2,
        offset_min_tolerance=0.05,
    )
    return {tuple(pair) for pair in onset}, {tuple(pair) for pair in both}


def _style():
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "figure.figsize": (13.33, 7.5), "savefig.dpi": 120})


def plot_excerpt(bundle: dict, notes_by_method: dict) -> None:
    _style()
    fig_dir = bundle["dir"] / "figures"
    fig_dir.mkdir(exist_ok=True)
    audio, sample_rate = sf.read(bundle["mono"], always_2d=False, dtype="float64")
    magnitude, freqs, times = magnitude_spectrogram(np.asarray(audio))
    fig, axis = plt.subplots()
    db = 20.0 * np.log10(np.maximum(magnitude, 1e-8))
    image = axis.pcolormesh(times, freqs, db, shading="auto", cmap="magma")
    axis.set_ylim(0, 4000)
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Frequency (Hz)")
    fig.colorbar(image, ax=axis, label="dB")
    axis.set_title(f"REAL RECORDING — {bundle['dir'].name} spectrogram")
    fig.tight_layout()
    fig.savefig(fig_dir / "spectrogram.png")
    plt.close(fig)

    reference = bundle["reference"]
    for method, notes in notes_by_method.items():
        onset_pairs, offset_pairs = _match_sets(reference, notes)
        fig, axes = plt.subplots(2, 1, sharex=True)
        _draw_classified(axes[0], reference, onset_pairs, offset_pairs, side="reference")
        _draw_classified(axes[1], notes, onset_pairs, offset_pairs, side="estimate")
        axes[0].set_title("Reference after sustain, clipped to the excerpt")
        axes[1].set_title(method)
        axes[1].set_xlabel("Time (s)")
        axes[0].set_xlim(0, bundle["duration"])
        fig.suptitle(f"REAL RECORDING — {bundle['dir'].name} — {method}")
        fig.tight_layout()
        fig.savefig(fig_dir / f"pianoroll_{method}.png")
        plt.close(fig)


def _draw_classified(axis, notes, onset_pairs, offset_pairs, side: str) -> None:
    if not notes:
        axis.text(0.5, 0.5, "No notes", transform=axis.transAxes, ha="center")
        return
    index_in_pair = 0 if side == "reference" else 1
    matched_onset = {pair[index_in_pair] for pair in onset_pairs}
    matched_offset = {pair[index_in_pair] for pair in offset_pairs}
    colors = {"ok": "#2e7d32", "offset": "#ef6c00", "miss_or_extra": "#c62828" if side == "reference" else "#1565c0"}
    pitches = []
    for index, note in enumerate(notes):
        pitches.append(int(note["pitch"]))
        if index in matched_offset:
            color = colors["ok"]
        elif index in matched_onset:
            color = colors["offset"]
        else:
            color = colors["miss_or_extra"]
        axis.add_patch(
            plt.Rectangle(
                (float(note["start"]), int(note["pitch"]) - 0.4),
                max(0.02, float(note["end"]) - float(note["start"])),
                0.8,
                facecolor=color,
                edgecolor="none",
                alpha=0.9,
            )
        )
    axis.set_ylim(min(pitches) - 2, max(pitches) + 2)
    axis.set_ylabel("MIDI pitch")


def plot_score_bars(rows: list[dict], excerpt_id: str) -> None:
    _style()
    fig_dir = OUT_ROOT / excerpt_id / "figures"
    onset = [row for row in rows if row["excerpt_id"] == excerpt_id and row["category"] == "onset_detection"]
    notes = [row for row in rows if row["excerpt_id"] == excerpt_id and row["category"] == "note_transcription"]
    fig, axis = plt.subplots()
    labels = [row["method"] for row in onset]
    values = [float(row["f1"]) for row in onset]
    axis.bar(labels, values, color="#1f4e79")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Onset F1")
    axis.set_title(f"REAL RECORDING — {excerpt_id} — onset detection only")
    fig.tight_layout()
    fig.savefig(fig_dir / "onset_f1.png")
    plt.close(fig)

    fig, axis = plt.subplots()
    x = np.arange(len(notes))
    width = 0.36
    without = [float(row["f1"]) for row in notes]
    with_off = [float(row["f1_with_offsets"]) for row in notes]
    axis.bar(x - width / 2, without, width, label="F1 without offsets", color="#1f4e79")
    axis.bar(x + width / 2, with_off, width, label="F1 with offsets", color="#c45c26")
    for index, row in enumerate(notes):
        if row["method"] == "mt3" and row["n_drum_notes"] != "":
            axis.annotate(
                f"{int(float(row['n_drum_notes']))} drums",
                (index, max(without[index], with_off[index])),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
            )
    axis.set_xticks(x, [row["method"] for row in notes], rotation=15)
    axis.set_ylim(0, 1.15)
    axis.set_ylabel("Note F1")
    axis.legend()
    axis.set_title(f"REAL RECORDING — {excerpt_id} — note transcription only")
    fig.tight_layout()
    fig.savefig(fig_dir / "note_f1.png")
    plt.close(fig)


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    bundles = [prepare(spec) for spec in EXCERPTS]
    session = None
    locals_by_id = {}
    for bundle in bundles:
        session, local = run_local(bundle, session)
        locals_by_id[bundle["dir"].name] = local
        print("local", bundle["dir"].name, "bp", round(local["basic_pitch_inference_s"], 3), "nmf", round(local["nmf_inference_s"], 3), flush=True)
    oaf = run_onsets_and_frames(bundles)
    mt3 = run_mt3(bundles)
    # Attach the one-time loads onto the first excerpt's rows and record them in JSON.
    (OUT_ROOT / "model_load.json").write_text(
        json.dumps(
            {
                "basic_pitch_load_s_first_excerpt_only": locals_by_id[bundles[0]["dir"].name]["basic_pitch_load_s"],
                "onsets_and_frames_process_wall_s": oaf["process_wall_s"],
                "onsets_and_frames_note": (
                    "The official script restores the checkpoint on every file. "
                    "process_wall_s is the whole process, including imports, for both excerpts."
                ),
                "mt3_load_s": mt3["load_s"],
                "mt3_note": "load_s is checkpoint restore after imports. predict_s is per excerpt.",
            },
            indent=2,
        )
        + "\n"
    )
    rows = []
    for bundle in bundles:
        name = bundle["dir"].name
        oaf_seconds = oaf["per_file_s"].get(bundle["infer_wav"].stem, "")
        excerpt_rows = score_excerpt(bundle, locals_by_id[name], oaf[name]["notes"], mt3[name])
        for row in excerpt_rows:
            if row["method"] == "onsets_and_frames":
                row["inference_s"] = oaf_seconds
                row["load_s"] = ""
        if name == bundles[0]["dir"].name:
            for row in excerpt_rows:
                if row["method"] in {"basic_pitch", "basic_pitch_onsets"}:
                    row["load_s"] = locals_by_id[name]["basic_pitch_load_s"]
        else:
            for row in excerpt_rows:
                if row["method"] in {"basic_pitch", "basic_pitch_onsets"}:
                    row["load_s"] = 0.0
        for row in excerpt_rows:
            if row["method"] == "mt3":
                row["load_s"] = mt3["load_s"] if name == bundles[0]["dir"].name else 0.0
        rows.extend(excerpt_rows)
        notes_by_method = {
            "nmf_naive_decoder": locals_by_id[name]["nmf_notes"],
            "basic_pitch": locals_by_id[name]["basic_pitch_notes"],
            "onsets_and_frames": oaf[name]["notes"],
            "mt3": mt3[name]["notes"],
        }
        plot_excerpt(bundle, notes_by_method)
        plot_score_bars(excerpt_rows, name)
        print(name, flush=True)
        for row in excerpt_rows:
            print(
                row["category"],
                row["method"],
                "P",
                row["precision"],
                "R",
                row["recall"],
                "F",
                row["f1"],
                "Foff",
                row["f1_with_offsets"],
                "drums",
                row["n_drum_notes"],
                flush=True,
            )
    write_scores(rows)
    print("wrote", OUT_ROOT, flush=True)


if __name__ == "__main__":
    main()
