#!/usr/bin/env python3
"""Score MT3 MIDI written by the isolated official run. Does not rerun the model."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pretty_midi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mir_demo.constants import REPO_ROOT
from mir_demo.hardware import hardware_dict
from mir_demo.metrics import note_metrics
from mir_demo.synthesis import load_manifest

# predict_s printed by /tmp/mt3_infer_one.py on 2026-11-12. load_s is checkpoint
# restore after imports, not the whole process start.
PREDICT_S = {
    "A1_scale_piano__snr00db": 5.12,
    "A1_scale_piano__snr10db": 3.15,
    "A1_scale_piano__snr20db": 1.76,
    "A1_scale_piano": 1.33,
    "A2_melody_rests": 2.90,
    "A3_leaps": 1.04,
    "B1_block_chords__snr00db": 1.77,
    "B1_block_chords__snr10db": 3.11,
    "B1_block_chords__snr20db": 1.62,
    "B1_block_chords": 1.09,
    "B2_two_voices": 1.20,
    "B3_staggered_chord": 1.17,
    "C1_piano_bass__snr00db": 2.31,
    "C1_piano_bass__snr10db": 3.10,
    "C1_piano_bass__snr20db": 3.09,
    "C1_piano_bass": 1.83,
    "C2_flute_piano": 3.15,
}
LOAD_S = 0.863


def notes_from_midi(path: Path) -> tuple[list[dict], int]:
    """Pitched notes, and the count of drum hits.

    Drum hits are not scored as piano notes. The count is kept so a file
    full of extra drums is not described as a perfect transcription.
    """
    midi = pretty_midi.PrettyMIDI(str(path))
    notes = []
    drums = 0
    for instrument in midi.instruments:
        if instrument.is_drum:
            drums += len(instrument.notes)
            continue
        for note in instrument.notes:
            notes.append(
                {
                    "start": float(note.start),
                    "end": float(note.end),
                    "pitch": int(note.pitch),
                    "program": int(instrument.program),
                }
            )
    return notes, drums


def _match_count(reference, estimated, offset_ratio):
    import mir_eval
    from mir_demo.metrics import _note_arrays

    if not reference or not estimated:
        return 0
    ref_i, ref_p = _note_arrays(reference)
    est_i, est_p = _note_arrays(estimated)
    if ref_p.size == 0 or est_p.size == 0:
        return 0
    return len(
        mir_eval.transcription.match_notes(
            ref_i,
            ref_p,
            est_i,
            est_p,
            onset_tolerance=0.05,
            pitch_tolerance=50.0,
            offset_ratio=offset_ratio,
        )
    )


def program_aware(reference, estimated) -> dict:
    """Micro-average note matches inside each General MIDI program."""
    programs = {int(note["program"]) for note in reference} | {int(note["program"]) for note in estimated}
    rows = {}
    for offset_name, offset_ratio in (("without_offsets", None), ("with_offsets", 0.2)):
        matched = 0
        n_ref = 0
        n_est = 0
        for program in programs:
            ref_p = [note for note in reference if int(note["program"]) == program]
            est_p = [note for note in estimated if int(note["program"]) == program]
            n_ref += len(ref_p)
            n_est += len(est_p)
            matched += _match_count(ref_p, est_p, offset_ratio)
        precision = matched / n_est if n_est else 0.0
        recall = matched / n_ref if n_ref else 0.0
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        rows[offset_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "n_matched": matched,
            "n_reference": n_ref,
            "n_estimated": n_est,
        }
    return rows


def octave_errors(reference, estimated) -> int:
    """Estimates within 50 ms of a reference onset and 12 or 24 semitones away."""
    count = 0
    for estimate in estimated:
        for ref in reference:
            if abs(estimate["start"] - ref["start"]) <= 0.05 and abs(estimate["pitch"] - ref["pitch"]) in (12, 24):
                count += 1
                break
    return count


def main() -> None:
    manifest = load_manifest()
    midi_dir = REPO_ROOT / "outputs" / "metrics" / "neural_models" / "mt3" / "midi"
    rows = []
    for example in manifest["examples"]:
        midi_path = midi_dir / f"{example['id']}.mid"
        estimated, n_drums = notes_from_midi(midi_path)
        reference = example["notes"]
        agnostic = note_metrics(reference, estimated)
        aware = program_aware(reference, estimated)
        rows.append(
            {
                "example_id": example["id"],
                "condition": example["condition"],
                "polyphony": example["polyphony"],
                "snr": "clean" if example.get("noise_snr_db_target") is None else f"{int(example['noise_snr_db_target'])} dB",
                "agnostic": agnostic,
                "program_aware": aware,
                "n_octave_heuristic": octave_errors(reference, estimated),
                "programs_estimated": sorted({note["program"] for note in estimated}),
                "predict_s": PREDICT_S[example["id"]],
                "n_estimated": len(estimated),
                "n_drum_notes": n_drums,
            }
        )
    payload = {
        "label": "NEW / not yet independently reviewed",
        "model": "MT3",
        "implementation": "magenta/mt3 commit 7ecf19d75f5d5863ef46c5b47aceba0ab3bcbff9",
        "not_onsets_and_frames": True,
        "checkpoint": {
            "name": "mt3",
            "source": "https://storage.googleapis.com/mt3/checkpoints/mt3/",
            "files": 295,
            "bytes": 171589452,
            "checkpoint_index_sha256": "1a5ef8eddadfb4065840ed8e9c167b3856bd0a31218214b51fc69ea7593678b5",
        },
        "environment": {
            "isolated_venv": "/tmp/mt3-312",
            "python": "3.12.3",
            "jax": "0.12.0.1",
            "tensorflow": "2.21.0",
            "note_seq": "0.0.5",
            "t5x_package_version": "0.0.0",
            "t5x_git_commit_from_install_log": "2045b332cf19887885a74ef1bd6b2adb2a7ca634",
            "device": "CpuDevice",
            "audio_sample_rate_hz": 16000,
            "model_load_s": LOAD_S,
        },
        "hardware": hardware_dict(),
        "scoring": {
            "agnostic": "mir_eval.transcription, all notes, programs ignored",
            "program_aware": "Same tolerances, micro-averaged inside each General MIDI program",
            "tolerances": "onset 50 ms, pitch 50 cents, offsets max(0.2 * duration, 50 ms) when required",
        },
        "rows": rows,
    }
    out = REPO_ROOT / "outputs" / "metrics" / "neural_models" / "mt3" / "scores.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    csv_path = out.with_suffix(".csv")
    with csv_path.open("w", newline="") as handle:
        fields = [
            "example_id",
            "polyphony",
            "snr",
            "f1_without_offsets",
            "f1_with_offsets",
            "mean_abs_onset_error_s",
            "mean_abs_offset_error_s",
            "n_reference",
            "n_estimated",
            "program_aware_f1_without_offsets",
            "program_aware_f1_with_offsets",
            "n_octave_heuristic",
            "n_drum_notes",
            "programs_estimated",
            "predict_s",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            timing = row["agnostic"]["timing_on_onset_pitch_matches"]
            writer.writerow(
                {
                    "example_id": row["example_id"],
                    "polyphony": row["polyphony"],
                    "snr": row["snr"],
                    "f1_without_offsets": row["agnostic"]["without_offsets"]["f1"],
                    "f1_with_offsets": row["agnostic"]["with_offsets"]["f1"],
                    "mean_abs_onset_error_s": timing.get("mean_abs_onset_error_s"),
                    "mean_abs_offset_error_s": timing.get("mean_abs_offset_error_s"),
                    "n_reference": row["agnostic"]["n_reference"],
                    "n_estimated": row["agnostic"]["n_estimated"],
                    "program_aware_f1_without_offsets": row["program_aware"]["without_offsets"]["f1"],
                    "program_aware_f1_with_offsets": row["program_aware"]["with_offsets"]["f1"],
                    "n_octave_heuristic": row["n_octave_heuristic"],
                    "n_drum_notes": row["n_drum_notes"],
                    "programs_estimated": " ".join(str(p) for p in row["programs_estimated"]),
                    "predict_s": row["predict_s"],
                }
            )
    print("wrote", csv_path)


if __name__ == "__main__":
    main()
