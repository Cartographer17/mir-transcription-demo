#!/usr/bin/env python3
"""Score Onsets and Frames MIDI from the official MAESTRO checkpoint.

Does not rerun the model. Times below were read from the one process log
on 2026-11-12. start_to_written_s includes a TensorFlow checkpoint restore
on every clip, because the official script calls estimator.predict per file.
restore_to_written_s starts at the log line "Restoring parameters".
"""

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

OUT = REPO_ROOT / "outputs" / "metrics" / "neural_models" / "onsets_and_frames"
PROCESS_WALL_S = 20.922
# example_id -> (start_to_written_s, restore_to_written_s)
TIMING = {
    "A1_scale_piano": (2.147, 0.650),
    "A1_scale_piano__snr20db": (1.426, 0.482),
    "A1_scale_piano__snr10db": (1.571, 0.622),
    "A1_scale_piano__snr00db": (1.665, 0.487),
    "A2_melody_rests": (1.356, 0.458),
    "A3_leaps": (1.316, 0.425),
    "B1_block_chords": (1.296, 0.422),
    "B1_block_chords__snr20db": (1.289, 0.418),
    "B1_block_chords__snr10db": (1.509, 0.404),
    "B1_block_chords__snr00db": (1.280, 0.414),
    "B2_two_voices": (1.289, 0.424),
    "B3_staggered_chord": (1.262, 0.409),
}


def notes_from_midi(path: Path) -> tuple[list[dict], int]:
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


def main() -> None:
    manifest = load_manifest()
    rows = []
    for example in manifest["examples"]:
        if example["id"] not in TIMING:
            continue
        midi_path = OUT / "midi" / f"{example['id']}.mid"
        estimated, n_drums = notes_from_midi(midi_path)
        metrics = note_metrics(example["notes"], estimated)
        start_to_written, restore_to_written = TIMING[example["id"]]
        rows.append(
            {
                "example_id": example["id"],
                "polyphony": example["polyphony"],
                "snr": "clean" if example.get("noise_snr_db_target") is None else f"{int(example['noise_snr_db_target'])} dB",
                "f1_without_offsets": metrics["without_offsets"]["f1"],
                "f1_with_offsets": metrics["with_offsets"]["f1"],
                "precision_without_offsets": metrics["without_offsets"]["precision"],
                "recall_without_offsets": metrics["without_offsets"]["recall"],
                "mean_abs_onset_error_s": metrics["timing_on_onset_pitch_matches"]["mean_abs_onset_error_s"],
                "mean_abs_offset_error_s": metrics["timing_on_onset_pitch_matches"]["mean_abs_offset_error_s"],
                "n_reference": metrics["n_reference"],
                "n_estimated": metrics["n_estimated"],
                "n_drum_notes": n_drums,
                "start_to_written_s": start_to_written,
                "restore_to_written_s": restore_to_written,
            }
        )
    startup_before_first_file_s = PROCESS_WALL_S - sum(item[0] for item in TIMING.values())
    payload = {
        "label": "NEW / not yet independently reviewed",
        "model": "Onsets and Frames",
        "implementation": "magenta 2.1.4 onsets_frames_transcription_transcribe, config onsets_frames",
        "checkpoint_url": "https://storage.googleapis.com/magentadata/models/onsets_frames_transcription/maestro_checkpoint.zip",
        "checkpoint_zip_sha256": "336c6e442328b387851afca54e0b1145bbe55041021464b7881d3e0b1e61d030",
        "checkpoint_index_sha256": "613f3971f8b184184827e3c5a2fb65e541da9af71197a88cc08c7c2f74aab61c",
        "python": "3.8.20",
        "not_a_laptop_live_model": True,
        "clips": "piano examples A and B only, including the A1 and B1 noise copies. C was not run.",
        "process_wall_s": PROCESS_WALL_S,
        "startup_before_first_file_log_s": round(startup_before_first_file_s, 3),
        "timing_note": (
            "start_to_written_s is one clip inside the official script, including that "
            "clip's checkpoint restore. restore_to_written_s starts at the restore log line. "
            "startup_before_first_file_log_s is process wall time minus the sum of "
            "start_to_written_s. It is imports and graph construction, not a second model."
        ),
        "hardware": hardware_dict(),
        "rows": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scores.json").write_text(json.dumps(payload, indent=2) + "\n")
    fieldnames = list(rows[0].keys())
    with (OUT / "scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", OUT)
    for row in rows:
        print(
            row["example_id"],
            f"{row['f1_without_offsets']:.3f}",
            f"{row['f1_with_offsets']:.3f}",
            "n",
            row["n_estimated"],
            "onset",
            row["mean_abs_onset_error_s"],
        )


if __name__ == "__main__":
    main()
