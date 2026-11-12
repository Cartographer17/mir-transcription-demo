"""MT3 scoring keeps drum hits out of the pitched-note F1."""

import importlib.util
from pathlib import Path

import pretty_midi

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("score_mt3", ROOT / "scripts" / "score_mt3.py")
score_mt3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score_mt3)


def test_drum_hits_are_counted_and_not_returned_as_pitched_notes(tmp_path: Path):
    midi = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=0, is_drum=False)
    piano.notes.append(pretty_midi.Note(velocity=80, pitch=60, start=0.0, end=0.4))
    drums = pretty_midi.Instrument(program=0, is_drum=True)
    drums.notes.append(pretty_midi.Note(velocity=80, pitch=36, start=0.1, end=0.2))
    midi.instruments.extend([piano, drums])
    path = tmp_path / "mix.mid"
    midi.write(str(path))
    notes, n_drums = score_mt3.notes_from_midi(path)
    assert n_drums == 1
    assert len(notes) == 1
    assert notes[0]["pitch"] == 60
    assert notes[0]["program"] == 0


def test_program_aware_rejects_a_right_pitch_on_the_wrong_program():
    reference = [{"start": 0.0, "end": 0.5, "pitch": 69, "program": 73}]
    estimated = [{"start": 0.0, "end": 0.5, "pitch": 69, "program": 66}]
    aware = score_mt3.program_aware(reference, estimated)
    assert aware["without_offsets"]["f1"] == 0.0
    agnostic = score_mt3.note_metrics(reference, estimated)
    assert agnostic["without_offsets"]["f1"] == 1.0


def test_octave_heuristic_counts_a_twelve_semitone_miss():
    reference = [{"start": 0.0, "end": 0.5, "pitch": 60, "program": 0}]
    estimated = [{"start": 0.01, "end": 0.5, "pitch": 72, "program": 0}]
    assert score_mt3.octave_errors(reference, estimated) == 1
    assert score_mt3.octave_errors(reference, reference) == 0
