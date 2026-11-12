"""Boundary rule and sustain handling for real-recording excerpts."""

import pretty_midi
import pytest

from mir_demo.real_audio import apply_sustain, crop_notes


def _midi_with(notes, controls):
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    for start, end, pitch in notes:
        instrument.notes.append(pretty_midi.Note(velocity=80, pitch=pitch, start=start, end=end))
    for time, value in controls:
        instrument.control_changes.append(pretty_midi.ControlChange(number=64, value=value, time=time))
    midi.instruments.append(instrument)
    return midi


def _ends(midi):
    return [(note.pitch, round(note.start, 6), round(note.end, 6)) for note in midi.instruments[0].notes]


def test_sustain_extends_a_note_until_the_pedal_lifts():
    midi = _midi_with([(0.0, 0.4, 60)], [(0.0, 100), (1.0, 0)])
    sustained = apply_sustain(midi)
    assert _ends(sustained) == [(60, 0.0, 1.0)]
    assert _ends(midi) == [(60, 0.0, 0.4)]


def test_sustain_stops_at_the_next_note_of_the_same_pitch():
    midi = _midi_with([(0.0, 0.4, 60), (1.0, 1.4, 60)], [(0.0, 127), (2.0, 0)])
    sustained = apply_sustain(midi)
    assert _ends(sustained) == [(60, 0.0, 1.0), (60, 1.0, 2.0)]


def test_a_different_pitch_does_not_cut_a_sustained_note():
    midi = _midi_with([(0.0, 0.2, 60), (0.5, 0.7, 64)], [(0.0, 80), (1.0, 10)])
    sustained = apply_sustain(midi)
    assert _ends(sustained) == [(60, 0.0, 1.0), (64, 0.5, 1.0)]


def test_crop_is_half_open_and_shifts_the_origin():
    notes = [
        {"start": 0.5, "end": 2.0, "pitch": 60, "program": 0},
        {"start": 1.0, "end": 3.5, "pitch": 64, "program": 0},
        {"start": 2.0, "end": 2.4, "pitch": 67, "program": 0},
    ]
    cropped = crop_notes(notes, t0=1.0, t1=3.0)
    assert [(note["pitch"], note["start"], note["end"]) for note in cropped] == [
        (64, 0.0, 2.0),
        (67, 1.0, 1.4),
    ]


def test_crop_excludes_a_note_that_only_overlaps_from_before_t0():
    notes = [{"start": 0.0, "end": 5.0, "pitch": 60, "program": 0}]
    assert crop_notes(notes, t0=1.0, t1=3.0) == []


def test_crop_audio_uses_the_same_half_open_sample_grid():
    import numpy as np

    from mir_demo.real_audio import crop_audio

    audio = np.arange(10)
    cropped, t0, t1 = crop_audio(audio, sample_rate=10, t0=0.2, t1=0.5)
    assert list(cropped) == [2, 3, 4]
    assert t0 == pytest.approx(0.2)
    assert t1 == pytest.approx(0.5)


def test_spectral_flux_cannot_be_scored_as_notes():
    from mir_demo.real_audio import check_metric_category

    check_metric_category("spectral_flux", "onset_detection")
    with pytest.raises(ValueError, match="onset detector"):
        check_metric_category("spectral_flux", "note_transcription")


def test_sustain_then_crop_uses_the_extended_offset():
    midi = _midi_with([(1.2, 1.5, 72)], [(1.0, 100), (2.5, 0)])
    sustained = apply_sustain(midi)
    notes = [
        {
            "start": note.start,
            "end": note.end,
            "pitch": note.pitch,
            "program": 0,
        }
        for note in sustained.instruments[0].notes
    ]
    cropped = crop_notes(notes, t0=1.0, t1=2.0)
    assert len(cropped) == 1
    assert cropped[0]["start"] == pytest.approx(0.2)
    assert cropped[0]["end"] == pytest.approx(1.0)
