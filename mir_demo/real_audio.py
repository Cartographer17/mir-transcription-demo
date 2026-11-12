"""Crop real recordings and their aligned MIDI to one shared interval.

Sustain is applied first, on the whole performance, using the same rule as
``note_seq.sequences_lib.apply_sustain_control_changes``: control 64 at 64 or
above holds a note until the pedal lifts or the next note of the same pitch
on the same instrument, whichever comes first. The crop is applied after that.

Boundary rule, half-open interval ``[t0, t1)``:

- a note whose onset is before ``t0`` is excluded, even if it is still sounding
- a note whose onset is exactly ``t1`` is excluded
- a note whose onset is inside the interval is kept
- its offset is clipped to ``t1``
- times in the result are shifted so ``t0`` is 0

Predictions are passed through the same two steps. A file with no sustain
events is unchanged by the pedal step.
"""

from __future__ import annotations

import copy
from collections import defaultdict

import pretty_midi

_SUSTAIN_ON = 0
_SUSTAIN_OFF = 1
_NOTE_ON = 2
_NOTE_OFF = 3
_SUSTAIN_CONTROL = 64


def apply_sustain(midi: pretty_midi.PrettyMIDI, sustain_control_number: int = _SUSTAIN_CONTROL) -> pretty_midi.PrettyMIDI:
    """Return a copy whose note offsets include the sustain pedal.

    Drum notes are not modified. This follows the event order in
    Magenta's ``note_seq`` implementation: sustain on, sustain off, note on,
    note off.
    """
    midi = copy.deepcopy(midi)
    events: list[tuple[float, int, object]] = []
    for instrument_index, instrument in enumerate(midi.instruments):
        if instrument.is_drum:
            continue
        for note in instrument.notes:
            events.append((float(note.start), _NOTE_ON, (instrument_index, note)))
            events.append((float(note.end), _NOTE_OFF, (instrument_index, note)))
        for control in instrument.control_changes:
            if control.number != sustain_control_number:
                continue
            value = int(control.value)
            if value >= 64:
                events.append((float(control.time), _SUSTAIN_ON, instrument_index))
            else:
                events.append((float(control.time), _SUSTAIN_OFF, instrument_index))
    events.sort(key=lambda item: (item[0], item[1]))

    active: dict[int, list] = defaultdict(list)
    pedal_down: dict[int, bool] = defaultdict(lambda: False)
    last_time = 0.0
    for time, event_type, payload in events:
        last_time = float(time)
        if event_type == _SUSTAIN_ON:
            pedal_down[int(payload)] = True
        elif event_type == _SUSTAIN_OFF:
            instrument_index = int(payload)
            pedal_down[instrument_index] = False
            kept = []
            for note in active[instrument_index]:
                if float(note.end) < time:
                    note.end = time
                else:
                    kept.append(note)
            active[instrument_index] = kept
        elif event_type == _NOTE_ON:
            instrument_index, note = payload
            if pedal_down[instrument_index]:
                kept = []
                for active_note in active[instrument_index]:
                    if int(active_note.pitch) == int(note.pitch):
                        active_note.end = time
                        if float(active_note.start) == float(active_note.end):
                            midi.instruments[instrument_index].notes.remove(active_note)
                    else:
                        kept.append(active_note)
                active[instrument_index] = kept
            active[instrument_index].append(note)
        elif event_type == _NOTE_OFF:
            instrument_index, note = payload
            if pedal_down[instrument_index]:
                continue
            if note in active[instrument_index]:
                active[instrument_index].remove(note)
    for notes in active.values():
        for note in notes:
            note.end = last_time
    for instrument in midi.instruments:
        instrument.notes = [note for note in instrument.notes if float(note.end) > float(note.start)]
    return midi


def notes_from_pretty_midi(midi: pretty_midi.PrettyMIDI) -> tuple[list[dict], int]:
    """Pitched notes, plus a count of drum events."""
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
                    "velocity": int(note.velocity),
                }
            )
    notes.sort(key=lambda note: (note["start"], note["pitch"], note["program"]))
    return notes, drums


def crop_notes(notes: list[dict], t0: float, t1: float) -> list[dict]:
    """Apply the half-open boundary rule and shift time so ``t0`` is 0."""
    if t1 <= t0:
        raise ValueError(f"Crop interval must be positive, got [{t0}, {t1}).")
    cropped = []
    for note in notes:
        start = float(note["start"])
        end = float(note["end"])
        if start < t0 or start >= t1:
            continue
        end = min(end, t1)
        if end <= start:
            continue
        copied = dict(note)
        copied["start"] = start - t0
        copied["end"] = end - t0
        cropped.append(copied)
    cropped.sort(key=lambda note: (note["start"], note["pitch"], note.get("program", 0)))
    return cropped


def notes_to_pretty_midi(notes: list[dict], program: int | None = None) -> pretty_midi.PrettyMIDI:
    """Write notes. A missing program uses each note's own program, default 0."""
    midi = pretty_midi.PrettyMIDI()
    by_program: dict[int, pretty_midi.Instrument] = {}
    for note in notes:
        if program is None:
            chosen = int(note["program"]) if "program" in note else 0
        else:
            chosen = int(program)
        instrument = by_program.get(chosen)
        if instrument is None:
            instrument = pretty_midi.Instrument(program=chosen, is_drum=False)
            by_program[chosen] = instrument
            midi.instruments.append(instrument)
        instrument.notes.append(
            pretty_midi.Note(
                velocity=int(note.get("velocity", 80)),
                pitch=int(note["pitch"]),
                start=float(note["start"]),
                end=float(note["end"]),
            )
        )
    return midi


def crop_audio(audio, sample_rate: int, t0: float, t1: float):
    """Half-open crop on the sample grid. Returns samples and the actual times."""
    import numpy as np

    if t1 <= t0:
        raise ValueError(f"Crop interval must be positive, got [{t0}, {t1}).")
    start = int(np.round(float(t0) * sample_rate))
    end = int(np.round(float(t1) * sample_rate))
    start = max(0, start)
    end = min(int(len(audio)), max(start, end))
    return audio[start:end], start / float(sample_rate), end / float(sample_rate)


# Spectral flux estimates attack times. It is not given a note F1.
ONSET_METHODS = frozenset({"spectral_flux", "basic_pitch_onsets"})
NOTE_METHODS = frozenset({"nmf_naive_decoder", "basic_pitch", "onsets_and_frames", "mt3"})


def check_metric_category(method: str, category: str) -> None:
    """Refuse a score that mixes an onset detector into note transcription."""
    if category not in {"onset_detection", "note_transcription"}:
        raise ValueError(f"Unknown evaluation category: {category}")
    if method == "spectral_flux" and category != "onset_detection":
        raise ValueError("Spectral flux is an onset detector and has no note F1.")
    if method == "nmf_naive_decoder" and category != "note_transcription":
        raise ValueError("The naive NMF decoder is scored as notes, not as an onset detector.")
    if method == "onsets_and_frames" and category != "note_transcription":
        raise ValueError("Onsets and Frames is scored here as piano note transcription.")
    if method == "basic_pitch_onsets" and category != "onset_detection":
        raise ValueError("Basic Pitch note starts, when used as onsets, are an onset score.")
    if category == "note_transcription" and method not in NOTE_METHODS:
        raise ValueError(f"{method} is not a note-transcription method in this evaluation.")
    if category == "onset_detection" and method not in ONSET_METHODS:
        raise ValueError(f"{method} is not an onset method in this evaluation.")
