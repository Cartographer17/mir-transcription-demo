"""Reference note lists for the controlled corpus.

Times are seconds. Pitches are MIDI note numbers. Velocity is 1–127.
Programs are General MIDI. Notes inside one instrument must not overlap in
the monophonic examples. Overlaps in polyphonic examples are intentional.
"""

from mir_demo.constants import INSTRUMENT_NAMES


def _scale_notes():
    pitches = [60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62, 60]
    notes = []
    for i, pitch in enumerate(pitches):
        start = i * 0.5
        notes.append((pitch, start, start + 0.5, 90))
    return notes


def _melody_rests():
    # (pitch, start, end, velocity). Gaps are rests.
    return [
        (64, 0.0, 0.5, 90),
        (67, 1.0, 2.0, 90),
        (65, 2.0, 2.25, 84),
        (64, 2.25, 2.5, 84),
        (62, 2.5, 3.5, 88),
        (60, 4.0, 5.0, 90),
    ]


def _leaps():
    pitches = [57, 76, 60, 69, 53, 74, 59, 67]
    return [(pitch, i * 0.5, i * 0.5 + 0.5, 92) for i, pitch in enumerate(pitches)]


def _block_chords():
    chords = [
        (0.0, 1.0, (60, 64, 67)),
        (1.0, 2.0, (65, 69, 72)),
        (2.0, 3.0, (67, 71, 74)),
        (3.0, 4.0, (60, 64, 67)),
    ]
    notes = []
    for start, end, pitches in chords:
        for pitch in pitches:
            notes.append((pitch, start, end, 80))
    return notes


def _two_voices():
    lower = [(48, 0.0, 1.0), (52, 1.0, 2.0), (53, 2.0, 3.0), (55, 3.0, 4.0), (48, 4.0, 5.0)]
    upper = [64, 67, 65, 69, 67, 71, 69, 67, 64, 62]
    notes = [(pitch, start, end, 78) for pitch, start, end in lower]
    for i, pitch in enumerate(upper):
        start = i * 0.5
        notes.append((pitch, start, start + 0.5, 88))
    return notes


def _staggered():
    return [
        (60, 0.0, 2.0, 84),
        (64, 0.5, 2.0, 84),
        (67, 1.0, 2.0, 84),
        (65, 2.0, 4.0, 84),
        (69, 2.5, 4.0, 84),
        (72, 3.0, 4.0, 84),
    ]


def _piano_melody_over_bass():
    return [
        (64, 0.0, 0.5, 90),
        (67, 0.5, 1.0, 90),
        (69, 1.0, 1.5, 90),
        (67, 1.5, 2.0, 88),
        (65, 2.0, 2.5, 88),
        (64, 2.5, 3.0, 88),
        (62, 3.0, 3.5, 86),
        (60, 3.5, 4.0, 90),
    ]


def _bass_roots():
    return [
        (36, 0.0, 1.0, 96),
        (41, 1.0, 2.0, 96),
        (43, 2.0, 3.0, 96),
        (36, 3.0, 4.0, 96),
    ]


def _flute_melody():
    pitches = [67, 69, 67, 64, 69, 72, 69, 65, 71, 74, 71, 67, 64, 67, 64, 60]
    return [(pitch, i * 0.5, i * 0.5 + 0.5, 96) for i, pitch in enumerate(pitches)]


def _piano_chords_under_flute():
    chords = [
        (0.0, 2.0, (60, 64, 67)),
        (2.0, 4.0, (53, 57, 60)),
        (4.0, 6.0, (55, 59, 62)),
        (6.0, 8.0, (48, 52, 55)),
    ]
    notes = []
    for start, end, pitches in chords:
        for pitch in pitches:
            notes.append((pitch, start, end, 70))
    return notes


def _track(program, notes):
    return {
        "program": program,
        "name": INSTRUMENT_NAMES[program],
        "notes": [
            {"pitch": int(p), "start": float(s), "end": float(e), "velocity": int(v)}
            for p, s, e, v in notes
        ],
    }


CLEAN_EXAMPLES = [
    {
        "id": "A1_scale_piano",
        "condition": "A",
        "polyphony": "monophonic",
        "description": (
            "C major scale up and down from C4 to C5, quarter notes at 120 bpm, "
            "one piano voice, no rests between notes."
        ),
        "tracks": [_track(0, _scale_notes())],
    },
    {
        "id": "A2_melody_rests",
        "condition": "A",
        "polyphony": "monophonic",
        "description": (
            "Short piano melody with a quarter-note rest and a half-note rest, "
            "plus two eighth notes. One voice."
        ),
        "tracks": [_track(0, _melody_rests())],
    },
    {
        "id": "A3_leaps",
        "condition": "A",
        "polyphony": "monophonic",
        "description": (
            "Piano quarter notes with leaps between F3 and E5, still one note at a time."
        ),
        "tracks": [_track(0, _leaps())],
    },
    {
        "id": "B1_block_chords",
        "condition": "B",
        "polyphony": "polyphonic_piano",
        "description": (
            "Piano block triads, half notes: C major, F major, G major, C major."
        ),
        "tracks": [_track(0, _block_chords())],
    },
    {
        "id": "B2_two_voices",
        "condition": "B",
        "polyphony": "polyphonic_piano",
        "description": (
            "Two piano voices: a slower lower line and a quarter-note upper line, overlapping."
        ),
        "tracks": [_track(0, _two_voices())],
    },
    {
        "id": "B3_staggered_chord",
        "condition": "B",
        "polyphony": "polyphonic_piano",
        "description": (
            "Two piano triads assembled one note at a time so onsets are staggered "
            "while pitches overlap."
        ),
        "tracks": [_track(0, _staggered())],
    },
    {
        "id": "C1_piano_bass",
        "condition": "C",
        "polyphony": "multi_instrument",
        "description": (
            "Acoustic bass on the roots and a monophonic piano melody above it."
        ),
        "tracks": [
            _track(32, _bass_roots()),
            _track(0, _piano_melody_over_bass()),
        ],
    },
    {
        "id": "C2_flute_piano",
        "condition": "C",
        "polyphony": "multi_instrument",
        "description": (
            "Flute quarter-note melody over sustained piano triads."
        ),
        "tracks": [
            _track(0, _piano_chords_under_flute()),
            _track(73, _flute_melody()),
        ],
    },
]


def iter_notes(example):
    """Yield note dicts with program and instrument name attached."""
    for track in example["tracks"]:
        for note in track["notes"]:
            yield {
                **note,
                "program": track["program"],
                "instrument": track["name"],
            }


def assert_monophonic(example):
    if example["polyphony"] != "monophonic":
        return
    notes = sorted(iter_notes(example), key=lambda n: (n["start"], n["pitch"]))
    for left, right in zip(notes, notes[1:]):
        if right["start"] < left["end"] - 1e-9:
            raise ValueError(
                f"{example['id']} is labeled monophonic but "
                f"MIDI {left['pitch']} [{left['start']}, {left['end']}) overlaps "
                f"MIDI {right['pitch']} at {right['start']}"
            )
