"""Onset merging and monophonic segmentation do not use reference notes."""

import inspect

import numpy as np

from mir_demo.comparisons import merge_onsets, note_start_times, segment_monophonic_notes


def test_merge_collapses_a_chord_cluster_but_not_the_next_note():
    merged = merge_onsets([0.00, 0.012, 0.028, 0.50])
    assert merged.shape == (2,)
    assert abs(merged[0] - np.median([0.00, 0.012, 0.028])) < 1e-12
    assert abs(merged[1] - 0.50) < 1e-12


def test_merge_does_not_chain_past_the_window_from_the_cluster_start():
    # 0.04 is 40 ms after the cluster start, outside the 30 ms window,
    # even though it is 20 ms after the previous time.
    merged = merge_onsets([0.00, 0.02, 0.04])
    assert merged.shape == (2,)
    assert abs(merged[0] - 0.01) < 1e-12
    assert abs(merged[1] - 0.04) < 1e-12


def test_merge_empty_and_identical_reference_starts():
    assert merge_onsets([]) .size == 0
    notes = [
        {"start": 1.0, "end": 2.0, "pitch": 60},
        {"start": 1.0, "end": 2.0, "pitch": 64},
        {"start": 1.005, "end": 2.0, "pitch": 67},
        {"start": 1.5, "end": 2.0, "pitch": 72},
    ]
    merged = merge_onsets(note_start_times(notes))
    assert merged.shape == (2,)
    assert abs(merged[0] - np.median([1.0, 1.0, 1.005])) < 1e-12
    assert abs(merged[1] - 1.5) < 1e-12


def test_segment_one_note_ends_at_unvoicing_and_rounds_440_hz():
    frames = np.arange(0.0, 1.0, 0.01)
    f0 = np.zeros_like(frames)
    voiced = np.zeros(frames.shape, dtype=bool)
    f0[(frames >= 0.0) & (frames < 0.40)] = 440.0
    voiced[(frames >= 0.0) & (frames < 0.40)] = True
    notes = segment_monophonic_notes([0.0], frames, f0, voiced, audio_duration_s=1.0)
    assert len(notes) == 1
    assert notes[0]["pitch"] == 69
    assert notes[0]["start"] == 0.0
    assert abs(notes[0]["end"] - 0.40) < 1e-9


def test_segment_ends_at_the_next_onset_and_drops_a_short_fragment():
    frames = np.arange(0.0, 1.0, 0.01)
    f0 = np.full(frames.shape, 440.0)
    voiced = np.ones(frames.shape, dtype=bool)
    # Second onset is only 20 ms later, under the 50 ms minimum.
    notes = segment_monophonic_notes([0.0, 0.02, 0.50], frames, f0, voiced, audio_duration_s=1.0)
    assert [note["start"] for note in notes] == [0.02, 0.50]
    assert abs(notes[0]["end"] - 0.50) < 1e-9
    assert abs(notes[1]["end"] - 1.0) < 1e-9
    assert all(note["pitch"] == 69 for note in notes)


def test_segment_ends_on_a_pitch_change_without_reading_a_reference():
    frames = np.arange(0.0, 1.0, 0.01)
    f0 = np.full(frames.shape, 440.0)
    f0[frames >= 0.30] = 493.883  # B4, MIDI 71
    voiced = np.ones(frames.shape, dtype=bool)
    signature = inspect.signature(segment_monophonic_notes)
    assert "reference" not in signature.parameters
    notes = segment_monophonic_notes([0.0], frames, f0, voiced, audio_duration_s=1.0)
    assert len(notes) == 1
    assert notes[0]["pitch"] == 69
    assert abs(notes[0]["end"] - 0.30) < 1e-9
