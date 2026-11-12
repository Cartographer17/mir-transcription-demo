"""Task-scoped evaluation.

Pitch, onset detection, and note transcription are different tasks. This
module never returns one accuracy that mixes them. Numbers come from
``mir_eval`` 0.8.2 except the cents-error summary, which is the absolute
value of ``1200 * log2(f_est / f_ref)`` on frames where both sides are voiced.
"""

from __future__ import annotations

import numpy as np
import pretty_midi

from mir_demo.constants import (
    CENT_TOLERANCE,
    NOTE_OFFSET_MIN_TOLERANCE_S,
    NOTE_OFFSET_RATIO,
    NOTE_ONSET_TOLERANCE_S,
    NOTE_PITCH_TOLERANCE_CENTS,
    ONSET_TOLERANCE_S,
)


def _finite(value):
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return value


def reference_onsets(notes: list[dict]) -> np.ndarray:
    """Unique MIDI start times. A chord that starts together is one onset."""
    if not notes:
        return np.zeros(0, dtype=np.float64)
    return np.array(sorted({round(float(note["start"]), 6) for note in notes}), dtype=np.float64)


def notes_to_f0(notes: list[dict], times: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Sample note events onto a frame grid.

    A frame with exactly one active note is voiced at that pitch. A frame
    with none is unvoiced. A frame with two or more is not a single F0: it
    is left unvoiced and counted in the third return value. Callers that
    require a monophonic reference should treat a positive count as
    "this grid is not a monophonic pitch task."
    """
    times = np.asarray(times, dtype=np.float64)
    f0 = np.zeros(times.shape[0], dtype=np.float64)
    voiced = np.zeros(times.shape[0], dtype=bool)
    polyphonic_frames = 0
    # Pre-split for speed.
    starts = np.array([float(note["start"]) for note in notes], dtype=np.float64) if notes else np.zeros(0)
    ends = np.array([float(note["end"]) for note in notes], dtype=np.float64) if notes else np.zeros(0)
    pitches = np.array([int(note["pitch"]) for note in notes], dtype=np.int32) if notes else np.zeros(0, dtype=np.int32)
    for index, time in enumerate(times):
        active = np.flatnonzero((starts <= time) & (time < ends))
        if active.size == 1:
            f0[index] = pretty_midi.note_number_to_hz(int(pitches[active[0]]))
            voiced[index] = True
        elif active.size > 1:
            polyphonic_frames += 1
    return f0, voiced, polyphonic_frames


def pitch_metrics(ref_times: np.ndarray, ref_f0: np.ndarray, est_times: np.ndarray, est_f0: np.ndarray, est_voiced: np.ndarray) -> dict:
    """Melody metrics on one shared purpose: monophonic F0.

    ``est_f0`` is ignored where ``est_voiced`` is false; those frames are
    passed to mir_eval as 0 Hz. Raw pitch accuracy is mir_eval's definition,
    including its treatment of unvoiced estimates (a 0 Hz estimate is not a
    match). Cents error is reported only on frames where both sides are voiced,
    so a voicing miss does not show up as a huge cents value.
    """
    import mir_eval

    ref_times = np.asarray(ref_times, dtype=np.float64)
    est_times = np.asarray(est_times, dtype=np.float64)
    ref_hz = np.asarray(ref_f0, dtype=np.float64)
    est_hz = np.where(np.asarray(est_voiced, dtype=bool), np.asarray(est_f0, dtype=np.float64), 0.0)
    ref_v, ref_c, est_v, est_c = mir_eval.melody.to_cent_voicing(ref_times, ref_hz, est_times, est_hz)
    raw_pitch = mir_eval.melody.raw_pitch_accuracy(ref_v, ref_c, est_v, est_c, cent_tolerance=CENT_TOLERANCE)
    raw_chroma = mir_eval.melody.raw_chroma_accuracy(ref_v, ref_c, est_v, est_c, cent_tolerance=CENT_TOLERANCE)
    overall = mir_eval.melody.overall_accuracy(ref_v, ref_c, est_v, est_c, cent_tolerance=CENT_TOLERANCE)
    voicing_recall, voicing_false_alarm = mir_eval.melody.voicing_measures(ref_v, est_v)
    both = (ref_hz > 0.0) & (est_hz > 0.0)
    if np.any(both):
        cents = 1200.0 * np.log2(est_hz[both] / ref_hz[both])
        median_abs = float(np.median(np.abs(cents)))
        mean_abs = float(np.mean(np.abs(cents)))
        n_both = int(np.sum(both))
    else:
        median_abs = None
        mean_abs = None
        n_both = 0
    n_ref_voiced = int(np.sum(ref_hz > 0.0))
    n_ref_unvoiced = int(np.sum(ref_hz <= 0.0))
    n_est_voiced = int(np.sum(est_hz > 0.0))
    voicing_accuracy = float(np.mean((ref_hz > 0.0) == (est_hz > 0.0)))
    return {
        "task": "monophonic_pitch",
        "cent_tolerance": CENT_TOLERANCE,
        "raw_pitch_accuracy": _finite(raw_pitch),
        "raw_chroma_accuracy": _finite(raw_chroma),
        "overall_accuracy": _finite(overall),
        "voicing_recall": _finite(voicing_recall),
        "voicing_false_alarm": _finite(voicing_false_alarm),
        "voicing_accuracy": voicing_accuracy,
        "median_abs_cents_error_both_voiced": median_abs,
        "mean_abs_cents_error_both_voiced": mean_abs,
        "n_frames": int(ref_hz.shape[0]),
        "n_ref_voiced_frames": n_ref_voiced,
        "n_ref_unvoiced_frames": n_ref_unvoiced,
        "n_est_voiced_frames": n_est_voiced,
        "n_both_voiced_frames": n_both,
        "mir_eval": "mir_eval.melody",
        "definition_note": (
            "Raw pitch accuracy, raw chroma accuracy, overall accuracy, "
            "voicing recall, and voicing false alarm are mir_eval.melody. "
            "Cents error is computed in this repository on frames where both "
            "the reference and the estimate are voiced. "
            "mir_eval.melody.voicing_false_alarm returns 0 when the reference "
            "has no unvoiced frames; n_ref_unvoiced_frames records that case. "
            "mir_eval.melody.raw_pitch_accuracy returns 0 when the reference "
            "has no voiced frames."
        ),
    }


def onset_metrics(reference: np.ndarray, estimated: np.ndarray) -> dict:
    """Onset detection scores. Not a note score."""
    import mir_eval

    reference = np.asarray(reference, dtype=np.float64)
    estimated = np.asarray(estimated, dtype=np.float64)
    # mir_eval warns and returns zeros when either list is empty.
    f_measure, precision, recall = mir_eval.onset.f_measure(
        reference, estimated, window=ONSET_TOLERANCE_S
    )
    if reference.size and estimated.size:
        matches = mir_eval.util.match_events(reference, estimated, ONSET_TOLERANCE_S)
        errors = np.array([abs(estimated[j] - reference[i]) for i, j in matches], dtype=np.float64)
        n_matched = int(len(matches))
        mean_abs = float(np.mean(errors)) if errors.size else None
        median_abs = float(np.median(errors)) if errors.size else None
    else:
        n_matched = 0
        mean_abs = None
        median_abs = None
    return {
        "task": "onset_detection",
        "window_s": ONSET_TOLERANCE_S,
        "precision": _finite(precision),
        "recall": _finite(recall),
        "f1": _finite(f_measure),
        "n_reference": int(reference.size),
        "n_estimated": int(estimated.size),
        "n_matched": n_matched,
        "mean_abs_timing_error_s": mean_abs,
        "median_abs_timing_error_s": median_abs,
        "mir_eval_zero_if_either_list_empty": True,
        "mir_eval": "mir_eval.onset.f_measure",
    }


def _note_arrays(notes: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    if not notes:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.float64)
    order = np.argsort([float(note["start"]) for note in notes])
    ordered = [notes[int(i)] for i in order]
    intervals = np.array([[float(note["start"]), float(note["end"])] for note in ordered], dtype=np.float64)
    pitches = np.array(
        [pretty_midi.note_number_to_hz(int(note["pitch"])) for note in ordered],
        dtype=np.float64,
    )
    return intervals, pitches


def note_metrics(reference_notes: list[dict], estimated_notes: list[dict]) -> dict:
    """Note transcription scores, with offsets and without offsets.

    Pitches are passed to mir_eval in Hz. Tolerances are the mir_eval defaults:
    onset 50 ms, pitch 50 cents, and, when offsets are required,
    ``max(0.2 * reference duration, 50 ms)``.
    """
    import mir_eval

    ref_intervals, ref_pitches = _note_arrays(reference_notes)
    est_intervals, est_pitches = _note_arrays(estimated_notes)
    with_offsets = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals,
        ref_pitches,
        est_intervals,
        est_pitches,
        onset_tolerance=NOTE_ONSET_TOLERANCE_S,
        pitch_tolerance=NOTE_PITCH_TOLERANCE_CENTS,
        offset_ratio=NOTE_OFFSET_RATIO,
        offset_min_tolerance=NOTE_OFFSET_MIN_TOLERANCE_S,
    )
    without_offsets = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals,
        ref_pitches,
        est_intervals,
        est_pitches,
        onset_tolerance=NOTE_ONSET_TOLERANCE_S,
        pitch_tolerance=NOTE_PITCH_TOLERANCE_CENTS,
        offset_ratio=None,
    )
    timing = {
        "n_matched_onset_and_pitch": 0,
        "mean_abs_onset_error_s": None,
        "median_abs_onset_error_s": None,
        "mean_abs_offset_error_s": None,
        "median_abs_offset_error_s": None,
    }
    if ref_pitches.size and est_pitches.size:
        matching = mir_eval.transcription.match_notes(
            ref_intervals,
            ref_pitches,
            est_intervals,
            est_pitches,
            onset_tolerance=NOTE_ONSET_TOLERANCE_S,
            pitch_tolerance=NOTE_PITCH_TOLERANCE_CENTS,
            offset_ratio=None,
        )
        if matching:
            onset_errors = []
            offset_errors = []
            for ref_index, est_index in matching:
                onset_errors.append(abs(est_intervals[est_index, 0] - ref_intervals[ref_index, 0]))
                offset_errors.append(abs(est_intervals[est_index, 1] - ref_intervals[ref_index, 1]))
            onset_errors = np.asarray(onset_errors)
            offset_errors = np.asarray(offset_errors)
            timing = {
                "n_matched_onset_and_pitch": int(len(matching)),
                "mean_abs_onset_error_s": float(np.mean(onset_errors)),
                "median_abs_onset_error_s": float(np.median(onset_errors)),
                "mean_abs_offset_error_s": float(np.mean(offset_errors)),
                "median_abs_offset_error_s": float(np.median(offset_errors)),
            }
    return {
        "task": "note_transcription",
        "onset_tolerance_s": NOTE_ONSET_TOLERANCE_S,
        "pitch_tolerance_cents": NOTE_PITCH_TOLERANCE_CENTS,
        "offset_ratio": NOTE_OFFSET_RATIO,
        "offset_min_tolerance_s": NOTE_OFFSET_MIN_TOLERANCE_S,
        "n_reference": int(ref_pitches.size),
        "n_estimated": int(est_pitches.size),
        "with_offsets": {
            "precision": _finite(with_offsets[0]),
            "recall": _finite(with_offsets[1]),
            "f1": _finite(with_offsets[2]),
            "average_overlap_ratio": _finite(with_offsets[3]),
        },
        "without_offsets": {
            "precision": _finite(without_offsets[0]),
            "recall": _finite(without_offsets[1]),
            "f1": _finite(without_offsets[2]),
            "average_overlap_ratio": _finite(without_offsets[3]),
        },
        "timing_on_onset_pitch_matches": timing,
        "mir_eval_zero_if_either_list_empty": True,
        "mir_eval": "mir_eval.transcription.precision_recall_f1_overlap",
        "instrument_assignment": "not_applicable",
    }
