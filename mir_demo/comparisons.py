"""Like-for-like comparisons. These functions do not write the baseline files.

Onset times are pitch-agnostic. Note segmentation does not read reference
notes. Metrics are applied only after the estimates exist.
"""

from __future__ import annotations

import numpy as np

from mir_demo.constants import ONSET_TOLERANCE_S

# Onsets closer than this to the start of a cluster are one attack.
# 30 ms is below the 50 ms mir_eval window and below the shortest gap in the
# corpus (eighth notes, 250 ms). It collapses chord-onset jitter without
# merging successive written notes. A cluster does not grow by chaining:
# a time joins the cluster only when it is within the window of that
# cluster's first time. The reported time is the median of the cluster.
ONSET_MERGE_WINDOW_S = 0.030

# Voiced frames used to choose the MIDI pitch of a flux onset.
PITCH_PROBE_S = 0.050

# Shorter fragments are dropped. This is not the Basic Pitch 127.7 ms rule.
MIN_NOTE_DURATION_S = 0.050

# A matched onset whose absolute error exceeds this is listed as shifted.
# It is still a match under the 50 ms tolerance.
SHIFTED_ONSET_S = 0.010


def merge_onsets(times, window_s: float = ONSET_MERGE_WINDOW_S) -> np.ndarray:
    """Collapse near-simultaneous times into one onset per cluster."""
    values = np.asarray(list(times) if times is not None else [], dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.zeros(0, dtype=np.float64)
    values = np.sort(values)
    clusters: list[list[float]] = [[float(values[0])]]
    for raw in values[1:]:
        stamp = float(raw)
        if stamp - clusters[-1][0] <= window_s:
            clusters[-1].append(stamp)
        else:
            clusters.append([stamp])
    return np.array([float(np.median(cluster)) for cluster in clusters], dtype=np.float64)


def note_start_times(notes: list[dict]) -> np.ndarray:
    if not notes:
        return np.zeros(0, dtype=np.float64)
    return np.array([float(note["start"]) for note in notes], dtype=np.float64)


def hz_to_midi(hz: float) -> int:
    if hz <= 0.0 or not np.isfinite(hz):
        raise ValueError(f"Cannot round a non-positive frequency to MIDI: {hz}")
    return int(np.clip(np.round(69.0 + 12.0 * np.log2(hz / 440.0)), 0, 127))


def segment_monophonic_notes(
    onset_times,
    frame_times,
    f0_hz,
    voiced,
    audio_duration_s: float,
    min_duration_s: float = MIN_NOTE_DURATION_S,
    probe_s: float = PITCH_PROBE_S,
) -> list[dict]:
    """Build notes from flux onsets and one F0 track.

    The start of each note is a spectral-flux onset. The MIDI pitch is the
    nearest note to the median voiced F0 in the first ``probe_s`` seconds of
    voicing after that onset. The note ends at the earliest of: the next
    onset, the first unvoiced frame after voicing has begun, or the first
    frame whose rounded MIDI pitch differs. Nothing in this function reads a
    reference transcription. A pitch change does not create a new onset.
    """
    onsets = np.asarray(onset_times, dtype=np.float64)
    frames = np.asarray(frame_times, dtype=np.float64)
    f0 = np.asarray(f0_hz, dtype=np.float64)
    is_voiced = np.asarray(voiced, dtype=bool) & (f0 > 0.0) & np.isfinite(f0)
    if frames.size == 0 or onsets.size == 0:
        return []
    hop = float(frames[1] - frames[0]) if frames.size > 1 else 0.01
    notes = []
    for index, start in enumerate(onsets):
        start = float(start)
        limit = float(onsets[index + 1]) if index + 1 < onsets.size else float(audio_duration_s)
        if limit <= start:
            continue
        span = np.flatnonzero((frames >= start) & (frames < limit))
        if span.size == 0:
            continue
        voiced_span = span[is_voiced[span]]
        if voiced_span.size == 0:
            continue
        first_t = float(frames[voiced_span[0]])
        probe = voiced_span[frames[voiced_span] <= first_t + probe_s]
        if probe.size == 0:
            probe = voiced_span[:1]
        midi = hz_to_midi(float(np.median(f0[probe])))
        end = limit
        for frame_index in span:
            if frame_index < voiced_span[0]:
                continue
            if not is_voiced[frame_index] or hz_to_midi(float(f0[frame_index])) != midi:
                end = float(frames[frame_index])
                break
        if end <= start:
            end = float(frames[voiced_span[0]] + hop)
        if end - start < min_duration_s:
            continue
        notes.append(
            {
                "start": start,
                "end": float(end),
                "pitch": int(midi),
                "decoder": "pyin_plus_spectral_flux",
            }
        )
    return notes


def onset_error_examples(reference, estimated, window_s: float = ONSET_TOLERANCE_S) -> dict:
    """Missed, extra, and shifted onsets after mir_eval matching."""
    import mir_eval

    reference = np.asarray(reference, dtype=np.float64)
    estimated = np.asarray(estimated, dtype=np.float64)
    if reference.size == 0 or estimated.size == 0:
        matches = []
    else:
        matches = list(mir_eval.util.match_events(reference, estimated, window_s))
    matched_ref = {int(i) for i, _j in matches}
    matched_est = {int(j) for _i, j in matches}
    missed = [float(reference[i]) for i in range(reference.size) if i not in matched_ref]
    extra = [float(estimated[j]) for j in range(estimated.size) if j not in matched_est]
    shifted = []
    for ref_i, est_i in matches:
        error = float(estimated[est_i] - reference[ref_i])
        if abs(error) > SHIFTED_ONSET_S:
            shifted.append(
                {
                    "reference_s": float(reference[ref_i]),
                    "estimate_s": float(estimated[est_i]),
                    "error_s": error,
                }
            )
    return {
        "n_missed": len(missed),
        "n_extra": len(extra),
        "n_shifted": len(shifted),
        "missed_s": missed[:8],
        "extra_s": extra[:8],
        "shifted": shifted[:8],
    }
