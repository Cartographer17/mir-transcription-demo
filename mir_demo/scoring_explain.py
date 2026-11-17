"""Plain-language note scores for the lecture page.

Counts come from the cached score table: n_reference, n_estimated, and the
integer match count shared by the cached precision and recall. This module
does not rescore audio and does not write metrics.
"""

from __future__ import annotations

from mir_demo.constants import (
    NOTE_OFFSET_MIN_TOLERANCE_S,
    NOTE_OFFSET_RATIO,
    NOTE_ONSET_TOLERANCE_S,
    NOTE_PITCH_TOLERANCE_CENTS,
)
from mir_demo.presentation import MODELS, PIECES, load_score_row

ONSET_MS = int(round(NOTE_ONSET_TOLERANCE_S * 1000))
PITCH_CENTS = int(NOTE_PITCH_TOLERANCE_CENTS)
OFFSET_PERCENT = int(round(NOTE_OFFSET_RATIO * 100))
OFFSET_FLOOR_MS = int(round(NOTE_OFFSET_MIN_TOLERANCE_S * 1000))

MATCH_RULE = (
    f"A predicted note matches one reference note, and each note is used at most once, "
    f"when the pitch is within {PITCH_CENTS} cents and the start is within {ONSET_MS} ms."
)
OFFSET_RULE = (
    f"Notes: pitch + onset + offset also requires the end time within "
    f"max({OFFSET_PERCENT}% of the reference note's duration, {OFFSET_FLOOR_MS} ms)."
)
SCORE_SCOPE_SENTENCE = "Scores are for the full 25-second excerpt, not the selected viewing window."


def _integer_matched(n_reference: int, n_estimated: int, precision: float, recall: float) -> int:
    """The integer true-positive count implied by the cached rates."""
    if n_reference <= 0 or n_estimated <= 0:
        raise ValueError("cached note counts must be positive")
    hits = []
    for matched in range(n_estimated + 1):
        if abs(matched / n_estimated - precision) < 1e-3 and abs(matched / n_reference - recall) < 1e-3:
            hits.append(matched)
    if len(hits) != 1:
        raise ValueError(f"cached precision and recall do not identify one match count: {hits}")
    return hits[0]


def f1_from_counts(matched: int, n_reference: int, n_estimated: int) -> float:
    precision = matched / n_estimated
    recall = matched / n_reference
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def worked_example(piece_id: str, model_id: str) -> dict:
    """Counts the scoring page prints for one cached piece and model."""
    row = load_score_row(piece_id, "note_transcription", model_id)
    n_reference = int(float(row["n_reference"]))
    n_estimated = int(float(row["n_estimated"]))
    matched = _integer_matched(n_reference, n_estimated, float(row["precision"]), float(row["recall"]))
    matched_offset = _integer_matched(
        n_reference,
        n_estimated,
        float(row["precision_with_offsets"]),
        float(row["recall_with_offsets"]),
    )
    return {
        "piece_id": piece_id,
        "model_id": model_id,
        "piece": PIECES[piece_id]["short"],
        "model": MODELS[model_id]["short"],
        "n_reference": n_reference,
        "n_estimated": n_estimated,
        "matched_pitch_onset": matched,
        "matched_with_offset": matched_offset,
        "offset_wrong": matched - matched_offset,
        "f1_pitch_onset": f1_from_counts(matched, n_reference, n_estimated),
        "f1_with_offset": f1_from_counts(matched_offset, n_reference, n_estimated),
        "cached_f1": float(row["f1"]),
        "cached_f1_with_offsets": float(row["f1_with_offsets"]),
    }


def example_text(piece_id: str, model_id: str) -> str:
    """The worked-example sentences shown for the selected piece and model."""
    item = worked_example(piece_id, model_id)
    pitch_p = item["matched_pitch_onset"] / item["n_estimated"]
    pitch_r = item["matched_pitch_onset"] / item["n_reference"]
    off_p = item["matched_with_offset"] / item["n_estimated"]
    off_r = item["matched_with_offset"] / item["n_reference"]
    return (
        f"{item['piece']}, {item['model']}. Reference notes: {item['n_reference']}. "
        f"Predicted notes: {item['n_estimated']}. "
        f"Notes: pitch + onset — matched {item['matched_pitch_onset']}. "
        f"Precision {item['matched_pitch_onset']}/{item['n_estimated']} = {pitch_p:.3f}. "
        f"Recall {item['matched_pitch_onset']}/{item['n_reference']} = {pitch_r:.3f}. "
        f"F1 {item['f1_pitch_onset']:.3f}. "
        f"Notes: pitch + onset + offset — matched {item['matched_with_offset']}. "
        f"Precision {item['matched_with_offset']}/{item['n_estimated']} = {off_p:.3f}. "
        f"Recall {item['matched_with_offset']}/{item['n_reference']} = {off_r:.3f}. "
        f"F1 {item['f1_with_offset']:.3f}. "
        f"Of the {item['matched_pitch_onset']} pitch-and-onset matches, "
        f"{item['offset_wrong']} miss the release, so the second F1 is lower."
    )
