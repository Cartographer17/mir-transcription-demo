"""Displayed match counts are the integers behind the cached F1."""

from mir_demo.presentation import MODELS, PIECES, load_score_row
from mir_demo.scoring_explain import example_text, f1_from_counts, worked_example


def test_displayed_counts_reproduce_cached_f1():
    for piece_id in PIECES:
        for model_id in MODELS:
            shown = worked_example(piece_id, model_id)
            cached = load_score_row(piece_id, "note_transcription", model_id)
            assert shown["n_reference"] == int(float(cached["n_reference"]))
            assert shown["n_estimated"] == int(float(cached["n_estimated"]))
            assert shown["offset_wrong"] == shown["matched_pitch_onset"] - shown["matched_with_offset"]
            assert shown["offset_wrong"] >= 0
            assert abs(shown["f1_pitch_onset"] - float(cached["f1"])) < 5e-7
            assert abs(shown["f1_with_offset"] - float(cached["f1_with_offsets"])) < 5e-7
            assert abs(f1_from_counts(shown["matched_pitch_onset"], shown["n_reference"], shown["n_estimated"]) - float(cached["f1"])) < 5e-7
            text = example_text(piece_id, model_id)
            assert str(shown["n_reference"]) in text
            assert str(shown["n_estimated"]) in text
            assert str(shown["matched_pitch_onset"]) in text
            assert str(shown["matched_with_offset"]) in text
            assert "Notes: pitch + onset" in text
            assert "Notes: pitch + onset + offset" in text
            assert "agent" not in text.lower()


def test_bach_basic_pitch_example_uses_the_cached_totals():
    text = example_text("bach_bwv850_2017", "basic_pitch")
    assert "Reference notes: 161" in text
    assert "Predicted notes: 193" in text
    assert "matched 140" in text
    assert "matched 60" in text
