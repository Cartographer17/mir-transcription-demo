"""Displayed match counts are the integers behind the cached F1."""

from mir_demo.presentation import MODELS, PIECES, load_score_row
from mir_demo.scoring_explain import detail_text, f1_from_counts, interpretation, worked_example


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
            missed = shown["n_reference"] - shown["matched_pitch_onset"]
            extra = shown["n_estimated"] - shown["matched_pitch_onset"]
            text = interpretation(piece_id, model_id)
            detail = detail_text(piece_id, model_id)
            assert f"matched {shown['matched_pitch_onset']} of {shown['n_reference']}" in text
            assert f"{missed} missed" in text
            assert f"{extra} extra" in text
            assert f"{float(cached['f1']):.3f}" in text
            assert f"{float(cached['f1_with_offsets']):.3f}" in text
            pitch_p = shown["matched_pitch_onset"] / shown["n_estimated"]
            pitch_r = shown["matched_pitch_onset"] / shown["n_reference"]
            off_p = shown["matched_with_offset"] / shown["n_estimated"]
            off_r = shown["matched_with_offset"] / shown["n_reference"]
            assert abs(pitch_p - float(cached["precision"])) < 1e-3
            assert abs(pitch_r - float(cached["recall"])) < 1e-3
            assert abs(off_p - float(cached["precision_with_offsets"])) < 1e-3
            assert abs(off_r - float(cached["recall_with_offsets"])) < 1e-3
            assert f"{pitch_p:.3f}" in detail
            assert f"{off_r:.3f}" in detail
            lowered = text.lower()
            assert "agent" not in lowered
            for banned in ("excellent", "poor", "ignores the pedal", "better than"):
                assert banned not in lowered


def test_bach_basic_pitch_example_uses_the_cached_totals():
    text = interpretation("bach_bwv850_2017", "basic_pitch")
    assert "matched 140 of 161" in text
    assert "21 missed" in text
    assert "53 extra" in text
    assert "Only 60 of those matches" in text
    assert "0.791" in text and "0.339" in text
    assert "Release timing is the larger part" in text
