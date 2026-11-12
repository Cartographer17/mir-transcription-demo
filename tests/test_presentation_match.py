"""Per-note categories from the presentation view reproduce the cached note F1."""

from mir_demo.presentation import (
    ERROR_PASSAGE,
    MODELS,
    PIECES,
    classify_notes,
    load_notes,
    metrics_match_cache,
    passage_counts,
)


def test_classified_notes_reproduce_cached_f1():
    for piece_id in PIECES:
        for model_id in MODELS:
            report = metrics_match_cache(piece_id, model_id)
            assert report["without_offsets"]["matches_cache"], report
            assert report["with_offsets"]["matches_cache"], report


def test_offset_category_is_the_gap_between_the_two_f1_counts():
    reference, estimated = load_notes("bach_bwv850_2017", "basic_pitch")
    classified = classify_notes(reference, estimated)
    onset_only = classified["n_onset_matches"] - classified["n_offset_matches"]
    labeled = sum(note["kind"] == "offset" for note in classified["reference"])
    assert onset_only == labeled
    assert classified["n_onset_matches"] > classified["n_offset_matches"]


def test_error_passage_counts_match_the_stated_evidence():
    counts = passage_counts(ERROR_PASSAGE)
    assert counts["correct"] == ERROR_PASSAGE["n_correct"]
    assert counts["offset"] == ERROR_PASSAGE["n_offset_only"]
    assert counts["missing"] == ERROR_PASSAGE["n_missing"]
    assert counts["extra"] == ERROR_PASSAGE["n_extra"]
    reference, estimated = load_notes(ERROR_PASSAGE["piece"], ERROR_PASSAGE["model"])
    classified = classify_notes(reference, estimated)
    by_pitch_start = {
        (int(note["pitch"]), round(float(note["start"]), 3)): note for note in classified["estimated"]
    }
    early = late = 0
    t0, t1 = ERROR_PASSAGE["t0"], ERROR_PASSAGE["t1"]
    for note in classified["reference"]:
        if note["kind"] != "offset" or not (t0 <= float(note["start"]) < t1):
            continue
        # The paired estimate is the one with the same pitch whose onset is within 50 ms.
        partner = None
        for other in classified["estimated"]:
            if int(other["pitch"]) != int(note["pitch"]):
                continue
            if abs(float(other["start"]) - float(note["start"])) <= 0.05 and other["kind"] == "offset":
                partner = other
                break
        assert partner is not None
        delta = float(partner["end"]) - float(note["end"])
        if delta < 0:
            early += 1
        elif delta > 0:
            late += 1
    assert early == ERROR_PASSAGE["n_end_early"]
    assert late == ERROR_PASSAGE["n_end_late"]
    assert by_pitch_start
