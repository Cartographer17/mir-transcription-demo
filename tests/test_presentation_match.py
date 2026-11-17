"""Per-note categories from the presentation view reproduce the cached note F1."""

from pathlib import Path

from mir_demo.software_used import software_lines
from mir_demo.presentation import (
    build_player_html,
    METHOD_BLURBS,
    ERROR_PASSAGE,
    FOOTER,
    MODELS,
    PIECES,
    SCORE_GLOSSARY,
    SCORE_SCOPE,
    classify_notes,
    load_notes,
    metrics_match_cache,
    passage_counts,
    recorded_note_timings,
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


def test_score_labels_follow_the_deck_and_the_model_order():
    assert SCORE_SCOPE == "Note F1, full 25-second excerpt (not the selected viewing window)"
    assert SCORE_GLOSSARY.startswith("F1 = harmonic mean of precision and recall.")
    assert "onset 50 ms" in SCORE_GLOSSARY
    assert "development machine" in FOOTER
    assert "agent" not in FOOTER.lower()
    assert list(MODELS) == [
        "nmf_naive_decoder",
        "basic_pitch",
        "onsets_and_frames",
        "mt3",
    ]
    assert "Approximate a nonnegative spectrogram" in METHOD_BLURBS["nmf_naive_decoder"]
    assert "deliberately naive reference" in METHOD_BLURBS["nmf_naive_decoder"]
    assert METHOD_BLURBS["basic_pitch"] == (
        "A compact convolutional model estimates note onsets, note activity, and pitch contours from audio."
    )
    assert "note attack separately from continued pitch activity" in METHOD_BLURBS["onsets_and_frames"]
    assert "autoregressive decoder" in METHOD_BLURBS["mt3"]
    html = build_player_html(b"RIFFxxxx", b"RIFFyyyy", b"RIFFzzzz", b"png", [], [], 0.0, 1.0, "MT3")
    assert "Original recording — MAESTRO audio" in html
    assert "Predicted MIDI — MT3 — synthesized piano from the model's predicted notes" in html
    assert "Reference MIDI — synthesized piano from the correct reference notes" in html
    assert "color-scheme: light" in html
    config = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"
    assert 'base = "light"' in config.read_text()


def test_software_page_uses_pinned_versions_and_names_the_isolated_runs():
    text = " ".join(software_lines())
    for pin in (
        "Python 3.12.3",
        "Streamlit 1.67.0",
        "NumPy 2.2.6",
        "SciPy 1.18.1",
        "librosa 0.11.0",
        "soundfile 0.14.0",
        "pretty_midi 0.2.11.post0",
        "mido 1.3.3",
        "mir_eval 0.8.2",
        "matplotlib 3.11.2",
        "basic-pitch 0.4.0",
        "onnxruntime 1.31.1",
        "magenta 2.1.4",
        "Python 3.8.20",
        "JAX 0.12.0.1",
        "TensorFlow 2.21.0",
        "scikit-learn 1.9.1",
        "MAESTRO v3.0.0",
        "CC BY-NC-SA 4.0",
    ):
        assert pin in text
    assert "Not installed on this laptop" in text
    lowered = text.lower()
    assert "assistant" not in lowered
    assert "plotly" not in lowered


def test_recorded_timings_exist_and_do_not_invent_a_missing_load():
    rows = recorded_note_timings()
    assert len(rows) == 8
    assert all(row["inference_s"] is not None for row in rows)
    oaf = [row for row in rows if row["model"] == "onsets_and_frames"]
    assert len(oaf) == 2
    assert all(row["load_s"] is None for row in oaf)
    bach_pitch = next(row for row in rows if row["piece"] == "bach_bwv850_2017" and row["model"] == "basic_pitch")
    assert abs(bach_pitch["load_s"] - 0.204725) < 1e-4
    assert abs(bach_pitch["inference_s"] - 0.619975) < 1e-4
