"""The joined note table keeps MT3 drum counts on the same row as F1."""

import pandas as pd

from mir_demo.constants import REPO_ROOT


def test_a1_zero_db_drums_sit_beside_pitched_f1():
    path = REPO_ROOT / "outputs" / "metrics" / "like_for_like" / "monophonic_notes.csv"
    frame = pd.read_csv(path)
    row = frame[(frame["example_id"] == "A1_scale_piano__snr00db") & (frame["method"] == "mt3")].iloc[0]
    assert abs(float(row["f1_without_offsets"]) - 0.9375) < 1e-6 or abs(float(row["f1_without_offsets"]) - 0.938) < 0.01
    assert int(row["n_drum_notes"]) == 66
    assert float(row["f1_without_offsets"]) == float(
        pd.read_csv(REPO_ROOT / "outputs" / "metrics" / "neural_models" / "mt3" / "scores.csv")
        .set_index("example_id")
        .loc["A1_scale_piano__snr00db", "f1_without_offsets"]
    )


def test_onsets_and_frames_joins_piano_tables_and_not_the_multi_instrument_table():
    root = REPO_ROOT / "outputs" / "metrics" / "like_for_like"
    mono = pd.read_csv(root / "monophonic_notes.csv")
    poly = pd.read_csv(root / "polyphonic_piano_notes.csv")
    multi = pd.read_csv(root / "multi_instrument_notes.csv")
    oaf = pd.read_csv(REPO_ROOT / "outputs" / "metrics" / "neural_models" / "onsets_and_frames" / "scores.csv")
    a1 = mono[(mono["example_id"] == "A1_scale_piano") & (mono["method"] == "onsets_and_frames")].iloc[0]
    stored = oaf.set_index("example_id").loc["A1_scale_piano", "f1_without_offsets"]
    assert float(a1["f1_without_offsets"]) == float(stored)
    assert int(a1["n_drum_notes"]) == 0
    assert (poly["method"] == "onsets_and_frames").any()
    assert "onsets_and_frames" not in set(multi["method"])
