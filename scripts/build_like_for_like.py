#!/usr/bin/env python3
"""Join existing score tables. Does not rerun models or rewrite those tables."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mir_demo.constants import REPO_ROOT

COMP = REPO_ROOT / "outputs" / "metrics" / "comparisons"
MT3 = REPO_ROOT / "outputs" / "metrics" / "neural_models" / "mt3" / "scores.csv"
OUT = REPO_ROOT / "outputs" / "metrics" / "like_for_like"


def _mt3() -> pd.DataFrame:
    frame = pd.read_csv(MT3)
    frame["method"] = "mt3"
    frame["f1_without_offsets"] = frame["f1_without_offsets"]
    frame["n_drum_notes"] = frame["n_drum_notes"].fillna(0).astype(int)
    return frame


def _from_note_csv(path: Path, method_name: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[frame["method"] == method_name].copy()
    frame["n_drum_notes"] = 0
    return frame


def _keep(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "example_id",
        "snr",
        "method",
        "f1_without_offsets",
        "f1_with_offsets",
        "mean_abs_onset_error_s",
        "mean_abs_offset_error_s",
        "n_reference",
        "n_estimated",
        "n_drum_notes",
        "runtime_s",
    ]
    for column in columns:
        if column not in frame.columns:
            frame[column] = None
    return frame[columns]


def _oaf() -> pd.DataFrame:
    path = REPO_ROOT / "outputs" / "metrics" / "neural_models" / "onsets_and_frames" / "scores.csv"
    frame = pd.read_csv(path)
    frame["method"] = "onsets_and_frames"
    frame["runtime_s"] = frame["start_to_written_s"]
    frame["n_drum_notes"] = frame["n_drum_notes"].fillna(0).astype(int)
    return _keep(frame)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pipe = _keep(_from_note_csv(COMP / "monophonic_pipeline.csv", "pyin_plus_spectral_flux"))
    basic_mono = _keep(_from_note_csv(COMP / "monophonic_pipeline.csv", "basic_pitch"))
    mt3 = _keep(_mt3())
    mono_ids = set(pipe["example_id"])
    oaf = _oaf()
    mono = pd.concat(
        [pipe, basic_mono, mt3[mt3["example_id"].isin(mono_ids)], oaf[oaf["example_id"].isin(mono_ids)]],
        ignore_index=True,
    )
    mono.insert(0, "objective", "monophonic_notes")
    mono.to_csv(OUT / "monophonic_notes.csv", index=False)

    nmf = _keep(_from_note_csv(COMP / "nmf_vs_basic_pitch.csv", "nmf_naive_decoder"))
    basic_all = _keep(_from_note_csv(COMP / "nmf_vs_basic_pitch.csv", "basic_pitch"))
    poly_ids = [i for i in basic_all["example_id"] if str(i).startswith("B")]
    poly = pd.concat(
        [
            nmf[nmf["example_id"].isin(poly_ids)],
            basic_all[basic_all["example_id"].isin(poly_ids)],
            mt3[mt3["example_id"].isin(poly_ids)],
            oaf[oaf["example_id"].isin(poly_ids)],
        ],
        ignore_index=True,
    )
    poly.insert(0, "objective", "polyphonic_piano_notes")
    poly.to_csv(OUT / "polyphonic_piano_notes.csv", index=False)

    multi_ids = [i for i in basic_all["example_id"] if str(i).startswith("C")]
    multi = pd.concat(
        [
            basic_all[basic_all["example_id"].isin(multi_ids)],
            mt3[mt3["example_id"].isin(multi_ids)],
        ],
        ignore_index=True,
    )
    multi.insert(0, "objective", "multi_instrument_notes")
    multi.to_csv(OUT / "multi_instrument_notes.csv", index=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
