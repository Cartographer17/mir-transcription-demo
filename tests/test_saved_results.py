"""Saved metrics must match a fresh mir_eval call on the saved predictions.

Skip when the benchmark has not been written. A mismatch means the UI would
be showing a number that is not in the prediction files.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mir_demo.constants import METRICS_PATH, PREDICTIONS_DIR
from mir_demo.metrics import note_metrics, notes_to_f0, onset_metrics, pitch_metrics, reference_onsets
from mir_demo.synthesis import load_manifest


def _results():
    if not METRICS_PATH.is_file():
        pytest.skip("benchmark file is not written yet")
    import json

    payload = json.loads(METRICS_PATH.read_text())
    return payload, { (row["example_id"], row["method"]): row for row in payload["results"] }


def test_cached_yin_pitch_matches_the_f0_csv():
    _payload, rows = _results()
    manifest = load_manifest()
    example = next(item for item in manifest["examples"] if item["id"] == "A1_scale_piano")
    saved = rows[("A1_scale_piano", "yin")]
    assert saved["status"] == "ok"
    frame = pd.read_csv(PREDICTIONS_DIR / "A1_scale_piano" / "yin_f0.csv")
    times = frame["time_s"].to_numpy()
    f0 = frame["f0_hz"].to_numpy()
    voiced = frame["voiced"].to_numpy().astype(bool)
    reference, _flag, polyphonic = notes_to_f0(example["notes"], times)
    assert polyphonic == 0
    fresh = pitch_metrics(times, reference, times, f0, voiced)
    assert fresh["raw_pitch_accuracy"] == pytest.approx(saved["pitch"]["raw_pitch_accuracy"])
    assert fresh["median_abs_cents_error_both_voiced"] == pytest.approx(
        saved["pitch"]["median_abs_cents_error_both_voiced"]
    )


def test_cached_flux_onsets_match_the_csv():
    _payload, rows = _results()
    manifest = load_manifest()
    example = next(item for item in manifest["examples"] if item["id"] == "B1_block_chords")
    saved = rows[("B1_block_chords", "spectral_flux")]
    estimated = pd.read_csv(PREDICTIONS_DIR / "B1_block_chords" / "spectral_flux_onsets.csv")["onset_s"].to_numpy()
    fresh = onset_metrics(reference_onsets(example["notes"]), estimated)
    assert fresh["f1"] == pytest.approx(saved["onset"]["f1"])
    assert fresh["n_matched"] == saved["onset"]["n_matched"]


def test_cached_basic_pitch_notes_match_the_csv():
    _payload, rows = _results()
    manifest = load_manifest()
    example = next(item for item in manifest["examples"] if item["id"] == "A2_melody_rests")
    saved = rows[("A2_melody_rests", "basic_pitch")]
    if saved["status"] != "ok":
        pytest.fail(saved.get("error"))
    frame = pd.read_csv(PREDICTIONS_DIR / "A2_melody_rests" / "basic_pitch_notes.csv")
    estimated = [
        {"start": float(row.start_s), "end": float(row.end_s), "pitch": int(row.pitch_midi)}
        for row in frame.itertuples(index=False)
    ]
    fresh = note_metrics(example["notes"], estimated)
    assert fresh["without_offsets"]["f1"] == pytest.approx(saved["notes"]["without_offsets"]["f1"])
    assert fresh["with_offsets"]["f1"] == pytest.approx(saved["notes"]["with_offsets"]["f1"])
    assert fresh["n_estimated"] == saved["notes"]["n_estimated"]


def test_benchmark_records_model_hash_and_hardware():
    payload, _rows = _results()
    assert payload["basic_pitch"]["implemented"] is True
    assert payload["basic_pitch"]["backend"] == "ONNX"
    assert payload["basic_pitch"]["sha256"]
    assert payload["hardware"]["python"]
    assert "not a System76" in payload["hardware"]["timing_scope"] or "not System76" in payload["hardware"]["timing_scope"]
    assert payload["label"] == "CACHED GENUINE RESULT"
