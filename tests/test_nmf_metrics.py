"""NMF error moves in the expected direction, and mir_eval wrappers match known cases."""

import numpy as np

from mir_demo.metrics import note_metrics, onset_metrics, pitch_metrics
from mir_demo.nmf_decompose import decompose


def test_nmf_relative_error_drops_as_rank_grows():
    rng = np.random.default_rng(2)
    # A rank-2 nonnegative spectrogram plus a little noise.
    basis = np.abs(rng.normal(size=(64, 2)))
    activation = np.abs(rng.normal(size=(2, 40)))
    magnitude = basis @ activation + 0.01
    low = decompose(magnitude, 1)["relative_frobenius"]
    high = decompose(magnitude, 2)["relative_frobenius"]
    assert high < low
    assert 0.0 <= high < 1.0


def test_perfect_notes_score_one():
    notes = [
        {"start": 0.0, "end": 0.5, "pitch": 60},
        {"start": 0.5, "end": 1.0, "pitch": 62},
    ]
    scores = note_metrics(notes, notes)
    assert scores["with_offsets"]["f1"] == 1.0
    assert scores["without_offsets"]["f1"] == 1.0
    assert scores["timing_on_onset_pitch_matches"]["mean_abs_onset_error_s"] == 0.0


def test_onset_outside_50_ms_is_not_a_match():
    reference = np.array([0.0, 0.5])
    estimated = np.array([0.10, 0.60])
    scores = onset_metrics(reference, estimated)
    assert scores["f1"] == 0.0
    assert scores["n_matched"] == 0


def test_onset_inside_50_ms_matches():
    reference = np.array([0.0, 0.5])
    estimated = np.array([0.02, 0.48])
    scores = onset_metrics(reference, estimated)
    assert scores["f1"] == 1.0
    assert abs(scores["mean_abs_timing_error_s"] - 0.02) < 1e-9


def test_pitch_cents_error_on_a_10_cent_shift():
    times = np.array([0.0, 0.01, 0.02])
    reference = np.array([440.0, 440.0, 0.0])
    estimate = np.array([440.0 * 2 ** (10 / 1200), 440.0 * 2 ** (10 / 1200), 0.0])
    voiced = np.array([True, True, False])
    scores = pitch_metrics(times, reference, times, estimate, voiced)
    assert abs(scores["median_abs_cents_error_both_voiced"] - 10.0) < 1e-6
    assert scores["n_both_voiced_frames"] == 2


def test_semitone_error_is_outside_the_note_tolerance():
    reference = [{"start": 0.0, "end": 0.5, "pitch": 60}]
    estimated = [{"start": 0.0, "end": 0.5, "pitch": 61}]
    scores = note_metrics(reference, estimated)
    assert scores["without_offsets"]["f1"] == 0.0
