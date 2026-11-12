"""Run one method on one corpus example and score only the matching task."""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path

import numpy as np
import pretty_midi

from mir_demo.basic_pitch_runner import BasicPitchSession
from mir_demo.constants import NMF_RANK, NMF_RANK_SWEEP
from mir_demo.metrics import note_metrics, notes_to_f0, onset_metrics, pitch_metrics, reference_onsets
from mir_demo.nmf_decompose import nmf_on_audio
from mir_demo.onset import spectral_flux_onsets
from mir_demo.pitch import autocorrelation_f0, pyin_f0, yin_f0
from mir_demo.signal import frame_signal
from mir_demo.synthesis import load_example_audio


PITCH_METHODS = ("autocorrelation", "yin", "pyin", "basic_pitch_note_derived_f0")
ONSET_METHODS = ("spectral_flux",)
NOTE_METHODS = ("basic_pitch", "nmf_naive_decoder")


def _time_call(function):
    tracemalloc.start()
    started = time.perf_counter()
    try:
        value = function()
    finally:
        elapsed = time.perf_counter() - started
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return value, float(elapsed), int(peak)


def _pitch_block(example, estimate, ref_times, ref_f0):
    if example["polyphony"] != "monophonic":
        return {
            "task": "monophonic_pitch",
            "status": "not_applicable",
            "reason": (
                "This example is not monophonic. Autocorrelation, YIN, and pYIN "
                "estimate one frequency per frame, so a pitch score here would "
                "treat a different task as a failure."
            ),
        }
    # Reference must itself be a single F0 on this grid.
    _f0, _voiced, polyphonic_frames = notes_to_f0(example["notes"], ref_times)
    if polyphonic_frames:
        return {
            "task": "monophonic_pitch",
            "status": "not_applicable",
            "reason": f"Reference has {polyphonic_frames} frames with more than one note.",
        }
    metrics = pitch_metrics(
        ref_times,
        ref_f0,
        estimate["times_s"],
        estimate["f0_hz"],
        estimate["voiced"],
    )
    metrics["status"] = "ok"
    return metrics


def run_method(example: dict, method: str, audio: np.ndarray, sample_rate: int, basic_pitch: BasicPitchSession | None = None, audio_path: Path | None = None) -> dict:
    """Return predictions and the metrics that apply to ``method``.

    The returned dict always has ``status`` of ``ok`` or ``error``.
    """
    notes = example["notes"]
    record = {
        "example_id": example["id"],
        "method": method,
        "status": "ok",
        "condition": example["condition"],
        "polyphony": example["polyphony"],
    }

    def _finish(payload, elapsed, peak, **extra):
        record.update(payload)
        record["runtime_s_excluding_model_load"] = elapsed
        record["runtime_includes_model_load"] = False
        record["python_tracemalloc_peak_bytes"] = peak
        record.update(extra)
        return record

    try:
        if method == "autocorrelation":
            estimate, elapsed, peak = _time_call(lambda: autocorrelation_f0(audio, sample_rate=sample_rate))
            ref_f0, _voiced, _poly = notes_to_f0(notes, estimate["times_s"])
            return _finish(
                {
                    "pitch": _pitch_block(example, estimate, estimate["times_s"], ref_f0),
                    "estimate": estimate,
                },
                elapsed,
                peak,
            )
        if method == "yin":
            estimate, elapsed, peak = _time_call(lambda: yin_f0(audio, sample_rate=sample_rate))
            ref_f0, _voiced, _poly = notes_to_f0(notes, estimate["times_s"])
            return _finish(
                {"pitch": _pitch_block(example, estimate, estimate["times_s"], ref_f0), "estimate": estimate},
                elapsed,
                peak,
            )
        if method == "pyin":
            estimate, elapsed, peak = _time_call(lambda: pyin_f0(audio, sample_rate=sample_rate))
            ref_f0, _voiced, _poly = notes_to_f0(notes, estimate["times_s"])
            return _finish(
                {"pitch": _pitch_block(example, estimate, estimate["times_s"], ref_f0), "estimate": estimate},
                elapsed,
                peak,
            )
        if method == "spectral_flux":
            estimate, elapsed, peak = _time_call(lambda: spectral_flux_onsets(audio, sample_rate=sample_rate))
            onsets = onset_metrics(reference_onsets(notes), estimate["onset_times_s"])
            onsets["status"] = "ok"
            return _finish({"onset": onsets, "estimate": estimate}, elapsed, peak)
        if method == "nmf":
            sweep = NMF_RANK_SWEEP if example["id"] in {"A1_scale_piano", "B1_block_chords"} else None

            def _nmf():
                return nmf_on_audio(audio, n_components=NMF_RANK, rank_sweep=sweep)

            estimate, elapsed, peak = _time_call(_nmf)
            decoded = note_metrics(notes, estimate["notes"])
            decoded["status"] = "ok"
            decoded["decoder"] = estimate["decoder"]
            decoded["caveat"] = estimate["decoder_caveat"]
            # The decoder's note score is not an NMF score. Keep it under a
            # separate key so a reader cannot treat F1 as the factorization result.
            return _finish(
                {
                    "nmf": {
                        "task": "spectrogram_factorization",
                        "status": "ok",
                        "n_components": estimate["n_components"],
                        "relative_frobenius": estimate["relative_frobenius"],
                        "sklearn_reconstruction_err": estimate["sklearn_reconstruction_err"],
                        "n_iter": estimate["n_iter"],
                        "converged": estimate["converged"],
                        "rank_sweep": estimate["rank_sweep"],
                        "init": "nndsvda",
                        "solver": "cd",
                        "beta_loss": "frobenius",
                    },
                    "notes": decoded,
                    "estimate": estimate,
                },
                elapsed,
                peak,
            )
        if method == "basic_pitch":
            if basic_pitch is None or audio_path is None:
                raise RuntimeError("Basic Pitch requires a loaded session and an audio path.")

            def _predict():
                return basic_pitch.predict(audio_path)

            predicted, elapsed, peak = _time_call(_predict)
            transcription = note_metrics(notes, predicted["notes"])
            transcription["status"] = "ok"
            transcription["checkpoint"] = "basic-pitch 0.4.0 icassp_2022 nmp.onnx"
            transcription["backend"] = basic_pitch.backend
            # Note-derived F0 is a second view of the same notes, only on
            # monophonic audio, and it is not a frame-level tracker.
            derived = {
                "times_s": None,
                "f0_hz": None,
                "voiced": None,
            }
            pitch_block = {
                "task": "monophonic_pitch",
                "status": "not_applicable",
                "reason": (
                    "Basic Pitch note events were not converted to a single F0 "
                    "because this example is not monophonic."
                ),
            }
            if example["polyphony"] == "monophonic":
                # Same centered 10 ms grid as autocorrelation and YIN.
                _frames, grid = frame_signal(audio)
                f0, voiced, polyphonic_frames = notes_to_f0(predicted["notes"], grid)
                ref_f0, _ref_voiced, ref_poly = notes_to_f0(notes, grid)
                derived = {"times_s": grid, "f0_hz": f0, "voiced": voiced, "n_polyphonic_frames": polyphonic_frames}
                if ref_poly:
                    pitch_block = {
                        "task": "monophonic_pitch",
                        "status": "not_applicable",
                        "reason": "Reference is not a single F0 on this grid.",
                    }
                else:
                    pitch_block = pitch_metrics(grid, ref_f0, grid, f0, voiced)
                    pitch_block["status"] = "ok"
                    pitch_block["source"] = (
                        "Frame F0 implied by Basic Pitch note events, sampled on the "
                        "10 ms grid. This is not a frame-level pitch tracker."
                    )
                    pitch_block["n_polyphonic_predicted_frames"] = polyphonic_frames
            return _finish(
                {
                    "notes": transcription,
                    "pitch": pitch_block,
                    "estimate": {**predicted, "derived_f0": derived},
                },
                elapsed,
                peak,
            )
        raise ValueError(f"Unknown method {method}")
    except Exception as exc:  # noqa: BLE001 — recorded per method, not hidden
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record


def load_audio_for_example(example: dict):
    return load_example_audio(example)


def notes_to_midi(notes: list[dict], tempo: float = 120.0) -> pretty_midi.PrettyMIDI:
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    instrument = pretty_midi.Instrument(program=0, name="prediction")
    for note in notes:
        instrument.notes.append(
            pretty_midi.Note(
                velocity=int(np.clip(round(float(note.get("amplitude", 0.7)) * 127), 1, 127))
                if "amplitude" in note
                else 80,
                pitch=int(note["pitch"]),
                start=float(note["start"]),
                end=float(note["end"]),
            )
        )
    midi.instruments.append(instrument)
    return midi
