#!/usr/bin/env python3
"""Streamlit classroom demo for audio-to-note methods.

Every screen is one of three kinds of result:

- LIVE INFERENCE: computed in this process after the button press.
- CACHED GENUINE RESULT: read from outputs/ written by scripts/run_benchmarks.py.
- ILLUSTRATIVE MATH EXAMPLE: a constructed sinusoid, not a corpus score.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

from mir_demo.constants import METRICS_CSV_PATH, METRICS_PATH, PREDICTIONS_DIR, SAMPLE_RATE
from mir_demo.evaluate import run_method
from mir_demo.explain import EXPLANATIONS
from mir_demo.metrics import reference_onsets
from mir_demo.plotting import (
    plot_onsets,
    plot_piano_roll,
    plot_pitch,
    plot_spectrogram,
    plot_spectrum,
    plot_waveform,
)
from mir_demo.serialize import strip_estimates
from mir_demo.signal import direct_dft, fft_spectrum, magnitude_spectrogram, rfft_magnitude_db
from mir_demo.synthesis import load_example_audio, load_manifest

METHODS = [
    ("autocorrelation", "Autocorrelation F0"),
    ("yin", "YIN"),
    ("pyin", "pYIN (librosa)"),
    ("spectral_flux", "Spectral flux onsets"),
    ("nmf", "NMF (reconstruction, plus a naive decoder)"),
    ("basic_pitch", "Basic Pitch (official ONNX checkpoint)"),
]


def _banner(kind: str) -> None:
    styles = {
        "live": ("#14532d", "#ecfdf3", "LIVE INFERENCE"),
        "cached": ("#7c4a03", "#fff7ed", "CACHED GENUINE RESULT"),
        "illustrative": ("#1e3a8a", "#eff6ff", "ILLUSTRATIVE MATH EXAMPLE"),
    }
    fg, bg, title = styles[kind]
    detail = {
        "live": "Computed in this process when you pressed the button. Not loaded from the saved benchmark.",
        "cached": "Loaded from outputs/metrics and outputs/predictions. Not recomputed on this view.",
        "illustrative": "A constructed signal used to show the mathematics. It is not a transcription score and not a model prediction.",
    }[kind]
    st.markdown(
        f"<div style='padding:0.75rem 1rem;border-radius:8px;background:{bg};color:{fg};"
        f"border:2px solid {fg};margin-bottom:0.75rem'>"
        f"<div style='font-size:1.15rem;font-weight:800;letter-spacing:0.04em'>{title}</div>"
        f"<div style='margin-top:0.2rem'>{detail}</div></div>",
        unsafe_allow_html=True,
    )


def _player(path: Path) -> None:
    audio, sample_rate = sf.read(str(path), always_2d=False, dtype="float64")
    audio = np.asarray(audio, dtype=np.float64)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    playback = audio
    scaled = False
    if peak > 0.99:
        playback = audio / peak * 0.99
        scaled = True
    buffer = io.BytesIO()
    sf.write(buffer, playback, sample_rate, format="WAV", subtype="PCM_16")
    st.audio(buffer.getvalue(), format="audio/wav")
    if scaled:
        st.caption(
            f"Playback is peak-limited to 0.99 for the browser (file peak was {peak:.2f}). "
            "Metrics used the float32 file on disk, not this preview."
        )
    else:
        st.caption("Playback is a 16-bit copy of the float32 corpus file.")


def _show_figure(fig, filename: str) -> None:
    st.pyplot(fig, clear_figure=False)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=120)
    st.download_button(
        f"Download {filename}",
        data=buffer.getvalue(),
        file_name=filename,
        mime="image/png",
        key=f"download-{filename}-{id(fig)}",
    )
    plt.close(fig)


def _explain(key: str) -> None:
    info = EXPLANATIONS[key]
    st.markdown(f"**Input.** {info['input']}")
    st.markdown(f"**What it does.** {info['steps']}")
    st.markdown(f"**Output.** {info['output']}")
    st.markdown(f"**Suitable for.** {info['suitable']}")
    st.markdown(f"**Limitations.** {info['limitations']}")


def _load_results() -> dict | None:
    if not METRICS_PATH.is_file():
        return None
    import json

    return json.loads(METRICS_PATH.read_text())


def _find_result(payload: dict, example_id: str, method: str) -> dict | None:
    for row in payload.get("results", []):
        if row.get("example_id") == example_id and row.get("method") == method:
            return row
    return None


def _read_f0(path: Path):
    frame = pd.read_csv(path)
    return (
        frame["time_s"].to_numpy(),
        frame["f0_hz"].to_numpy(),
        frame["voiced"].to_numpy().astype(bool),
    )


def _read_notes(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    frame = pd.read_csv(path)
    notes = []
    for row in frame.itertuples(index=False):
        notes.append({"start": float(row.start_s), "end": float(row.end_s), "pitch": int(row.pitch_midi)})
    return notes


def _status_box(title: str, body: str, bad: bool = False) -> None:
    if bad:
        st.error(f"**{title}**\n\n{body}")
    else:
        st.success(f"**{title}**\n\n{body}")


def _metric_table(title: str, rows: list[tuple[str, object, str]]) -> None:
    st.markdown(f"**{title}**")
    frame = pd.DataFrame(rows, columns=["Metric", "Value", "What it measures"])
    st.dataframe(frame, hide_index=True, use_container_width=True)


def _show_saved_metrics(result: dict) -> None:
    if result.get("status") != "ok":
        _status_box("This cached run failed", result.get("error") or "No error string was saved.", bad=True)
        return
    runtime = result.get("runtime_s_excluding_model_load")
    peak = result.get("python_tracemalloc_peak_bytes")
    _status_box(
        "Execution status: ok",
        f"Runtime excluding model load: {runtime:.3f} s. "
        f"Python tracemalloc peak during the call: {peak} bytes. "
        "Tracemalloc is not whole-process RSS. "
        "Basic Pitch's ONNX load time is in the benchmark header, paid once per process, "
        "and is not added into this per-example time."
        if runtime is not None
        else "No runtime was stored.",
    )
    pitch = result.get("pitch") or {}
    if pitch.get("status") == "ok":
        _metric_table(
            "Monophonic pitch (50 cent tolerance). Not a note score.",
            [
                ("Raw pitch accuracy", pitch.get("raw_pitch_accuracy"), "mir_eval fraction of reference-voiced frames within 50 cents"),
                ("Raw chroma accuracy", pitch.get("raw_chroma_accuracy"), "Same, ignoring octave"),
                ("Overall accuracy", pitch.get("overall_accuracy"), "Pitch and voicing together"),
                ("Voicing recall", pitch.get("voicing_recall"), "Voiced reference frames called voiced"),
                ("Voicing false alarm", pitch.get("voicing_false_alarm"), "Unvoiced reference frames called voiced"),
                ("Voicing accuracy", pitch.get("voicing_accuracy"), "Frame agreement, computed here"),
                ("Median |cents| where both voiced", pitch.get("median_abs_cents_error_both_voiced"), "Not an mir_eval score"),
                ("Mean |cents| where both voiced", pitch.get("mean_abs_cents_error_both_voiced"), "Not an mir_eval score"),
            ],
        )
        if pitch.get("source"):
            st.caption(
                pitch["source"]
                + " A cents error of 0 on those frames means the note's nominal MIDI "
                "frequency matched the reference. It is not a continuous, sub-cent tracker."
            )
    elif pitch.get("status") == "not_applicable":
        st.info(pitch.get("reason"))
    onset = result.get("onset") or {}
    if onset.get("status") == "ok":
        _metric_table(
            "Onset detection (50 ms window). Not a pitch score and not a note score.",
            [
                ("Precision", onset.get("precision"), "Matched estimates / estimates"),
                ("Recall", onset.get("recall"), "Matched estimates / reference onsets"),
                ("F1", onset.get("f1"), "Harmonic mean of precision and recall"),
                ("Mean |timing error| of matches", onset.get("mean_abs_timing_error_s"), "Seconds, matched onsets only"),
                ("Reference / estimate / matched", f"{onset.get('n_reference')} / {onset.get('n_estimated')} / {onset.get('n_matched')}", "Counts"),
            ],
        )
        st.caption(
            "mir_eval returns 0 precision, 0 recall, and 0 F1 when either onset list is empty. "
            "A precision of 0 with zero estimates is that convention, not a measured false-positive rate. Use the counts."
        )
    notes = result.get("notes") or {}
    if notes.get("status") == "ok":
        with_off = notes["with_offsets"]
        without = notes["without_offsets"]
        timing = notes.get("timing_on_onset_pitch_matches") or {}
        _metric_table(
            "Note transcription. Offsets required, and offsets ignored, are separate rows.",
            [
                ("F1 with offsets", with_off.get("f1"), "Onset 50 ms, pitch 50 cents, offset max(20% of duration, 50 ms)"),
                ("Precision / recall with offsets", f"{with_off.get('precision')} / {with_off.get('recall')}", "Same match rule"),
                ("F1 without offsets", without.get("f1"), "Onset 50 ms and pitch 50 cents only"),
                ("Precision / recall without offsets", f"{without.get('precision')} / {without.get('recall')}", "Offsets ignored"),
                ("Mean |onset error| on onset+pitch matches", timing.get("mean_abs_onset_error_s"), "Seconds"),
                ("Mean |offset error| on those matches", timing.get("mean_abs_offset_error_s"), "Seconds. Can be large even when onset F1 is high"),
                ("Reference / estimate notes", f"{notes.get('n_reference')} / {notes.get('n_estimated')}", "Counts"),
            ],
        )
        if notes.get("caveat"):
            st.warning(notes["caveat"])
        st.caption(
            "Basic Pitch transcribes notes. It does not separate instrument sources "
            "and it does not assign a General MIDI program, so instrument assignment is not scored."
        )
    nmf = result.get("nmf") or {}
    if nmf.get("status") == "ok":
        _metric_table(
            "NMF reconstruction. This is the factorization score.",
            [
                ("Relative Frobenius error", nmf.get("relative_frobenius"), "||V − WH||_F / ||V||_F at rank 8"),
                ("sklearn reconstruction error", nmf.get("sklearn_reconstruction_err"), "Absolute Frobenius residual"),
                ("Iterations / converged", f"{nmf.get('n_iter')} / {nmf.get('converged')}", "max_iter is 400"),
            ],
        )
        if nmf.get("rank_sweep"):
            st.markdown("**Rank sweep, reconstruction only** (A1 and B1). Not a transcription curve.")
            st.dataframe(pd.DataFrame(nmf["rank_sweep"]), hide_index=True, use_container_width=True)


def _show_prediction_plots(example: dict, method: str, audio: np.ndarray) -> None:
    directory = PREDICTIONS_DIR / example["id"]
    if method in {"autocorrelation", "yin", "pyin"}:
        path = directory / f"{method}_f0.csv"
        if path.is_file():
            times, f0, voiced = _read_f0(path)
            from mir_demo.metrics import notes_to_f0

            ref, _voiced, _poly = notes_to_f0(example["notes"], times)
            _show_figure(
                plot_pitch(times, f0, voiced, times, ref, f"{example['id']} {method}"),
                f"{example['id']}_{method}_pitch.png",
            )
    if method == "basic_pitch":
        derived = directory / "basic_pitch_note_derived_f0.csv"
        if derived.is_file() and example["polyphony"] == "monophonic":
            times, f0, voiced = _read_f0(derived)
            from mir_demo.metrics import notes_to_f0

            ref, _flag, _poly = notes_to_f0(example["notes"], times)
            _show_figure(
                plot_pitch(times, f0, voiced, times, ref, "F0 implied by Basic Pitch notes"),
                f"{example['id']}_basic_pitch_derived_f0.png",
            )
        notes = _read_notes(directory / "basic_pitch_notes.csv")
        _show_figure(
            plot_piano_roll(example["notes"], notes, "Reference and Basic Pitch", example["midi_end_s"] + 0.5),
            f"{example['id']}_basic_pitch_roll.png",
        )
    if method == "spectral_flux":
        onset_path = directory / "spectral_flux_onsets.csv"
        # The flux curve itself is not in the CSV. Recompute the curve for the
        # drawing only, and mark that the onset times come from the saved file.
        from mir_demo.onset import spectral_flux_onsets

        estimate = spectral_flux_onsets(audio)
        saved = []
        if onset_path.is_file():
            saved = pd.read_csv(onset_path)["onset_s"].to_numpy()
        st.caption(
            "The onset markers are the saved benchmark times. The flux curve is redrawn "
            "with the same function so the figure has a shape; it is not a second measurement."
        )
        _show_figure(
            plot_onsets(estimate["times_s"], estimate["flux"], saved, reference_onsets(example["notes"]), "Spectral flux"),
            f"{example['id']}_spectral_flux.png",
        )
    if method == "nmf":
        notes = _read_notes(directory / "nmf_notes.csv")
        st.caption("Piano roll of the naive decoder only. The NMF score is the reconstruction error above, not this picture.")
        _show_figure(
            plot_piano_roll(example["notes"], notes, "Reference and naive NMF decoder", example["midi_end_s"] + 0.5),
            f"{example['id']}_nmf_decoder_roll.png",
        )


def _signal_views(example: dict, audio: np.ndarray, sample_rate: int) -> None:
    st.subheader("Signal, before any decision")
    _explain("stft")
    _player(ROOT / example["audio"])
    _show_figure(plot_waveform(audio, sample_rate, f"{example['id']} waveform"), f"{example['id']}_waveform.png")
    magnitude, freqs, times = magnitude_spectrogram(audio)
    _show_figure(
        plot_spectrogram(magnitude, times, freqs, f"{example['id']} spectrogram"),
        f"{example['id']}_spectrogram.png",
    )
    frame_index = st.slider("Spectrum frame", 0, max(0, times.shape[0] - 1), min(20, max(0, times.shape[0] - 1)))
    # One frame of the selected recording. This check is not the page's result type.
    st.markdown(
        "**Frame spectrum.** This DFT-versus-FFT check is an illustrative calculation "
        "on one frame of the selected recording. It is not the cached or live transcription score below."
    )
    _explain("dft")
    start = int(round(times[frame_index] * sample_rate))
    frame = audio[start : start + 2048]
    if frame.shape[0] == 2048:
        direct = direct_dft(frame[:64])
        fast = fft_spectrum(frame[:64])
        st.caption(
            f"On the first 64 samples of this frame, max |DFT − FFT| = {np.max(np.abs(direct - fast)):.2e}. "
            "That checks the implementation. It is not a transcription metric."
        )
        spec_freqs, spec_db = rfft_magnitude_db(frame, sample_rate)
        _show_figure(plot_spectrum(spec_freqs, spec_db, f"Spectrum at {times[frame_index]:.2f} s"), "frame_spectrum.png")


def _illustrative() -> None:
    _banner("illustrative")
    st.header("A sum of two sinusoids")
    _explain("dft")
    sample_rate = SAMPLE_RATE
    times = np.arange(int(sample_rate * 1.0)) / sample_rate
    signal = 0.4 * np.sin(2 * np.pi * 440 * times) + 0.2 * np.sin(2 * np.pi * 660 * times)
    frame = signal[:256]
    direct = direct_dft(frame)
    fast = fft_spectrum(frame)
    error = float(np.max(np.abs(direct - fast)))
    st.write(
        f"Max absolute difference between the direct DFT and `numpy.fft.fft` "
        f"on a 256-sample frame: **{error:.3e}**."
    )
    st.caption("This number checks two implementations of one transform. It is not an accuracy against MIDI.")
    freqs, db = rfft_magnitude_db(signal[:2048], sample_rate)
    _show_figure(plot_spectrum(freqs, db, "Spectrum of 440 Hz + 660 Hz"), "illustrative_spectrum.png")
    # A tone that steps from 440 to 660, so the spectrogram shows time and the spectrum does not.
    stepped = np.concatenate(
        [
            0.4 * np.sin(2 * np.pi * 440 * times),
            0.4 * np.sin(2 * np.pi * 660 * times),
        ]
    )
    magnitude, spec_freqs, spec_times = magnitude_spectrogram(stepped)
    _explain("stft")
    _show_figure(
        plot_spectrogram(magnitude, spec_times, spec_freqs, "Spectrogram of 440 Hz, then 660 Hz"),
        "illustrative_spectrogram.png",
    )
    st.info(
        "The spectrum of a single frame cannot show the step. The spectrogram can. "
        "Neither one writes a MIDI note. That is why the later methods exist."
    )


def _compare(payload: dict | None) -> None:
    _banner("cached")
    st.header("Comparisons that share a task")
    st.markdown(
        "Each table is one task. Raw pitch accuracy is not onset F1, and onset F1 is not note F1. "
        "The NMF decoder is not in the Basic Pitch table. These are synthetic FluidSynth clips, "
        "not a public benchmark such as MAESTRO."
    )
    if payload is None or not METRICS_CSV_PATH.is_file():
        st.error(
            "Cached metrics are missing (outputs/metrics/results.json). "
            "Restore that file from the repository. Do not run the full benchmark during the talk."
        )
        return
    frame = pd.read_csv(METRICS_CSV_PATH)
    task = st.selectbox(
        "Task",
        [
            "monophonic_pitch",
            "onset_detection",
            "note_transcription",
            "spectrogram_factorization",
            "runtime",
        ],
    )
    subset = frame[frame["task"] == task].copy()
    if task == "note_transcription":
        st.caption(
            "Rows whose note mentions the naive decoder are not Basic Pitch. "
            "Do not average them together."
        )
    st.dataframe(subset, hide_index=True, use_container_width=True)
    csv_bytes = subset.to_csv(index=False).encode()
    st.download_button("Download this table", data=csv_bytes, file_name=f"{task}.csv", mime="text/csv")
    hardware = payload.get("hardware") or {}
    st.caption(
        f"Machine that wrote the cache: {hardware.get('platform')} | "
        f"Python {hardware.get('python')} | CPU {hardware.get('cpu_model')} "
        f"x{hardware.get('cpu_count')} | MemTotal {hardware.get('memtotal_kb')} kB. "
        f"{hardware.get('timing_scope')}"
    )


def _live_or_cached(kind: str) -> None:
    try:
        manifest = load_manifest()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return
    examples = manifest["examples"]
    labels = {item["id"]: f"{item['id']}  —  {item['description'][:80]}" for item in examples}
    example_ids = [item["id"] for item in examples]
    requested_example = st.query_params.get("example", example_ids[0])
    example_index = example_ids.index(requested_example) if requested_example in example_ids else 0
    example_id = st.sidebar.selectbox(
        "Example",
        example_ids,
        index=example_index,
        format_func=lambda key: labels[key],
    )
    example = next(item for item in examples if item["id"] == example_id)
    method_ids = [key for key, _label in METHODS]
    requested_method = st.query_params.get("method", method_ids[0])
    method_index = method_ids.index(requested_method) if requested_method in method_ids else 0
    method_key = st.sidebar.selectbox(
        "Method",
        method_ids,
        index=method_index,
        format_func=lambda key: dict(METHODS)[key],
    )
    st.sidebar.caption(example["description"])
    if example.get("noise_snr_db_target") is not None:
        st.sidebar.caption(
            f"Target SNR {example['noise_snr_db_target']} dB, "
            f"measured {example['noise_snr_db_measured']:.4f} dB. "
            "White Gaussian noise. The mixture was not re-normalized."
        )
    audio, sample_rate = load_example_audio(example)
    _banner(kind)
    st.header(dict(METHODS)[method_key])
    _explain(method_key)
    _signal_views(example, audio, sample_rate)
    st.subheader("This method")
    if kind == "cached":
        payload = _load_results()
        if payload is None:
            st.error(
                "Cached results file is missing (outputs/metrics/results.json). "
                "Restore it from the repository. Do not run the full benchmark during the talk."
            )
            return
        result = _find_result(payload, example_id, method_key)
        if result is None:
            st.error(f"No saved row for {example_id} / {method_key}.")
            return
        _show_saved_metrics(result)
        _show_prediction_plots(example, method_key, audio)
        return

    st.caption("Press the button to run this method on the selected file. The comparison tab stays on the saved benchmark.")
    if st.button("Run live inference", type="primary"):
        session = None
        if method_key == "basic_pitch":
            from mir_demo.basic_pitch_runner import BasicPitchSession
            from mir_demo.constants import BASIC_PITCH_ONNX

            with st.spinner("Loading the ONNX checkpoint (once per session) and running predict..."):
                if "bp_session" not in st.session_state:
                    st.session_state["bp_session"] = BasicPitchSession(BASIC_PITCH_ONNX)
                session = st.session_state["bp_session"]
                record = run_method(
                    example,
                    method_key,
                    audio,
                    sample_rate,
                    basic_pitch=session,
                    audio_path=ROOT / example["audio"],
                )
        else:
            with st.spinner("Running..."):
                record = run_method(example, method_key, audio, sample_rate, audio_path=ROOT / example["audio"])
        st.session_state["live_record"] = strip_estimates(record)
        st.session_state["live_key"] = (example_id, method_key)
        # Keep arrays for the plots of this run only.
        st.session_state["live_estimate"] = {
            "notes": (record.get("estimate") or {}).get("notes"),
            "onset_times_s": (record.get("estimate") or {}).get("onset_times_s"),
            "flux": (record.get("estimate") or {}).get("flux"),
            "times_s": (record.get("estimate") or {}).get("times_s"),
            "f0_hz": (record.get("estimate") or {}).get("f0_hz"),
            "voiced": (record.get("estimate") or {}).get("voiced"),
            "derived_f0": (record.get("estimate") or {}).get("derived_f0"),
        }
    if st.session_state.get("live_key") != (example_id, method_key):
        st.info("No live run yet for this example and method.")
        return
    result = st.session_state["live_record"]
    _show_saved_metrics(result)
    estimate = st.session_state.get("live_estimate") or {}
    if estimate.get("f0_hz") is not None and method_key in {"autocorrelation", "yin", "pyin"}:
        from mir_demo.metrics import notes_to_f0

        ref, _flag, _poly = notes_to_f0(example["notes"], estimate["times_s"])
        _show_figure(
            plot_pitch(estimate["times_s"], estimate["f0_hz"], estimate["voiced"], estimate["times_s"], ref, "Live pitch track"),
            "live_pitch.png",
        )
    if method_key == "spectral_flux" and estimate.get("flux") is not None:
        _show_figure(
            plot_onsets(
                estimate["times_s"],
                estimate["flux"],
                estimate["onset_times_s"],
                reference_onsets(example["notes"]),
                "Live spectral flux",
            ),
            "live_flux.png",
        )
    if estimate.get("notes") is not None and method_key in {"basic_pitch", "nmf"}:
        title = "Live Basic Pitch" if method_key == "basic_pitch" else "Live naive NMF decoder"
        _show_figure(
            plot_piano_roll(example["notes"], estimate["notes"], title, example["midi_end_s"] + 0.5),
            "live_roll.png",
        )


def _num(value) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}"


def _show_workflow() -> None:
    """Sections 9–10: audio, spectrogram, a feature, then notes and a MIDI file."""
    import json
    st.markdown(
        "Continuous audio is analyzed, then turned into notes. The MIDI file is what a "
        "separate symbolic tool, such as the MIDI symmetry application, could read. "
        "That application is not part of this demo."
    )
    example_id = "A1_scale_piano"
    audio_path = ROOT / "data" / "audio" / f"{example_id}.wav"
    audio, sample_rate = sf.read(str(audio_path), always_2d=False, dtype="float64")
    _player(audio_path)
    _show_figure(plot_waveform(np.asarray(audio), int(sample_rate), "1. Waveform"), "workflow_waveform.png")
    magnitude, freqs, times = magnitude_spectrogram(np.asarray(audio))
    _show_figure(plot_spectrogram(magnitude, times, freqs, "2. Spectrogram"), "workflow_spectrogram.png")
    onset_payload = json.loads((ROOT / "outputs/metrics/comparisons/onset_comparison.json").read_text())
    row = next(item for item in onset_payload["rows"] if item["example_id"] == example_id)
    fig, axis = plt.subplots(figsize=(9, 2.8))
    axis.plot(row["flux_times_s"], row["flux"], color="#1f4e79", linewidth=0.7)
    axis.plot(row["spectral_flux_onsets_s"], np.full(len(row["spectral_flux_onsets_s"]), max(row["flux"]) * 0.9), "v", color="#c45c26")
    axis.set_xlabel("Time (s)")
    axis.set_title("3. Spectral-flux onsets, a feature, not yet MIDI")
    _show_figure(fig, "workflow_flux.png")
    pipe = json.loads((ROOT / "outputs/metrics/comparisons/monophonic_pipeline.json").read_text())
    notes = next(item for item in pipe["rows"] if item["example_id"] == example_id)
    manifest = load_manifest()
    example = next(item for item in manifest["examples"] if item["id"] == example_id)
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.2), sharex=True)
    from mir_demo.plotting import _draw_roll

    _draw_roll(axes[0], example["notes"], "#1f4e79")
    _draw_roll(axes[1], notes["basic_pitch_notes"], "#c45c26")
    axes[0].set_title("4. Reference MIDI")
    axes[1].set_title("5. Basic Pitch notes, cached")
    _show_figure(fig, "workflow_notes.png")
    midi_path = ROOT / "outputs" / "predictions" / example_id / "basic_pitch.mid"
    if midi_path.is_file():
        st.download_button(
            "Download the cached Basic Pitch MIDI",
            data=midi_path.read_bytes(),
            file_name="A1_scale_piano_basic_pitch.mid",
            mime="audio/midi",
        )
        st.caption("This MIDI is a cached genuine transcription, not a new live run.")


def _mt3_lines(frame: pd.DataFrame) -> None:
    """Print pitched F1 and the drum count from the same row."""
    if "n_drum_notes" not in frame.columns or "f1_without_offsets" not in frame.columns:
        return
    lines = []
    for _, row in frame.iterrows():
        drums = int(row["n_drum_notes"])
        f1 = float(row["f1_without_offsets"])
        lines.append(
            f"{row['example_id']}: pitched F1 {f1:.3f} with {drums} spurious drum events"
        )
    if lines:
        st.markdown("**MT3 pitched-note F1, with drum events on the same line**")
        st.text("\n".join(lines))


def _show_joined(filename: str) -> None:
    path = ROOT / "outputs" / "metrics" / "like_for_like" / filename
    if not path.is_file():
        return
    frame = pd.read_csv(path)
    st.markdown("**Joined table. MT3 rows are cached VM output, not a live laptop model.**")
    st.caption(
        "Same reference notes and the same mir_eval note tolerances. "
        "The 30 ms onset merge is not applied here. "
        "Basic Pitch still uses its 127.7 ms minimum inside the decoder. "
        "The pipeline and the NMF decoder drop notes under 50 ms. MT3 was not filtered. "
        "n_drum_notes is 0 for every method except MT3, which can emit a drum channel. "
        "A1 at 0 dB is the row to read with the drum count, not the F1 alone. "
        "Onsets and Frames, when present, was scored with the same note function on the piano clips only. "
        "Its runtime_s is start-to-written in the official script, and that interval includes a checkpoint restore."
    )
    mt3 = frame[frame["method"] == "mt3"] if "method" in frame.columns else frame.iloc[0:0]
    _mt3_lines(mt3)
    st.dataframe(frame, hide_index=True, use_container_width=True)
    figure = ROOT / "outputs" / "slides" / "mt3_pitched_f1_and_drum_counts.png"
    if figure.is_file() and not mt3.empty:
        st.image(str(figure))


def _new_comparisons() -> None:
    """Cached like-for-like results. This is not the reviewed baseline and not the talk path."""
    st.markdown(
        "<div style='padding:0.75rem 1rem;border-radius:8px;background:#fff7ed;color:#7c4a03;"
        "border:2px solid #7c4a03;margin-bottom:0.75rem'>"
        "<div style='font-size:1.05rem;font-weight:800'>NEW COMPARISON — not yet independently reviewed</div>"
        "<div>CACHED GENUINE RESULT of <code>scripts/run_comparisons.py</code>. "
        "These files are not <code>outputs/metrics/results.json</code>. "
        "This page does not recompute anything.</div></div>",
        unsafe_allow_html=True,
    )
    onset_csv = ROOT / "outputs" / "metrics" / "comparisons" / "onset_comparison.csv"
    if not onset_csv.is_file():
        st.error(
            "Comparison files are not in this clone. They are optional. "
            "The cached talk path does not need them."
        )
        return
    import json

    st.caption(
        "Grouped by the musical feature being retrieved. FFT, YIN, and NMF are not complete "
        "audio-to-MIDI systems. The pYIN-plus-flux pipeline and the naive NMF decoder are. "
        "Basic Pitch is a trained note model. It does not separate instruments."
    )
    task = st.selectbox(
        "Retrieved musical feature",
        [
            "Workflow: audio to notes",
            "Pitch",
            "Onsets",
            "Monophonic notes",
            "Polyphonic notes",
            "Multi-instrument notes",
            "Real recorded music",
        ],
    )
    if task == "Workflow: audio to notes":
        _show_workflow()
    elif task == "Onsets":
        _show_onset_comparison(json.loads((ROOT / "outputs/metrics/comparisons/onset_comparison.json").read_text()))
    elif task == "Monophonic notes":
        _show_pipeline_comparison(json.loads((ROOT / "outputs/metrics/comparisons/monophonic_pipeline.json").read_text()))
        _show_joined("monophonic_notes.csv")
    elif task == "Pitch":
        frame = pd.read_csv(ROOT / "outputs/metrics/comparisons/monophonic_pitch.csv")
        st.caption(
            "Recomputed from the reviewed baseline pitch CSVs. Runtimes were not re-measured. "
            "Basic Pitch's frequency is the nominal MIDI pitch of its notes, not a continuous F0."
        )
        st.dataframe(frame, hide_index=True, use_container_width=True)
        st.image(str(ROOT / "outputs/metrics/comparisons/monophonic_pitch_vs_noise.png"))
    elif task == "Polyphonic notes":
        frame = pd.read_csv(ROOT / "outputs/metrics/comparisons/nmf_vs_basic_pitch.csv")
        frame = frame[frame["example_id"].astype(str).str.startswith("B")]
        st.warning(
            "The NMF column is this repository's naive loudest-bin decoder. "
            "It is not a published transcription system and it is not the monophonic pipeline."
        )
        st.dataframe(frame, hide_index=True, use_container_width=True)
        st.image(str(ROOT / "outputs/metrics/comparisons/nmf_note_f1_vs_noise.png"))
        _show_joined("polyphonic_piano_notes.csv")
    elif task == "Multi-instrument notes":
        frame = pd.read_csv(ROOT / "outputs/metrics/comparisons/nmf_vs_basic_pitch.csv")
        frame = frame[frame["example_id"].astype(str).str.startswith("C")]
        st.caption(
            "Instrument-agnostic note scores for the naive NMF decoder and Basic Pitch. "
            "Neither of those two assigns a General MIDI program."
        )
        st.dataframe(frame, hide_index=True, use_container_width=True)
        mt3_csv = ROOT / "outputs" / "metrics" / "neural_models" / "mt3" / "scores.csv"
        if mt3_csv.is_file():
            mt3 = pd.read_csv(mt3_csv)
            mt3 = mt3[mt3["example_id"].astype(str).str.startswith("C")]
            st.markdown("**MT3, a separate cached run. Not the reviewed baseline. Not Onsets and Frames.**")
            st.caption(
                "Pitched-note F1 leaves drum hits out. Read n_drum_notes on the same row. "
                "Program-aware F1 also requires the General MIDI program. "
                "This table is cached VM output. ./start.sh does not load MT3."
            )
            _mt3_lines(mt3)
            st.markdown(
                "On clean C1 the reference is acoustic piano (program 0) and acoustic bass "
                "(program 32). Four MT3 bass estimates are one octave higher than written. "
                "Three of those use program 33, electric bass (finger), instead of acoustic bass. "
                "One uses program 32 and is still an octave high. Those four are the "
                "octave-heuristic estimates. The opening piano note and the opening bass note are missing."
            )
            st.markdown(
                "On clean C2 the reference is piano and flute (program 73). MT3 also writes "
                "program 66, tenor sax, on pitches that sit on the flute line. Those notes "
                "can match when the program is ignored and fail when it is required. "
                "That is why the program-aware F1 is lower than the instrument-agnostic F1."
            )
            st.dataframe(mt3, hide_index=True, use_container_width=True)
    elif task == "Real recorded music":
        _show_real_recordings()


def _show_real_recordings() -> None:
    """Cached MAESTRO excerpts. Not the synthetic talk page and not one leaderboard."""
    import json

    root = ROOT / "outputs" / "real_audio"
    scores_path = root / "scores.csv"
    st.markdown(
        "<div style='padding:0.75rem 1rem;border-radius:8px;background:#e8f5e9;color:#1b5e20;"
        "border:2px solid #1b5e20;margin-bottom:0.75rem'>"
        "<div style='font-size:1.05rem;font-weight:800'>REAL RECORDING — not the controlled synthetic corpus</div>"
        "<div>Cached MAESTRO excerpts. Onset F1 and note F1 stay in separate tables.</div></div>",
        unsafe_allow_html=True,
    )
    if not scores_path.is_file():
        st.info("Real-recording files are not in this clone. The synthetic talk path does not need them.")
        return
    scores = pd.read_csv(scores_path)
    excerpt_id = st.selectbox("Excerpt", sorted(scores["excerpt_id"].unique()), key="real-excerpt")
    excerpt_dir = root / excerpt_id
    provenance = json.loads((excerpt_dir / "provenance.json").read_text())
    st.markdown(f"**{provenance['composer']} — {provenance['title']} ({provenance['year']})**")
    st.caption(
        f"MAESTRO {provenance['dataset_version']} {provenance['split']} split. "
        f"Nominal interval {provenance['nominal_interval_s'][0]:.0f}–"
        f"{provenance['nominal_interval_s'][1]:.0f} s. {provenance['attribution']}"
    )
    st.audio(str(excerpt_dir / "excerpt.wav"))
    spectrogram = excerpt_dir / "figures" / "spectrogram.png"
    if spectrogram.is_file():
        st.image(str(spectrogram))
    st.markdown("**Onset detection.** Spectral flux, and Basic Pitch note starts used only as onset times. Not a note score.")
    onset = scores[(scores["excerpt_id"] == excerpt_id) & (scores["category"] == "onset_detection")]
    st.dataframe(onset, hide_index=True, use_container_width=True)
    onset_fig = excerpt_dir / "figures" / "onset_f1.png"
    if onset_fig.is_file():
        st.image(str(onset_fig))
    st.markdown(
        "**Note transcription.** Naive NMF decoder, Basic Pitch, Onsets and Frames, and MT3. "
        "Onsets and Frames is a piano model, which matches these piano excerpts. "
        "With-offset F1 uses sustain-extended reference offsets."
    )
    notes = scores[(scores["excerpt_id"] == excerpt_id) & (scores["category"] == "note_transcription")]
    mt3 = notes[notes["method"] == "mt3"]
    if not mt3.empty:
        row = mt3.iloc[0]
        st.markdown(
            f"**MT3 pitched-note F1 {float(row['f1']):.3f} without offsets, "
            f"{float(row['f1_with_offsets']):.3f} with offsets, "
            f"with {int(float(row['n_drum_notes']))} spurious drum events.** "
            f"Program-aware F1 without offsets: {float(row['program_aware_f1_without_offsets']):.3f}."
        )
    st.dataframe(notes, hide_index=True, use_container_width=True)
    note_fig = excerpt_dir / "figures" / "note_f1.png"
    if note_fig.is_file():
        st.image(str(note_fig))
    method = st.selectbox(
        "Piano roll",
        ["nmf_naive_decoder", "basic_pitch", "onsets_and_frames", "mt3"],
        key="real-roll",
    )
    roll = excerpt_dir / "figures" / f"pianoroll_{method}.png"
    if roll.is_file():
        st.image(str(roll))
        st.caption("Green: onset and offset match. Orange: onset and pitch match, offset does not. Red: missed reference note. Blue: extra estimate.")
    overlap = excerpt_dir / "overlap.json"
    if overlap.is_file():
        st.markdown("**Training overlap, from the papers and the dataset splits. Not a guess about a number.**")
        st.json(json.loads(overlap.read_text()))


def _show_onset_comparison(payload: dict) -> None:
    st.caption(payload["merge_rule"])
    labels = [row["example_id"] for row in payload["rows"]]
    example_id = st.selectbox("Clip", labels, key="onset-clip")
    row = next(item for item in payload["rows"] if item["example_id"] == example_id)
    left, right = st.columns(2)
    with left:
        st.markdown("**Spectral flux**")
        st.write(
            f"F1 {_num(row['spectral_flux']['f1'])}, "
            f"precision {_num(row['spectral_flux']['precision'])}, "
            f"recall {_num(row['spectral_flux']['recall'])}, "
            f"mean |timing| {_num(row['spectral_flux']['mean_abs_timing_error_s'])} s, "
            f"runtime {_num(row['spectral_flux_runtime_s'])} s"
        )
        st.write(
            f"Missed {row['spectral_flux_errors']['n_missed']}, "
            f"extra {row['spectral_flux_errors']['n_extra']}, "
            f"shifted > 10 ms {row['spectral_flux_errors']['n_shifted']}"
        )
    with right:
        st.markdown("**Basic Pitch note starts, merged**")
        st.write(
            f"F1 {_num(row['basic_pitch']['f1'])}, "
            f"precision {_num(row['basic_pitch']['precision'])}, "
            f"recall {_num(row['basic_pitch']['recall'])}, "
            f"mean |timing| {_num(row['basic_pitch']['mean_abs_timing_error_s'])} s, "
            f"predict runtime {_num(row['basic_pitch_predict_runtime_s'])} s"
        )
        st.write(
            f"Missed {row['basic_pitch_errors']['n_missed']}, "
            f"extra {row['basic_pitch_errors']['n_extra']}, "
            f"shifted > 10 ms {row['basic_pitch_errors']['n_shifted']}. "
            f"Raw note attacks before the merge: {row['n_basic_pitch_notes']}."
        )
    fig, axis = plt.subplots(figsize=(9, 3.2))
    axis.plot(row["flux_times_s"], row["flux"], color="#1f4e79", linewidth=0.7, label="Flux")
    for index, stamp in enumerate(row["reference_onsets_s"]):
        axis.axvline(stamp, color="#2e7d32", linestyle="--", alpha=0.45, label="Reference" if index == 0 else None)
    axis.plot(row["spectral_flux_onsets_s"], np.full(len(row["spectral_flux_onsets_s"]), max(row["flux"]) * 0.92), "v", color="#c45c26", label="Spectral flux")
    axis.plot(row["basic_pitch_onsets_s"], np.full(len(row["basic_pitch_onsets_s"]), max(row["flux"]) * 0.78), "o", color="#1d4ed8", label="Basic Pitch")
    axis.legend(fontsize=8)
    axis.set_xlabel("Time (s)")
    _show_figure(fig, f"{example_id}_onset_comparison.png")
    st.image(str(ROOT / "outputs/metrics/comparisons/onset_f1_vs_noise.png"))


def _show_pipeline_comparison(payload: dict) -> None:
    st.caption(payload["pipeline_rule"])
    labels = [row["example_id"] for row in payload["rows"]]
    example_id = st.selectbox("Monophonic clip", labels, key="pipe-clip")
    row = next(item for item in payload["rows"] if item["example_id"] == example_id)
    left, right = st.columns(2)
    for column, title, block, runtime in (
        (left, "pYIN + spectral flux", row["pipeline"], row["pipeline_runtime_s"]),
        (right, "Basic Pitch", row["basic_pitch"], row["basic_pitch_predict_runtime_s"]),
    ):
        with column:
            st.markdown(f"**{title}**")
            st.write(
                f"F1 without offsets {_num(block['without_offsets']['f1'])}, "
                f"F1 with offsets {_num(block['with_offsets']['f1'])}, "
                f"mean |onset| {_num(block['timing_on_onset_pitch_matches']['mean_abs_onset_error_s'])} s, "
                f"mean |offset| {_num(block['timing_on_onset_pitch_matches']['mean_abs_offset_error_s'])} s, "
                f"runtime {_num(runtime)} s"
            )
    notes_key = "pipeline_notes"
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.2), sharex=True)
    from mir_demo.plotting import _draw_roll

    manifest = load_manifest()
    example = next(item for item in manifest["examples"] if item["id"] == example_id)
    _draw_roll(axes[0], example["notes"], "#1f4e79")
    _draw_roll(axes[1], row[notes_key], "#6b4f2a")
    _draw_roll(axes[2], row["basic_pitch_notes"], "#c45c26")
    axes[0].set_title("Reference")
    axes[1].set_title("pYIN + spectral flux")
    axes[2].set_title("Basic Pitch")
    axes[2].set_xlabel("Time (s)")
    _show_figure(fig, f"{example_id}_pipeline_rolls.png")
    st.write("Missed and extra notes use onset and pitch only (offsets ignored).")
    st.write("Pipeline:", row["pipeline_errors"])
    st.write("Basic Pitch:", row["basic_pitch_errors"])
    st.image(str(ROOT / "outputs/metrics/comparisons/monophonic_note_f1_vs_noise.png"))


def _method_comparisons(section: str) -> None:
    """One page for the saved numerical demos. The classroom view is separate."""
    st.markdown("## Method comparisons")
    st.caption(
        "Cached numbers from this repository. Different tasks stay in different sections. "
        "Basic Pitch transcribes pitches and times. It does not separate instruments."
    )
    sections = ["Overview", "Example and method", "Compare saved results", "New comparisons"]
    if section not in sections:
        section = "Overview"
    choice = st.selectbox("Section", sections, index=sections.index(section), key="comparison_section")
    if choice == "Overview":
        st.markdown(
            """
            <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;color:#1a1a1a">
              <div style="background:#f4f7fb;color:#1a1a1a;border-radius:8px;padding:12px 14px">
                <div style="font-size:1.15rem;font-weight:800;color:#1a1a1a">Example and method</div>
                <div style="color:#1a1a1a">One cached clip. Pitch, onsets, and notes stay in separate scores.</div>
              </div>
              <div style="background:#f4f7fb;color:#1a1a1a;border-radius:8px;padding:12px 14px">
                <div style="font-size:1.15rem;font-weight:800;color:#1a1a1a">Compare saved results</div>
                <div style="color:#1a1a1a">The reviewed baseline tables. Not a new run.</div>
              </div>
              <div style="background:#f4f7fb;color:#1a1a1a;border-radius:8px;padding:12px 14px">
                <div style="font-size:1.15rem;font-weight:800;color:#1a1a1a">New comparisons</div>
                <div style="color:#1a1a1a">Onset detection, monophonic and polyphonic notes, and the MAESTRO excerpts.</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return
    if choice == "Compare saved results":
        _compare(_load_results())
        return
    if choice == "New comparisons":
        _new_comparisons()
        return
    from mir_demo.synthesis import soundfont_report

    font = soundfont_report()
    if font["regeneration"] != "available":
        st.warning(font["message"])
    mode_options = ["Cached genuine results", "Live inference", "Illustrative math example"]
    mode_from_url = {"cached": 0, "live": 1, "illustrative": 2}.get(st.query_params.get("mode", "cached"), 0)
    mode_label = st.radio("What kind of result is on screen?", mode_options, index=mode_from_url, horizontal=True)
    st.caption("Startup on the laptop, after setup: `./start.sh`")
    if mode_label == "Illustrative math example":
        _illustrative()
        return
    _live_or_cached("live" if mode_label == "Live inference" else "cached")


def _force_light_theme() -> None:
    st.markdown(
        """
        <style>
        html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"],
        [data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="stBottom"] {
          color-scheme: light !important;
        }
        [data-testid="stAppViewContainer"], [data-testid="stMain"] {
          background-color: #ffffff !important;
          color: #1a1a1a !important;
        }
        [data-testid="stExpander"], [data-testid="stDataFrame"] {
          color-scheme: light;
          color: #1a1a1a;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="MIR transcription demo", layout="wide")
    _force_light_theme()
    page_options = ["Audio-to-MIDI Demo", "Method Comparisons"]
    query = st.query_params.get("page")
    page_index = 1 if query in {"compare", "new", "comparisons"} else 0
    page = st.sidebar.radio("Page", page_options, index=page_index)
    if page == "Audio-to-MIDI Demo":
        from mir_demo.presentation_page import show_presentation

        show_presentation()
        return
    section = {"compare": "Compare saved results", "new": "New comparisons"}.get(query, "Overview")
    _method_comparisons(section)


main()
