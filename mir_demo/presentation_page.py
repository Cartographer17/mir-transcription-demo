"""Streamlit page for the audience view. Reads cached files only."""

from __future__ import annotations

import streamlit as st

from mir_demo.presentation import (
    ERROR_PASSAGE,
    MODELS,
    PIECES,
    SYNTH_ROOT,
    build_player_html,
    classify_notes,
    load_notes,
    load_score_row,
    notes_in_window,
    overlap_sentence,
    passage_explanation,
    piece_dir,
    slice_audio,
    spectrogram_png,
    wav_bytes,
)


def _select_error_passage() -> None:
    st.session_state.pres_piece = ERROR_PASSAGE["piece"]
    st.session_state.pres_model = ERROR_PASSAGE["model"]
    st.session_state.pres_span = (ERROR_PASSAGE["t0"], ERROR_PASSAGE["t1"])


def _init() -> None:
    params = st.query_params
    if "pres_piece" not in st.session_state:
        piece = params.get("piece", "bach_bwv850_2017")
        st.session_state.pres_piece = piece if piece in PIECES else "bach_bwv850_2017"
    if "pres_model" not in st.session_state:
        model = params.get("model", "basic_pitch")
        st.session_state.pres_model = model if model in MODELS else "basic_pitch"
    if "pres_span" not in st.session_state:
        t0 = float(params.get("t0", 0.0))
        t1 = float(params.get("t1", 25.0))
        st.session_state.pres_span = (t0, t1)


def show_presentation() -> None:
    _init()
    st.markdown(
        """
        <style>
        header {visibility: hidden;}
        footer {visibility: hidden;}
        .block-container {padding-top: 0.35rem; padding-bottom: 0.15rem; max-width: 100%;}
        [data-testid="stRadio"] [data-testid="stWidgetLabel"] p,
        [data-testid="stSlider"] [data-testid="stWidgetLabel"] p {
          font-size: 1.35rem !important;
          font-weight: 700;
        }
        [data-testid="stRadio"] label p {
          font-size: 1.25rem !important;
        }
        .stButton button {
          font-size: 1.25rem !important;
          min-height: 3.1rem;
          white-space: normal;
        }
        [data-testid="stCaptionContainer"] p {
          font-size: 1.15rem !important;
          line-height: 1.35;
        }
        h2 { font-size: 2rem !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<h2 style='font-size:2rem;margin:0 0 0.3rem 0'>From the recording to the notes</h2>", unsafe_allow_html=True)
    controls = st.columns([1.2, 1.6, 1.1])
    with controls[0]:
        st.radio(
            "Piece",
            list(PIECES),
            format_func=lambda key: PIECES[key]["short"],
            horizontal=True,
            key="pres_piece",
        )
    with controls[1]:
        st.radio(
            "Model",
            list(MODELS),
            format_func=lambda key: MODELS[key]["short"],
            horizontal=True,
            key="pres_model",
        )
    with controls[2]:
        st.button(
            "Error passage, 3.0–6.5 s",
            use_container_width=True,
            on_click=_select_error_passage,
        )
    piece_id = st.session_state.pres_piece
    model_id = st.session_state.pres_model
    st.caption(
        "Cached inference (evaluated on agent VM). This page does not run a model. "
        "MT3 and Onsets and Frames are not available as live models on this laptop."
    )
    st.caption(PIECES[piece_id]["window_note"] + " MAESTRO v3.0.0, CC BY-NC-SA 4.0, Google LLC.")
    caveat = overlap_sentence(piece_id, model_id)
    if caveat:
        st.warning(caveat)

    note_row = load_score_row(piece_id, "note_transcription", model_id)
    left, right = st.columns([2.5, 1.0], gap="small")
    with right:
        st.markdown("<div style='font-size:1.45rem;font-weight:800'>Note transcription</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div style='font-size:1.55rem;line-height:1.4'>"
            f"F1 without offsets <b>{float(note_row['f1']):.3f}</b><br>"
            f"F1 with offsets <b>{float(note_row['f1_with_offsets']):.3f}</b></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div style="font-size:1.2rem;line-height:1.45">
            <div><span style="display:inline-block;width:22px;height:14px;background:#0072B2;margin-right:6px"></span>matched, including the release</div>
            <div><span style="display:inline-block;width:22px;height:14px;background:#E69F00;margin-right:6px"></span>attack and pitch match, release does not</div>
            <div><span style="display:inline-block;width:18px;height:12px;border:2px solid #D55E00;margin-right:6px"></span>missing from the estimate</div>
            <div><span style="display:inline-block;width:22px;height:14px;background:#009E73;margin-right:6px"></span>extra estimate</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if model_id == "mt3":
            drums = int(float(note_row["n_drum_notes"]))
            st.markdown(
                f"<div style='font-size:1.25rem'>MT3 pitched-note F1, with <b>{drums}</b> spurious drum events.</div>",
                unsafe_allow_html=True,
            )
        st.markdown(
            "<div style='font-size:1.45rem;font-weight:800;margin-top:0.6rem'>Onset detection, a separate task</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div style='font-size:1.15rem'>Not ranked with the note F1 above.</div>",
            unsafe_allow_html=True,
        )
        flux = load_score_row(piece_id, "onset_detection", "spectral_flux")
        attacks = load_score_row(piece_id, "onset_detection", "basic_pitch_onsets")
        st.markdown(
            f"<div style='font-size:1.3rem;line-height:1.45'>"
            f"Spectral flux F1 <b>{float(flux['f1']):.3f}</b><br>"
            f"Basic Pitch note-start F1 <b>{float(attacks['f1']):.3f}</b></div>",
            unsafe_allow_html=True,
        )
        if (
            piece_id == ERROR_PASSAGE["piece"]
            and model_id == ERROR_PASSAGE["model"]
            and abs(st.session_state.pres_span[0] - ERROR_PASSAGE["t0"]) < 1e-6
        ):
            st.markdown("<div style='font-size:1.35rem;font-weight:800;margin-top:0.5rem'>What to point at</div>", unsafe_allow_html=True)
            st.markdown(
                f"<div style='font-size:1.15rem;line-height:1.4'>{passage_explanation()}</div>",
                unsafe_allow_html=True,
            )

    duration = 25.0
    with left:
        span = st.slider(
            "Time window (seconds from the start of the excerpt)",
            min_value=0.0,
            max_value=duration,
            step=0.1,
            key="pres_span",
        )
        t0, t1 = float(span[0]), float(span[1])
        if t1 - t0 < 0.4:
            t1 = min(duration, t0 + 0.4)
        reference, estimated = load_notes(piece_id, model_id)
        classified = classify_notes(reference, estimated)
        ref_view = notes_in_window(classified["reference"], t0, t1)
        est_view = notes_in_window(classified["estimated"], t0, t1)
        recording, rate = slice_audio(piece_dir(piece_id) / "excerpt.wav", t0, t1)
        spec = spectrogram_png(recording, rate)
        predicted = _slice_synth(piece_id, model_id, t0, t1)
        reference_synth = _slice_synth(piece_id, "reference", t0, t1)
        html_doc = build_player_html(
            wav_bytes(recording, rate),
            predicted,
            reference_synth,
            spec,
            ref_view,
            est_view,
            t0,
            t1,
        )
        st.components.v1.html(html_doc, height=630, scrolling=False)


def _slice_synth(piece_id: str, name: str, t0: float, t1: float) -> bytes | None:
    path = SYNTH_ROOT / piece_id / f"{name}.wav"
    if not path.is_file():
        return None
    audio, rate = slice_audio(path, t0, t1)
    return wav_bytes(audio, rate)
