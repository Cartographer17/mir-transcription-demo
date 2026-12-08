"""Streamlit page for the audience view. Reads cached files only."""

from __future__ import annotations

import streamlit as st

from mir_demo.scoring_explain import detail_text, interpretation
from mir_demo.presentation import (
    ERROR_PASSAGE,
    FOOTER,
    METHOD_BLURBS,
    MODELS,
    PIECES,
    SCORE_GLOSSARY,
    SCORE_SCOPE,
    SYNTH_ROOT,
    build_player_html,
    classify_notes,
    load_notes,
    load_score_row,
    notes_in_window,
    overlap_sentence,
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
        html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"] {
          color-scheme: light !important;
          background-color: #ffffff !important;
          color: #1a1a1a !important;
        }
        header {visibility: hidden; height: 0;}
        footer {visibility: hidden; height: 0;}
        .block-container {padding-top: 0.15rem; padding-bottom: 0; max-width: 100%;}
        [data-testid="stVerticalBlock"] {gap: 0.15rem !important;}
        [data-testid="stMarkdown"] > div > div {margin-bottom: 0 !important;}
        [data-testid="stRadio"] [data-testid="stWidgetLabel"] p,
        [data-testid="stSlider"] [data-testid="stWidgetLabel"] p,
        [data-testid="stRadio"] label p {font-size: 1.12rem !important; font-weight: 700;}
        .stButton button {font-size: 1.35rem !important; font-weight: 700; min-height: 3rem; padding: 0.35rem 0.8rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    top = st.columns([1.15, 1.7, 0.9])
    with top[0]:
        st.radio("Piece", list(PIECES), format_func=lambda key: PIECES[key]["short"], horizontal=True, key="pres_piece")
    with top[1]:
        st.radio("Model", list(MODELS), format_func=lambda key: MODELS[key]["short"], horizontal=True, key="pres_model")
    with top[2]:
        st.button("Error passage, 3.0–6.5 s", use_container_width=True, on_click=_select_error_passage)
    piece_id = st.session_state.pres_piece
    model_id = st.session_state.pres_model
    st.markdown(
        f"<div style='font-size:1.05rem;line-height:1.25;margin:0;color:#1a1a1a'><b>{MODELS[model_id]['short']}.</b> "
        f"{METHOD_BLURBS[model_id]}</div>",
        unsafe_allow_html=True,
    )
    caveat = overlap_sentence(piece_id, model_id)
    if caveat:
        st.markdown(
            f"<div style='font-size:1.05rem;line-height:1.25;color:#1a1a1a;background:#fff7ed'>{caveat}</div>",
            unsafe_allow_html=True,
        )

    duration = 25.0
    span = st.slider(
        "Viewing window in seconds. It does not change the scores.",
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
    recording, rate = slice_audio(piece_dir(piece_id) / "excerpt.wav", t0, t1)
    html_doc = build_player_html(
        wav_bytes(recording, rate),
        _slice_synth(piece_id, model_id, t0, t1),
        _slice_synth(piece_id, "reference", t0, t1),
        spectrogram_png(recording, rate),
        notes_in_window(classified["reference"], t0, t1),
        notes_in_window(classified["estimated"], t0, t1),
        t0,
        t1,
        MODELS[model_id]["short"],
    )
    st.components.v1.html(html_doc, height=480, scrolling=False)

    note_row = load_score_row(piece_id, "note_transcription", model_id)
    drums = ""
    if model_id == "mt3":
        drums = f" Drum events in that row: <b>{int(float(note_row['n_drum_notes']))}</b>."
    st.markdown(
        "<div style='display:flex;gap:10px;align-items:stretch'>"
        "<div style='flex:1;background:#f4f7fb;color:#1a1a1a;border-radius:8px;padding:6px 10px'>"
        f"<div style='font-size:1rem;font-weight:700;color:#1a1a1a'>Notes: pitch + onset</div>"
        f"<div style='font-size:1.45rem;font-weight:800;line-height:1.1'>F1 {float(note_row['f1']):.3f}</div>"
        f"<div style='font-size:1.05rem'>P {float(note_row['precision']):.3f} · R {float(note_row['recall']):.3f}</div>"
        "</div>"
        "<div style='flex:1;background:#f4f7fb;color:#1a1a1a;border-radius:8px;padding:6px 10px'>"
        f"<div style='font-size:1rem;font-weight:700;color:#1a1a1a'>Notes: pitch + onset + offset</div>"
        f"<div style='font-size:1.45rem;font-weight:800;line-height:1.1'>F1 {float(note_row['f1_with_offsets']):.3f}</div>"
        f"<div style='font-size:1.05rem'>P {float(note_row['precision_with_offsets']):.3f} · "
        f"R {float(note_row['recall_with_offsets']):.3f}{drums}</div>"
        "</div></div>"
        f"<div style='font-size:0.95rem;margin-top:2px;color:#1a1a1a'>{SCORE_SCOPE}</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div style="font-size:1.05rem;line-height:1.3;color:#1a1a1a">
        <span style="display:inline-block;width:22px;height:12px;background:#009E73;vertical-align:middle;margin-right:4px"></span>Correct
        <span style="display:inline-block;width:22px;height:12px;vertical-align:middle;margin:0 4px 0 10px;background:repeating-linear-gradient(135deg,#E69F00,#E69F00 3px,#7A4E00 3px,#7A4E00 4px)"></span>Correct pitch and onset, release too early or too late
        <span style="display:inline-block;width:18px;height:12px;vertical-align:middle;margin:0 4px 0 10px;border:2px solid #D55E00;background:linear-gradient(to top right,transparent 45%,#D55E00 45%,#D55E00 55%,transparent 55%),linear-gradient(to bottom right,transparent 45%,#D55E00 45%,#D55E00 55%,transparent 55%)"></span>missing
        <span style="display:inline-block;width:22px;height:12px;vertical-align:middle;margin:0 4px 0 10px;border:2px solid #0072B2;background:repeating-linear-gradient(90deg,#E8F1FA,#E8F1FA 3px,#0072B2 3px,#0072B2 4px)"></span>extra
        </div>
        """,
        unsafe_allow_html=True,
    )
    if (
        piece_id == ERROR_PASSAGE["piece"]
        and model_id == ERROR_PASSAGE["model"]
        and abs(float(st.session_state.pres_span[0]) - ERROR_PASSAGE["t0"]) < 1e-6
    ):
        st.markdown(
            "<div style='font-size:1.08rem;line-height:1.3;color:#1a1a1a'>"
            f"{ERROR_PASSAGE['n_end_early']} mismatched releases end early and {ERROR_PASSAGE['n_end_late']} end late; "
            f"MIDI pitch {ERROR_PASSAGE['example_pitch']} is released at {ERROR_PASSAGE['example_est_end']:.3f} s, "
            f"against a sustain-extended reference held to {ERROR_PASSAGE['example_ref_end']:.3f} s. "
            "This does not show whether Basic Pitch models the pedal.</div>",
            unsafe_allow_html=True,
        )
    st.markdown(
        f"<div style='font-size:1.12rem;line-height:1.28;color:#1a1a1a'>{interpretation(piece_id, model_id)}</div>",
        unsafe_allow_html=True,
    )
    with st.expander("Counts behind these sentences"):
        st.markdown(detail_text(piece_id, model_id))
        st.markdown(SCORE_GLOSSARY)
    st.markdown(
        f"<div style='font-size:1.28rem;font-weight:700;line-height:1.25;color:#1a1a1a'>{FOOTER}</div>",
        unsafe_allow_html=True,
    )


def _slice_synth(piece_id: str, name: str, t0: float, t1: float) -> bytes | None:
    path = SYNTH_ROOT / piece_id / f"{name}.wav"
    if not path.is_file():
        return None
    audio, rate = slice_audio(path, t0, t1)
    return wav_bytes(audio, rate)
