"""Streamlit page for the audience view. Reads cached files only."""

from __future__ import annotations

import streamlit as st

from mir_demo.scoring_explain import (
    MATCH_RULE,
    OFFSET_RULE,
    SCORE_SCOPE_SENTENCE,
    example_text,
)
from mir_demo.software_used import SOFTWARE_GROUPS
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
        header {visibility: hidden; height: 0;}
        footer {visibility: hidden; height: 0;}
        [data-testid="stSidebar"] {display: none;}
        [data-testid="stSidebarCollapsedControl"] {display: none;}
        [data-testid="collapsedControl"] {display: none;}
        .block-container {padding-top: 0.2rem; padding-bottom: 0; max-width: 100%;}
        [data-testid="stVerticalBlock"] {gap: 0.2rem !important;}
        [data-testid="stMarkdown"] > div > div {margin-bottom: 0 !important;}
        [data-testid="stRadio"] [data-testid="stWidgetLabel"] p,
        [data-testid="stSlider"] [data-testid="stWidgetLabel"] p,
        [data-testid="stRadio"] label p,
        .stButton button {
          font-size: 1.15rem !important;
          font-weight: 700;
        }
        .stButton button {min-height: 2.2rem; padding: 0.15rem 0.7rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    top = st.columns([1.15, 1.7, 0.9])
    with top[0]:
        st.radio("1. Piece", list(PIECES), format_func=lambda key: PIECES[key]["short"], horizontal=True, key="pres_piece")
    with top[1]:
        st.radio("1. Model", list(MODELS), format_func=lambda key: MODELS[key]["short"], horizontal=True, key="pres_model")
    with top[2]:
        st.button("Error passage, 3.0–6.5 s", use_container_width=True, on_click=_select_error_passage)
    piece_id = st.session_state.pres_piece
    model_id = st.session_state.pres_model
    st.markdown(
        f"<div style='font-size:1.2rem;line-height:1.3;margin:0 0 0.1rem 0'><b>{MODELS[model_id]['short']}.</b> "
        f"{METHOD_BLURBS[model_id]}</div>",
        unsafe_allow_html=True,
    )
    caveat = overlap_sentence(piece_id, model_id)
    if caveat:
        st.markdown(f"<div style='font-size:1.02rem;line-height:1.25'>{caveat}</div>", unsafe_allow_html=True)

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
    st.components.v1.html(html_doc, height=564, scrolling=False)

    note_row = load_score_row(piece_id, "note_transcription", model_id)
    drums = ""
    if model_id == "mt3":
        drums = f" Drum events in that row: <b>{int(float(note_row['n_drum_notes']))}</b>."
    st.markdown(
        f"<div style='font-size:1.12rem;line-height:1.3'><b>{SCORE_SCOPE}</b><br>"
        f"Notes: pitch + onset — F1 <b>{float(note_row['f1']):.3f}</b> "
        f"(P {float(note_row['precision']):.3f}, R {float(note_row['recall']):.3f}). "
        f"Notes: pitch + onset + offset — F1 <b>{float(note_row['f1_with_offsets']):.3f}</b> "
        f"(P {float(note_row['precision_with_offsets']):.3f}, R {float(note_row['recall_with_offsets']):.3f})."
        f"{drums}<br>{SCORE_GLOSSARY}</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div style="font-size:1.05rem;line-height:1.3">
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
            "<div style='font-size:1.08rem;line-height:1.3'>"
            f"{ERROR_PASSAGE['n_end_early']} mismatched releases end early and {ERROR_PASSAGE['n_end_late']} end late; "
            f"MIDI pitch {ERROR_PASSAGE['example_pitch']} is released at {ERROR_PASSAGE['example_est_end']:.3f} s, "
            f"against a sustain-extended reference held to {ERROR_PASSAGE['example_ref_end']:.3f} s. "
            "This does not show whether Basic Pitch models the pedal.</div>",
            unsafe_allow_html=True,
        )
    st.markdown(
        "<div style='font-size:1.05rem;line-height:1.25'>"
        f"{MATCH_RULE} "
        "<a href='?page=scoring' target='_self'>How scoring works</a> "
        "explains precision, recall, and this selection's counts.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(f"<div style='font-size:1.02rem;line-height:1.25'>{FOOTER}</div>", unsafe_allow_html=True)


def show_scoring() -> None:
    """Separate page so the piano rolls stay large."""
    _init()
    st.markdown(
        """
        <style>
        header {visibility: hidden; height: 0;}
        footer {visibility: hidden; height: 0;}
        .block-container {padding-top: 0.4rem; padding-bottom: 0; max-width: 100%;}
        [data-testid="stVerticalBlock"] {gap: 0.35rem !important;}
        [data-testid="stMarkdown"] > div > div {margin-bottom: 0 !important;}
        [data-testid="stRadio"] label p {font-size: 1.15rem !important;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div style='font-size:1.9rem;font-weight:800;line-height:1.1'>How scoring works</div>"
        f"<div style='font-size:1.2rem;line-height:1.3;margin-top:0.2rem'>{SCORE_SCOPE_SENTENCE}</div>",
        unsafe_allow_html=True,
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(
            "<div style='font-size:1.22rem;line-height:1.32'>"
            "<div style='font-size:1.4rem;font-weight:800;margin:0.35rem 0 0.15rem 0'>When a prediction matches</div>"
            f"<div>{MATCH_RULE}</div>"
            "<div style='margin-top:0.35rem'><b>Notes: pitch + onset</b> uses that pitch and start rule.</div>"
            f"<div style='margin-top:0.25rem'><b>{OFFSET_RULE}</b></div>"
            "<div style='margin-top:0.45rem'>The second F1 is lower because the release is stricter. "
            "A note can start at the right time on the right pitch and still end too early or too late. "
            "It counts for Notes: pitch + onset and does not count for Notes: pitch + onset + offset.</div>"
            "</div>",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
            <div style='font-size:1.22rem;line-height:1.32'>
            <div style='font-size:1.4rem;font-weight:800;margin:0.35rem 0 0.15rem 0'>Precision, recall, and F1</div>
            <div>Matched notes are true positives. An extra prediction is a false positive. A missing reference note is a false negative.</div>
            <div style='margin-top:0.3rem'>Precision = matched / predicted notes.</div>
            <div>Recall = matched / reference notes.</div>
            <div>F1 = 2PR / (P+R), the harmonic mean of precision and recall.</div>
            <div style='font-size:1.4rem;font-weight:800;margin:0.55rem 0 0.15rem 0'>What the colors mean</div>
            <div><span style="display:inline-block;width:22px;height:12px;background:#009E73;vertical-align:middle;margin-right:6px"></span><b>Correct.</b> True positive for both rules.</div>
            <div><span style="display:inline-block;width:22px;height:12px;vertical-align:middle;margin-right:6px;background:repeating-linear-gradient(135deg,#E69F00,#E69F00 3px,#7A4E00 3px,#7A4E00 4px)"></span><b>Correct pitch and onset, release too early or too late.</b> True positive for Notes: pitch + onset only.</div>
            <div><span style="display:inline-block;width:18px;height:12px;vertical-align:middle;margin-right:6px;border:2px solid #D55E00;background:linear-gradient(to top right,transparent 45%,#D55E00 45%,#D55E00 55%,transparent 55%),linear-gradient(to bottom right,transparent 45%,#D55E00 45%,#D55E00 55%,transparent 55%)"></span><b>Missing.</b> False negative.</div>
            <div><span style="display:inline-block;width:22px;height:12px;vertical-align:middle;margin-right:6px;border:2px solid #0072B2;background:repeating-linear-gradient(90deg,#E8F1FA,#E8F1FA 3px,#0072B2 3px,#0072B2 4px)"></span><b>Extra.</b> False positive.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    picks = st.columns(2)
    with picks[0]:
        st.radio("Piece", list(PIECES), format_func=lambda key: PIECES[key]["short"], horizontal=True, key="pres_piece")
    with picks[1]:
        st.radio("Model", list(MODELS), format_func=lambda key: MODELS[key]["short"], horizontal=True, key="pres_model")
    st.markdown(
        "<div style='font-size:1.22rem;line-height:1.32'>"
        "<div style='font-size:1.4rem;font-weight:800;margin:0.2rem 0 0.15rem 0'>Cached counts for this selection</div>"
        f"<div>{example_text(st.session_state.pres_piece, st.session_state.pres_model)}</div>"
        "<div style='margin-top:0.35rem'><a href='?page=present' target='_self'>Back to the presentation</a></div>"
        "</div>",
        unsafe_allow_html=True,
    )


def show_software() -> None:
    """Lecture page: libraries used to build and run the app."""
    st.markdown(
        """
        <style>
        header {visibility: hidden; height: 0;}
        footer {visibility: hidden; height: 0;}
        .block-container {padding-top: 0.35rem; padding-bottom: 0; max-width: 100%;}
        [data-testid="stMarkdown"] > div > div {margin-bottom: 0 !important;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div style='font-size:1.85rem;font-weight:800;line-height:1.15'>Software and libraries used</div>"
        "<div style='font-size:1.15rem;line-height:1.3;margin:0.15rem 0 0.35rem 0'>"
        "Pins are from requirements.txt and setup.sh. "
        "MT3 and Onsets and Frames ran in separate VM environments and are not installed by ./setup.sh."
        "</div>",
        unsafe_allow_html=True,
    )
    left_names = {
        "App and interface",
        "Audio and signal processing",
        "MIDI",
        "Evaluation",
        "Plotting",
        "Synthesis",
    }
    columns = st.columns(2, gap="large")
    buckets = {0: [], 1: []}
    for name, rows in SOFTWARE_GROUPS:
        buckets[0 if name in left_names else 1].append((name, rows))
    for index, column in enumerate(columns):
        with column:
            blocks = []
            for name, rows in buckets[index]:
                items = "".join(
                    f"<div style='margin:0 0 0.28rem 0'><b>{tool}.</b> {sentence}</div>"
                    for tool, sentence in rows
                )
                blocks.append(
                    f"<div style='font-size:1.35rem;font-weight:800;margin:0.45rem 0 0.2rem 0'>{name}</div>{items}"
                )
            st.markdown(
                f"<div style='font-size:1.18rem;line-height:1.28'>{''.join(blocks)}</div>",
                unsafe_allow_html=True,
            )


def _slice_synth(piece_id: str, name: str, t0: float, t1: float) -> bytes | None:
    path = SYNTH_ROOT / piece_id / f"{name}.wav"
    if not path.is_file():
        return None
    audio, rate = slice_audio(path, t0, t1)
    return wav_bytes(audio, rate)
