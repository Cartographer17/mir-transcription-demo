"""Cached presentation view for the two MAESTRO excerpts.

This module only reads files under outputs/real_audio/ and
outputs/presentation_demo/. It does not rescore the benchmark and it does
not call a model.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np

from mir_demo.constants import (
    NOTE_OFFSET_MIN_TOLERANCE_S,
    NOTE_OFFSET_RATIO,
    NOTE_ONSET_TOLERANCE_S,
    NOTE_PITCH_TOLERANCE_CENTS,
    REPO_ROOT,
)
from mir_demo.metrics import _note_arrays, note_metrics

REAL_ROOT = REPO_ROOT / "outputs" / "real_audio"
SYNTH_ROOT = REPO_ROOT / "outputs" / "presentation_demo"

PIECES = {
    "bach_bwv850_2017": {
        "short": "Bach, BWV 850",
        "title": "Bach — Prelude and Fugue in D major, WTC I, BWV 850 (2017)",
        "window_note": "Excerpt 95–120 s of the performance. Times below start at 0.",
    },
    "chopin_op15_no1_2015": {
        "short": "Chopin, Op. 15 No. 1",
        "title": "Chopin — Nocturne Op. 15 No. 1 in F major (2015)",
        "window_note": "Excerpt 70–95 s of the performance. Times below start at 0.",
    },
}

MODELS = {
    "basic_pitch": {"short": "Basic Pitch", "file": "basic_pitch"},
    "onsets_and_frames": {"short": "Onsets and Frames", "file": "onsets_and_frames"},
    "mt3": {"short": "MT3", "file": "mt3"},
    "nmf_naive_decoder": {"short": "Naive NMF", "file": "nmf_naive_decoder"},
}

# Chosen after matching the cached Bach / Basic Pitch notes. Reference offsets
# already include the sustain pedal. In this window the attacks mostly agree
# and the releases mostly do not.
ERROR_PASSAGE = {
    "piece": "bach_bwv850_2017",
    "model": "basic_pitch",
    "t0": 3.0,
    "t1": 6.5,
    "n_offset_only": 13,
    "n_end_early": 9,
    "n_end_late": 4,
    "n_correct": 8,
    "n_missing": 1,
    "n_extra": 1,
    "example_pitch": 73,
    "example_ref_start": 5.073,
    "example_ref_end": 6.103,
    "example_est_start": 5.076,
    "example_est_end": 5.424,
}


def piece_dir(piece_id: str) -> Path:
    return REAL_ROOT / piece_id


def load_notes(piece_id: str, model_id: str) -> tuple[list[dict], list[dict]]:
    root = piece_dir(piece_id)
    reference = json.loads((root / "reference_notes.json").read_text())
    name = MODELS[model_id]["file"]
    if model_id == "mt3":
        estimated = json.loads((root / "mt3_notes.json").read_text())["notes"]
    elif model_id == "nmf_naive_decoder":
        estimated = json.loads((root / "nmf_notes.json").read_text())
    else:
        estimated = json.loads((root / f"{name}_notes.json").read_text())
    return reference, estimated


def load_score_row(piece_id: str, category: str, method: str) -> dict:
    import pandas as pd

    frame = pd.read_csv(REAL_ROOT / "scores.csv")
    hit = frame[
        (frame["excerpt_id"] == piece_id) & (frame["category"] == category) & (frame["method"] == method)
    ]
    if hit.empty:
        raise KeyError(f"No cached score for {piece_id} {category} {method}")
    return hit.iloc[0].to_dict()


def _sorted(notes: list[dict]) -> list[dict]:
    return sorted(notes, key=lambda note: (float(note["start"]), int(note["pitch"])))


def classify_notes(reference: list[dict], estimated: list[dict]) -> dict:
    """Label every note with the same mir_eval match the cached F1 uses.

    ``correct`` matches onset, pitch, and offset.
    ``offset`` matches onset and pitch, and fails the offset rule.
    ``missing`` is a reference note with no onset-and-pitch match.
    ``extra`` is an estimate with no onset-and-pitch match.
    """
    import mir_eval

    reference = _sorted(reference)
    estimated = _sorted(estimated)
    ref_i, ref_p = _note_arrays(reference)
    est_i, est_p = _note_arrays(estimated)
    if ref_p.size and est_p.size:
        onset_pairs = mir_eval.transcription.match_notes(
            ref_i,
            ref_p,
            est_i,
            est_p,
            onset_tolerance=NOTE_ONSET_TOLERANCE_S,
            pitch_tolerance=NOTE_PITCH_TOLERANCE_CENTS,
            offset_ratio=None,
        )
        offset_pairs = mir_eval.transcription.match_notes(
            ref_i,
            ref_p,
            est_i,
            est_p,
            onset_tolerance=NOTE_ONSET_TOLERANCE_S,
            pitch_tolerance=NOTE_PITCH_TOLERANCE_CENTS,
            offset_ratio=NOTE_OFFSET_RATIO,
            offset_min_tolerance=NOTE_OFFSET_MIN_TOLERANCE_S,
        )
    else:
        onset_pairs, offset_pairs = [], []
    onset = {tuple(pair) for pair in onset_pairs}
    offset = {tuple(pair) for pair in offset_pairs}
    ref_match = {ref_index: est_index for ref_index, est_index in onset}
    est_match = {est_index: ref_index for ref_index, est_index in onset}
    labeled_ref = []
    for index, note in enumerate(reference):
        if index in ref_match and (index, ref_match[index]) in offset:
            kind = "correct"
        elif index in ref_match:
            kind = "offset"
        else:
            kind = "missing"
        labeled_ref.append({**note, "kind": kind})
    labeled_est = []
    for index, note in enumerate(estimated):
        if index in est_match and (est_match[index], index) in offset:
            kind = "correct"
        elif index in est_match:
            kind = "offset"
        else:
            kind = "extra"
        labeled_est.append({**note, "kind": kind})
    n_onset = len(onset)
    n_offset = len(offset)
    return {
        "reference": labeled_ref,
        "estimated": labeled_est,
        "n_reference": len(reference),
        "n_estimated": len(estimated),
        "n_onset_matches": n_onset,
        "n_offset_matches": n_offset,
        "without_offsets": _prf(n_onset, len(reference), len(estimated)),
        "with_offsets": _prf(n_offset, len(reference), len(estimated)),
    }


def _prf(matched: int, n_reference: int, n_estimated: int) -> dict:
    if n_reference == 0 or n_estimated == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    precision = matched / n_estimated
    recall = matched / n_reference
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def metrics_match_cache(piece_id: str, model_id: str, tol: float = 5e-7) -> dict:
    """Recompute note F1 from the cached note lists and compare to scores.csv."""
    reference, estimated = load_notes(piece_id, model_id)
    classified = classify_notes(reference, estimated)
    direct = note_metrics(reference, estimated)
    cached = load_score_row(piece_id, "note_transcription", model_id)
    report = {}
    for name, key in (("without_offsets", "f1"), ("with_offsets", "f1_with_offsets")):
        from_match = classified[name]["f1"]
        from_mir = direct[name]["f1"]
        from_csv = float(cached[key])
        report[name] = {
            "from_categories": from_match,
            "from_note_metrics": from_mir,
            "cached_csv": from_csv,
            "matches_cache": abs(from_match - from_csv) <= tol and abs(from_mir - from_csv) <= tol,
        }
    return report


def passage_counts(passage: dict | None = None) -> dict:
    """Count categories whose reference (or extra) onset lies in the passage."""
    passage = passage or ERROR_PASSAGE
    reference, estimated = load_notes(passage["piece"], passage["model"])
    classified = classify_notes(reference, estimated)
    t0, t1 = float(passage["t0"]), float(passage["t1"])

    def inside(note: dict) -> bool:
        return t0 <= float(note["start"]) < t1

    ref = [note for note in classified["reference"] if inside(note)]
    est = [note for note in classified["estimated"] if inside(note)]
    return {
        "correct": sum(note["kind"] == "correct" for note in ref),
        "offset": sum(note["kind"] == "offset" for note in ref),
        "missing": sum(note["kind"] == "missing" for note in ref),
        "extra": sum(note["kind"] == "extra" for note in est),
    }


def passage_explanation() -> str:
    p = ERROR_PASSAGE
    return (
        f"Basic Pitch on the Bach excerpt, {p['t0']:.1f}–{p['t1']:.1f} s "
        f"(performance time 98.0–101.5 s). "
        f"In this stretch, {p['n_correct']} reference notes match the estimate on the attack, "
        f"the pitch, and the release. {p['n_offset_only']} match the attack and the pitch "
        f"but not the release: {p['n_end_early']} of those estimates end early and "
        f"{p['n_end_late']} end late. There is {p['n_missing']} missed note and "
        f"{p['n_extra']} extra note. "
        f"One case: MIDI pitch {p['example_pitch']} starts at {p['example_ref_start']:.3f} s "
        f"in the reference and is held until {p['example_ref_end']:.3f} s after the sustain pedal. "
        f"Basic Pitch starts it at {p['example_est_start']:.3f} s and releases it at "
        f"{p['example_est_end']:.3f} s. The reference offset already includes the pedal."
    )


def overlap_sentence(piece_id: str, model_id: str) -> str | None:
    if model_id != "onsets_and_frames":
        return None
    if piece_id == "chopin_op15_no1_2015":
        return (
            "Training overlap: this Chopin recording is in the MAESTRO v1 validation split. "
            "The ICLR 2019 paper uses that split to choose hyperparameters, so Onsets and Frames "
            "may have seen it. This score is performance on a real recording, not proof of "
            "generalization to an unseen recording."
        )
    return (
        "Training overlap: the Onsets and Frames checkpoint README does not name the MAESTRO "
        "version or split. This Bach recording is in the test split of v1, v2, and v3, and "
        "whether this checkpoint held it out cannot be established."
    )


def slice_audio(path: Path, t0: float, t1: float) -> tuple[np.ndarray, int]:
    import soundfile as sf

    audio, sample_rate = sf.read(str(path), always_2d=True, dtype="float32")
    start = max(0, int(round(t0 * sample_rate)))
    end = min(len(audio), int(round(t1 * sample_rate)))
    if end <= start:
        end = min(len(audio), start + 1)
    return audio[start:end], int(sample_rate)


def wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def spectrogram_png(audio: np.ndarray, sample_rate: int) -> bytes:
    """A pad-free magnitude image so a cursor can use the same time axis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mono = np.mean(audio, axis=1) if audio.ndim == 2 else np.asarray(audio)
    # 1024-point magnitude, hop 256, independent of the project's 22050 Hz grid.
    # This picture is for the talk. It is not a scored feature.
    frame = 1024
    hop = 256
    if len(mono) < frame:
        mono = np.pad(mono, (0, frame - len(mono)))
    window = np.hanning(frame)
    n_frames = 1 + (len(mono) - frame) // hop
    spec = np.empty((frame // 2 + 1, n_frames), dtype=np.float64)
    for index in range(n_frames):
        start = index * hop
        spec[:, index] = np.abs(np.fft.rfft(mono[start : start + frame] * window))
    db = 20.0 * np.log10(np.maximum(spec, 1e-8))
    fig, axis = plt.subplots(figsize=(12.0, 1.7), dpi=100)
    axis.imshow(db, origin="lower", aspect="auto", cmap="magma", interpolation="nearest")
    axis.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", pad_inches=0)
    plt.close(fig)
    return buffer.getvalue()


def build_player_html(
    recording: bytes,
    predicted: bytes | None,
    reference_synth: bytes | None,
    spectrogram: bytes,
    reference_notes: list[dict],
    estimated_notes: list[dict],
    t0: float,
    t1: float,
) -> str:
    """One offline document: audio, spectrogram, rolls, and a playback cursor.

    No external script or stylesheet. The cursor reads audio.currentTime.
    """
    import base64

    payload = {
        "t0": t0,
        "t1": t1,
        "reference": [
            {"start": float(n["start"]), "end": float(n["end"]), "pitch": int(n["pitch"]), "kind": n["kind"]}
            for n in reference_notes
        ],
        "estimated": [
            {"start": float(n["start"]), "end": float(n["end"]), "pitch": int(n["pitch"]), "kind": n["kind"]}
            for n in estimated_notes
        ],
    }
    data = json.dumps(payload).replace("<", "\\u003c")
    rec = base64.b64encode(recording).decode("ascii")
    spec = base64.b64encode(spectrogram).decode("ascii")
    pred_audio = ""
    if predicted:
        pred = base64.b64encode(predicted).decode("ascii")
        pred_audio = (
            "<div class='tag'>Synthesized from predicted MIDI — not the original recording.</div>"
            f"<audio controls src='data:audio/wav;base64,{pred}'></audio>"
        )
    ref_audio = ""
    if reference_synth:
        ref = base64.b64encode(reference_synth).decode("ascii")
        ref_audio = (
            "<div class='tag'>Synthesized from reference MIDI — not the original recording.</div>"
            f"<audio controls src='data:audio/wav;base64,{ref}'></audio>"
        )
    return f"""
<div id="player">
  <div class="tag">Original recording</div>
  <audio id="rec" controls src="data:audio/wav;base64,{rec}"></audio>
  <div class="stage" id="stage">
    <img id="spec" alt="Spectrogram of the selected window" src="data:image/png;base64,{spec}" />
    <canvas id="roll" width="1100" height="280"></canvas>
    <div id="cursor"></div>
  </div>
  <div class="legend">
    <span class="swatch solid"></span> matched, including the release
    <span class="swatch hatch"></span> attack and pitch match, release does not
    <span class="swatch miss"></span> missing from the estimate
    <span class="swatch extra"></span> extra estimate
  </div>
  {pred_audio}
  {ref_audio}
</div>
<script>
const notes = {data};
const audio = document.getElementById("rec");
const canvas = document.getElementById("roll");
const cursor = document.getElementById("cursor");
const stage = document.getElementById("stage");
const ctx = canvas.getContext("2d");
const colors = {{correct: "#0072B2", offset: "#E69F00", missing: "#D55E00", extra: "#009E73"}};

function pitches(list) {{
  const values = list.map(n => n.pitch);
  return values.length ? [Math.min(...values) - 1, Math.max(...values) + 1] : [48, 84];
}}
const all = notes.reference.concat(notes.estimated);
const [pMin, pMax] = pitches(all);
const span = Math.max(0.05, notes.t1 - notes.t0);

function xOf(time) {{
  return ((time - notes.t0) / span) * canvas.width;
}}
function bandTop(band) {{
  return band === 0 ? 22 : canvas.height / 2 + 18;
}}
function bandHeight() {{
  return canvas.height / 2 - 40;
}}
function yOf(pitch, band) {{
  return bandTop(band) + (pMax - pitch) / Math.max(1, pMax - pMin) * bandHeight();
}}
function rowHeight() {{
  return bandHeight() / Math.max(1, pMax - pMin);
}}

function hatch(x, y, w, h, color) {{
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, Math.max(w, 1), h);
  ctx.clip();
  ctx.strokeStyle = "#7A4E00";
  ctx.lineWidth = 1;
  for (let d = -h; d < w; d += 5) {{
    ctx.beginPath();
    ctx.moveTo(x + d, y + h);
    ctx.lineTo(x + d + h, y);
    ctx.stroke();
  }}
  ctx.restore();
  ctx.strokeStyle = color;
  ctx.strokeRect(x, y, Math.max(w, 1), h);
}}

function drawNote(note, band) {{
  const x = xOf(note.start);
  const w = Math.max(2, xOf(note.end) - x);
  const y = yOf(note.pitch, band);
  const h = Math.max(4, rowHeight() * 0.72);
  const color = colors[note.kind] || "#333";
  if (note.kind === "correct") {{
    ctx.fillStyle = color;
    ctx.fillRect(x, y, w, h);
  }} else if (note.kind === "offset") {{
    ctx.fillStyle = color;
    ctx.fillRect(x, y, w, h);
    hatch(x, y, w, h, color);
  }} else if (note.kind === "missing") {{
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, w, h);
    ctx.beginPath();
    ctx.moveTo(x + 1, y + 1);
    ctx.lineTo(x + w - 1, y + h - 1);
    ctx.moveTo(x + w - 1, y + 1);
    ctx.lineTo(x + 1, y + h - 1);
    ctx.stroke();
  }} else {{
    ctx.fillStyle = "#E6F4EF";
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, w, h);
    ctx.beginPath();
    for (let d = 0; d < w; d += 5) {{
      ctx.moveTo(x + d, y);
      ctx.lineTo(x + d, y + h);
    }}
    ctx.stroke();
  }}
}}

function draw() {{
  const width = stage.clientWidth || 1100;
  canvas.width = width;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#f7f7f7";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.font = "14px sans-serif";
  ctx.fillStyle = "#222";
  ctx.fillText("Reference", 8, 16);
  notes.reference.forEach(note => drawNote(note, 0));
  ctx.strokeStyle = "#ccc";
  ctx.beginPath();
  ctx.moveTo(0, canvas.height / 2);
  ctx.lineTo(canvas.width, canvas.height / 2);
  ctx.stroke();
  ctx.fillStyle = "#222";
  ctx.fillText("Estimate", 8, canvas.height / 2 + 14);
  notes.estimated.forEach(note => drawNote(note, 1));
}}

function placeCursor() {{
  const duration = audio.duration || span;
  const fraction = duration ? Math.min(1, Math.max(0, audio.currentTime / duration)) : 0;
  cursor.style.left = (fraction * stage.clientWidth) + "px";
  if (!audio.paused && !audio.ended) requestAnimationFrame(placeCursor);
}}
audio.addEventListener("play", () => requestAnimationFrame(placeCursor));
audio.addEventListener("seeked", placeCursor);
audio.addEventListener("timeupdate", placeCursor);
window.addEventListener("resize", draw);
draw();
placeCursor();
</script>
<style>
#player {{ font-family: sans-serif; color: #1a1a1a; }}
#player audio {{ width: 100%; height: 36px; margin: 2px 0 6px; }}
.tag {{ font-size: 16px; font-weight: 700; margin-top: 4px; }}
.stage {{ position: relative; }}
#spec {{ width: 100%; height: 120px; display: block; object-fit: fill; }}
#roll {{ width: 100%; height: 280px; display: block; background: #f7f7f7; }}
#cursor {{
  position: absolute; top: 0; bottom: 0; width: 2px; background: #111;
  left: 0; pointer-events: none;
}}
.legend {{ font-size: 16px; display: flex; gap: 14px; align-items: center; flex-wrap: wrap; margin: 6px 0; }}
.swatch {{ width: 22px; height: 14px; display: inline-block; border: 2px solid #333; margin-right: 4px; }}
.solid {{ background: #0072B2; border-color: #0072B2; }}
.hatch {{ background: repeating-linear-gradient(135deg, #E69F00, #E69F00 3px, #7A4E00 3px, #7A4E00 4px); border-color: #E69F00; }}
.miss {{ background: #fff; border-color: #D55E00; }}
.extra {{ background: repeating-linear-gradient(90deg, #E6F4EF, #E6F4EF 3px, #009E73 3px, #009E73 4px); border-color: #009E73; }}
</style>
"""


def notes_in_window(notes: list[dict], t0: float, t1: float) -> list[dict]:
    """Keep notes that overlap the window, and clip them to it."""
    kept = []
    for note in notes:
        start = float(note["start"])
        end = float(note["end"])
        if end <= t0 or start >= t1:
            continue
        copied = dict(note)
        copied["start"] = max(start, t0)
        copied["end"] = min(end, t1)
        kept.append(copied)
    return kept
