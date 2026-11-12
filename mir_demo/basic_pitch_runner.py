"""Spotify Basic Pitch inference through the official package.

The checkpoint is the ONNX serialization shipped in basic-pitch 0.4.0
(``nmp.onnx``), loaded with onnxruntime. This module does not reimplement
the network. Thresholds are the library defaults.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from mir_demo.constants import (
    BASIC_PITCH_FRAME_THRESHOLD,
    BASIC_PITCH_MELODIA_TRICK,
    BASIC_PITCH_MINIMUM_NOTE_LENGTH_MS,
    BASIC_PITCH_ONNX,
    BASIC_PITCH_ONSET_THRESHOLD,
    EXPECTED_ONNX_SHA256,
)


def onnx_sha256(path: Path = BASIC_PITCH_ONNX) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model(path: Path = BASIC_PITCH_ONNX) -> str:
    if not path.is_file():
        raise FileNotFoundError(
            f"Basic Pitch ONNX file is missing at {path}. "
            "Run ./setup.sh. The demo does not download weights."
        )
    digest = onnx_sha256(path)
    if digest != EXPECTED_ONNX_SHA256:
        raise RuntimeError(
            "Basic Pitch ONNX hash does not match the file vendored from "
            f"basic-pitch 0.4.0.\nfound:    {digest}\nexpected: {EXPECTED_ONNX_SHA256}"
        )
    return digest


class BasicPitchSession:
    """One loaded ONNX session, reused across files."""

    def __init__(self, path: Path = BASIC_PITCH_ONNX):
        self.path = path
        self.sha256 = verify_model(path)
        # Importing basic_pitch warns if TensorFlow is absent. That is expected
        # on Python 3.12. The call below passes the ONNX file explicitly.
        from basic_pitch.inference import Model

        self._model_cls = Model
        self.model = Model(str(path))
        model_type = getattr(self.model, "model_type", None)
        type_name = getattr(model_type, "name", str(model_type))
        if type_name != "ONNX":
            raise RuntimeError(
                f"Expected the ONNX Basic Pitch runtime, got {type_name}. "
                "Refusing to run a different backend under this name."
            )
        self.backend = type_name

    def predict(self, audio_path: Path) -> dict:
        from basic_pitch.inference import predict

        model_output, midi, note_events = predict(
            str(audio_path),
            self.model,
            onset_threshold=BASIC_PITCH_ONSET_THRESHOLD,
            frame_threshold=BASIC_PITCH_FRAME_THRESHOLD,
            minimum_note_length=BASIC_PITCH_MINIMUM_NOTE_LENGTH_MS,
            melodia_trick=BASIC_PITCH_MELODIA_TRICK,
        )
        notes = []
        for start, end, pitch, amplitude, _bends in note_events:
            notes.append(
                {
                    "start": float(start),
                    "end": float(end),
                    "pitch": int(pitch),
                    "amplitude": float(amplitude),
                }
            )
        return {
            "notes": notes,
            "midi": midi,
            "contour_shape": list(np.shape(model_output["contour"])),
            "note_shape": list(np.shape(model_output["note"])),
            "onset_shape": list(np.shape(model_output["onset"])),
        }
