#!/usr/bin/env python3
"""Load Basic Pitch once and compile pYIN on one short file.

This is the before-class warm-up. It does not regenerate audio and it does
not run the 102-call benchmark.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mir_demo.basic_pitch_runner import BasicPitchSession
from mir_demo.constants import BASIC_PITCH_ONNX, REPO_ROOT
from mir_demo.pitch import pyin_f0
from mir_demo.synthesis import load_example_audio, load_manifest


def main() -> None:
    manifest = load_manifest()
    example = next(item for item in manifest["examples"] if item["id"] == "A3_leaps")
    audio_path = REPO_ROOT / example["audio"]
    audio, sample_rate = load_example_audio(example)

    started = time.perf_counter()
    session = BasicPitchSession(BASIC_PITCH_ONNX)
    load_s = time.perf_counter() - started
    predicted = session.predict(audio_path)
    predict_s = time.perf_counter() - started - load_s
    pyin_started = time.perf_counter()
    track = pyin_f0(audio, sample_rate=sample_rate)
    pyin_s = time.perf_counter() - pyin_started

    payload = {
        "purpose": "Before-class warm-up of ONNX Runtime and the pYIN numba cache. Not a benchmark.",
        "example_id": example["id"],
        "basic_pitch_backend": session.backend,
        "basic_pitch_sha256": session.sha256,
        "basic_pitch_load_s": load_s,
        "basic_pitch_predict_s": predict_s,
        "basic_pitch_n_notes": len(predicted["notes"]),
        "pyin_s": pyin_s,
        "pyin_n_frames": int(track["times_s"].shape[0]),
        "full_benchmark": "not run",
    }
    destination = REPO_ROOT / "outputs" / "tmp" / "warmup.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
