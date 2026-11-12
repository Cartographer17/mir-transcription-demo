"""JSON-safe copies of benchmark records. Arrays stay in CSV or NPZ files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return None
    if isinstance(value, np.floating):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def strip_estimates(record: dict) -> dict:
    """Drop arrays and the PrettyMIDI object before writing JSON."""
    cleaned = {}
    for key, value in record.items():
        if key == "estimate":
            estimate = value or {}
            cleaned["estimate_summary"] = {
                "method": estimate.get("method") or record.get("method"),
                "implementation": estimate.get("implementation"),
                "n_onsets": int(np.size(estimate["onset_times_s"])) if "onset_times_s" in estimate else None,
                "n_notes": len(estimate["notes"]) if "notes" in estimate else None,
                "decoder": estimate.get("decoder"),
                "backend_shapes": {
                    "contour": estimate.get("contour_shape"),
                    "note": estimate.get("note_shape"),
                    "onset": estimate.get("onset_shape"),
                },
            }
            continue
        cleaned[key] = value
    return json_ready(cleaned)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(payload), indent=2) + "\n")
