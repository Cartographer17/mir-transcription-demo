"""The render delay is measured and trimmed, and a held-out note stays aligned.

The bound is 5 ms, which is half of the 10 ms pitch hop and a tenth of the
50 ms onset tolerance. A failure here means the reference grid, not the
transcription algorithm, would move the scores.
"""

from pathlib import Path

import pytest

from mir_demo.constants import EXPECTED_SOUNDFONT_SHA256
from mir_demo.synthesis import (
    apply_alignment_trim,
    find_soundfont,
    first_energy_time,
    load_manifest,
    measure_alignment,
    render_isolated_note,
    sha256_file,
)


@pytest.fixture(scope="module")
def soundfont():
    try:
        path = find_soundfont()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    digest = sha256_file(path)
    if digest != EXPECTED_SOUNDFONT_SHA256:
        pytest.fail(
            "Soundfont hash does not match the corpus font, so alignment "
            f"cannot be compared with the committed audio.\n{digest}"
        )
    return path


def test_trim_matches_manifest_and_held_out_note_is_within_5_ms(soundfont, tmp_path: Path):
    fresh = measure_alignment(soundfont, work_dir=tmp_path / "calibration")
    manifest = load_manifest()
    assert fresh["trim_samples"] == manifest["alignment"]["trim_samples"]
    assert fresh["trim_samples"] > 0
    trim = fresh["trim_samples"]
    # Pitches that are not the calibration note (MIDI 60).
    for pitch, start in ((48, 0.30), (64, 0.75), (72, 1.25)):
        audio, sample_rate = render_isolated_note(
            pitch, start, start + 0.5, soundfont, tmp_path / f"note_{pitch}"
        )
        raw_delay = first_energy_time(audio, sample_rate) - start
        assert raw_delay > 0.001
        aligned = apply_alignment_trim(audio, trim)
        residual = first_energy_time(aligned, sample_rate) - start
        assert abs(residual) < 0.005, f"pitch {pitch} residual {residual * 1000:.2f} ms"
