"""Corpus facts and the rule that chords are not a monophonic pitch task."""

import numpy as np

from mir_demo.evaluate import run_method
from mir_demo.synthesis import add_white_noise, load_example_audio, load_manifest


def test_manifest_sample_rate_and_snr_definition():
    manifest = load_manifest()
    assert manifest["sample_rate"] == 22050
    assert manifest["alignment"]["trim_samples"] > 0
    noisy = [example for example in manifest["examples"] if example["condition"] == "D"]
    assert len(noisy) == 9
    for example in noisy:
        assert abs(example["noise_snr_db_measured"] - example["noise_snr_db_target"]) < 1e-6
    clean = next(example for example in manifest["examples"] if example["id"] == "A1_scale_piano")
    audio, sample_rate = load_example_audio(clean)
    assert sample_rate == 22050
    assert audio.ndim == 1
    assert abs(float(np.max(np.abs(audio))) - 0.8) < 1e-5


def test_added_noise_hits_the_requested_snr():
    rng_audio = np.ones(8000)
    mixed, measured, _noise = add_white_noise(rng_audio, 10.0, seed=5)
    assert abs(measured - 10.0) < 1e-6
    # The mixture is not re-normalized, so it is not the clean signal.
    assert not np.allclose(mixed, rng_audio)


def test_polyphonic_example_is_not_given_a_pitch_score():
    manifest = load_manifest()
    example = next(item for item in manifest["examples"] if item["id"] == "B1_block_chords")
    audio, sample_rate = load_example_audio(example)
    record = run_method(example, "autocorrelation", audio, sample_rate)
    assert record["status"] == "ok"
    assert record["pitch"]["status"] == "not_applicable"
