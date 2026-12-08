"""The Streamlit script starts and shows the cached-result label."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_new_comparison_page_is_separate_from_the_baseline():
    app = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app), default_timeout=120)
    at.query_params["mode"] = "cached"
    at.query_params["page"] = "new"
    at.run()
    assert not at.exception, at.exception
    text = " ".join(getattr(item, "value", "") or "" for item in list(at.markdown) + list(at.caption))
    assert "NEW COMPARISON" in text
    assert "not yet independently reviewed" in text
    at.selectbox[1].set_value("Monophonic notes").run()
    assert not at.exception, at.exception
    body = " ".join(getattr(item, "value", "") or "" for item in list(at.markdown) + list(at.text))
    assert "A1_scale_piano__snr00db: pitched F1 0.938 with 66 spurious drum events" in body


def test_real_recording_page_keeps_onset_and_note_scores_apart():
    app = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app), default_timeout=120)
    at.query_params["page"] = "new"
    at.run()
    at.selectbox[1].set_value("Real recorded music").run()
    assert not at.exception, at.exception
    text = " ".join(getattr(item, "value", "") or "" for item in list(at.markdown) + list(at.caption))
    assert "REAL RECORDING" in text
    assert "Onset detection" in text
    assert "Note transcription" in text
    assert "overall accuracy" not in text.lower()


def test_presentation_demo_stays_on_cached_inference():
    app = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app), default_timeout=180)
    at.query_params["page"] = "present"
    at.query_params["piece"] = "chopin_op15_no1_2015"
    at.query_params["model"] = "onsets_and_frames"
    at.query_params["t0"] = "0"
    at.query_params["t1"] = "2"
    at.run()
    assert not at.exception, at.exception
    chunks = list(at.markdown) + list(at.caption) + list(at.warning)
    text = " ".join(getattr(item, "value", "") or "" for item in chunks)
    assert "Cached results computed in advance on the development machine" in text
    assert "agent" not in text.lower()
    assert "CC BY-NC-SA 4.0" in text
    assert "Note F1, full 25-second excerpt (not the selected viewing window)" in text
    assert "Notes: pitch + onset" in text
    assert "note attack separately from continued pitch activity" in text
    assert "extra predicted notes" in text
    assert "How scoring works" not in text
    assert "compares spectral flux with note starts" not in text
    assert "validation split" in text


def test_app_starts_on_cached_results():
    app = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app), default_timeout=120)
    at.query_params["page"] = "comparisons"
    at.run()
    at.selectbox[0].set_value("Example and method").run()
    assert not at.exception, at.exception
    text = " ".join(getattr(item, "value", "") or "" for item in at.markdown)
    assert "CACHED GENUINE RESULT" in text
    assert "Input." in text
