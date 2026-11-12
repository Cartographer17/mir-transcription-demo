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
    at.selectbox[0].set_value("Monophonic notes").run()
    assert not at.exception, at.exception
    body = " ".join(getattr(item, "value", "") or "" for item in list(at.markdown) + list(at.text))
    assert "A1_scale_piano__snr00db: pitched F1 0.938 with 66 spurious drum events" in body


def test_real_recording_page_keeps_onset_and_note_scores_apart():
    app = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app), default_timeout=120)
    at.query_params["page"] = "new"
    at.run()
    at.selectbox[0].set_value("Real recorded music").run()
    assert not at.exception, at.exception
    text = " ".join(getattr(item, "value", "") or "" for item in list(at.markdown) + list(at.caption))
    assert "REAL RECORDING" in text
    assert "Onset detection" in text
    assert "Note transcription" in text
    assert "overall accuracy" not in text.lower()


def test_app_starts_on_cached_results():
    app = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    text = " ".join(getattr(item, "value", "") or "" for item in at.markdown)
    assert "CACHED GENUINE RESULT" in text
    assert "Input." in text
