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


def test_app_starts_on_cached_results():
    app = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    text = " ".join(getattr(item, "value", "") or "" for item in at.markdown)
    assert "CACHED GENUINE RESULT" in text
    assert "Input." in text
