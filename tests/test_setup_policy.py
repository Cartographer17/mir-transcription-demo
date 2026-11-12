"""Setup must not block playback, and it must not retarget system Python."""

import os
import stat
import subprocess
from pathlib import Path

from mir_demo.synthesis import soundfont_report

ROOT = Path(__file__).resolve().parents[1]


def _run_check(extra_env: dict | None = None):
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["bash", str(ROOT / "setup.sh"), "--check"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_check_selects_python312_and_matching_font():
    result = _run_check()
    assert result.returncode == 0, result.stderr
    assert "3.12" in result.stdout
    assert "SOUNDFONT_REGENERATION=available" in result.stdout
    assert "update-alternatives" not in result.stdout
    assert Path("/usr/bin/python3").exists()


def test_wrong_soundfont_does_not_fail_the_check(tmp_path: Path):
    bogus = tmp_path / "FluidR3_GM.sf2"
    bogus.write_bytes(b"not-the-corpus-font")
    result = _run_check({"SOUNDFONT_PATH": str(bogus)})
    assert result.returncode == 0, result.stderr
    assert "SOUNDFONT_REGENERATION=disabled" in result.stdout
    assert "Do not" in result.stdout or "regenerat" in result.stdout.lower()


def test_missing_soundfont_does_not_fail_the_check(tmp_path: Path):
    result = _run_check({"SOUNDFONT_PATH": str(tmp_path / "missing.sf2")})
    assert result.returncode == 0, result.stderr
    assert "SOUNDFONT_REGENERATION=disabled" in result.stdout


def test_non_312_interpreter_is_rejected_without_replacing_python3(tmp_path: Path):
    before = Path("/usr/bin/python3").resolve()
    fake = tmp_path / "python"
    fake.write_text("#!/bin/sh\nexit 1\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    result = _run_check({"PYTHON": str(fake)})
    assert result.returncode == 1
    assert "does not change /usr/bin/python3" in result.stderr
    assert Path("/usr/bin/python3").resolve() == before


def test_soundfont_report_disables_regeneration_for_a_different_file(tmp_path: Path):
    bogus = tmp_path / "other.sf2"
    bogus.write_bytes(b"different")
    report = soundfont_report(bogus)
    assert report["regeneration"] == "disabled"
    assert "Do not regenerate" in report["message"]


def test_soundfont_report_accepts_the_corpus_font():
    report = soundfont_report()
    assert report["regeneration"] == "available"
    assert report["sha256"].startswith("74594e8f")
