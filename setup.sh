#!/usr/bin/env bash
# One-time setup for the MIR classroom demo.
# Needs a network connection and, on Ubuntu or Pop!_OS, sudo for apt.
# After this script finishes, ./start.sh does not download models or audio.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required." >&2
  exit 1
fi

python3 - << 'PY'
import sys
if sys.version_info[:2] != (3, 12):
    raise SystemExit(
        "This demo was installed and measured on Python 3.12. "
        f"This interpreter is {sys.version.split()[0]}. "
        "Install Python 3.12 and run ./setup.sh with that interpreter first on PATH."
    )
print("Python", sys.version.split()[0])
PY

if command -v apt-get >/dev/null 2>&1; then
  if [ "$(id -u)" -eq 0 ]; then
    APT=(apt-get)
  else
    APT=(sudo apt-get)
  fi
  "${APT[@]}" update
  DEBIAN_FRONTEND=noninteractive "${APT[@]}" install -y \
    python3.12-venv python3-pip fluidsynth fluid-soundfont-gm libsndfile1
else
  echo "apt-get is not available. Install FluidSynth, FluidR3_GM, and libsndfile yourself." >&2
  command -v fluidsynth >/dev/null 2>&1 || {
    echo "fluidsynth is missing." >&2
    exit 1
  }
fi

python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install "basic-pitch==0.4.0" --no-deps
python - << 'PY'
from mir_demo.basic_pitch_runner import verify_model
from mir_demo.synthesis import find_soundfont, sha256_file
from mir_demo.constants import EXPECTED_SOUNDFONT_SHA256
print("Basic Pitch ONNX", verify_model())
font = find_soundfont()
digest = sha256_file(font)
print("Soundfont", font, digest)
if digest != EXPECTED_SOUNDFONT_SHA256:
    raise SystemExit(
        "The installed FluidR3_GM.sf2 hash does not match the file that "
        "rendered data/audio. Playback of the committed WAVs still works. "
        "Do not re-render the corpus with this font unless you recompute every metric."
    )
PY

echo
echo "Setup finished. Start the demo with ./start.sh"
echo "The committed WAV files and outputs/ are the classroom cache."
echo "Re-rendering is optional: python scripts/build_corpus.py && python scripts/run_benchmarks.py"
