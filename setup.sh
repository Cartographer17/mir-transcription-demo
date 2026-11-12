#!/usr/bin/env bash
# One-time setup. Needs a network connection for pip.
# Does not change /usr/bin/python3 or the system default interpreter.
# A missing or different FluidR3_GM file does not block playback of the
# committed WAVs. It only disables regeneration.
set -euo pipefail
cd "$(dirname "$0")"

CHECK_ONLY=0
if [[ "${1:-}" == "--check" ]]; then
  CHECK_ONLY=1
fi

EXPECTED_SOUNDFONT_SHA256="74594e8f4250680adf590507a306655a299935343583256f3b722c48a1bc1cb0"

python_is_312() {
  "$1" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)'
}

select_python() {
  if [[ -n "${PYTHON:-}" ]]; then
    if python_is_312 "${PYTHON}"; then
      command -v "${PYTHON}" || echo "${PYTHON}"
      return 0
    fi
    echo "PYTHON=${PYTHON} is not CPython 3.12. The system python3 was not modified." >&2
    return 1
  fi
  if command -v python3.12 >/dev/null 2>&1 && python_is_312 python3.12; then
    command -v python3.12
    return 0
  fi
  if command -v python3 >/dev/null 2>&1 && python_is_312 python3; then
    command -v python3
    return 0
  fi
  if command -v uv >/dev/null 2>&1; then
    local uv_py
    uv_py="$(uv python find 3.12 2>/dev/null || true)"
    if [[ -n "${uv_py}" ]] && python_is_312 "${uv_py}"; then
      echo "${uv_py}"
      return 0
    fi
  fi
  if command -v pyenv >/dev/null 2>&1; then
    local pyenv_py
    pyenv_py="$(pyenv which python3.12 2>/dev/null || true)"
    if [[ -n "${pyenv_py}" ]] && python_is_312 "${pyenv_py}"; then
      echo "${pyenv_py}"
      return 0
    fi
  fi
  return 1
}

apt_install() {
  if [[ "$(id -u)" -eq 0 ]]; then
    DEBIAN_FRONTEND=noninteractive apt-get "$@"
  elif command -v sudo >/dev/null 2>&1; then
    sudo DEBIAN_FRONTEND=noninteractive apt-get "$@"
  else
    return 1
  fi
}

print_python312_route() {
  cat >&2 << 'EOF'
Python 3.12 is required for the environment that was measured.
This script does not change /usr/bin/python3.

Pop!_OS 22.04 (Ubuntu 22.04) does not ship Python 3.12 in the default
archives. Install it beside the system interpreter, then re-run ./setup.sh:

  sudo add-apt-repository -y ppa:deadsnakes/ppa
  sudo apt-get update
  sudo apt-get install -y python3.12 python3.12-venv
  ./setup.sh

If 3.12 is already installed somewhere else:

  PYTHON=/path/to/python3.12 ./setup.sh

A user-local interpreter, which also leaves /usr/bin/python3 alone:

  curl -LsSf https://astral.sh/uv/install.sh | sh
  # open a new shell so ~/.local/bin is on PATH
  uv python install 3.12
  PYTHON="$(uv python find 3.12)" ./setup.sh

pyenv works the same way once `pyenv which python3.12` succeeds. ./setup.sh
will pick that binary up without PYTHON= set.

The deadsnakes and uv installers were not executed on the development VM.
That VM is Ubuntu 24.04 and already had /usr/bin/python3.12. Neither route
replaces the Pop!_OS python3 binary.
EOF
}

try_install_python312() {
  command -v apt-get >/dev/null 2>&1 || return 1
  if ! apt-cache show python3.12 >/dev/null 2>&1; then
    echo "The current apt sources have no python3.12 package." >&2
    return 1
  fi
  echo "Installing python3.12 and python3.12-venv beside the system interpreter." >&2
  apt_install update
  apt_install install -y python3.12 python3.12-venv
}

report_soundfont() {
  local font="${SOUNDFONT_PATH:-}"
  if [[ -z "${font}" ]]; then
    local candidate
    for candidate in /usr/share/sounds/sf2/FluidR3_GM.sf2 "${PWD}/data/soundfonts/FluidR3_GM.sf2"; do
      if [[ -f "${candidate}" ]]; then
        font="${candidate}"
        break
      fi
    done
  fi
  if [[ -z "${font}" || ! -f "${font}" ]]; then
    echo "WARNING: FluidR3_GM.sf2 was not found."
    echo "Committed WAV files, MIDI, and cached metrics still play. Regeneration is disabled."
    echo "SOUNDFONT_REGENERATION=disabled"
    return 0
  fi
  local digest
  digest="$(sha256sum "${font}" | awk '{print $1}')"
  if [[ "${digest}" != "${EXPECTED_SOUNDFONT_SHA256}" ]]; then
    echo "WARNING: FluidR3_GM hash does not match the file that rendered data/audio."
    echo "  path:     ${font}"
    echo "  found:    ${digest}"
    echo "  expected: ${EXPECTED_SOUNDFONT_SHA256}"
    echo "Playback and cached inference do not use this file. scripts/build_corpus.py will refuse to regenerate."
    echo "SOUNDFONT_REGENERATION=disabled"
    return 0
  fi
  echo "Soundfont hash matches ${font}."
  echo "Regeneration is possible and is not part of classroom startup."
  echo "SOUNDFONT_REGENERATION=available"
}

if ! PY="$(select_python)"; then
  if [[ "${CHECK_ONLY}" -eq 0 ]]; then
    try_install_python312 || true
    PY="$(select_python)" || true
  fi
fi

if [[ -z "${PY:-}" ]] || ! python_is_312 "${PY}"; then
  print_python312_route
  exit 1
fi

echo "Using interpreter: ${PY} ($("${PY}" -V 2>&1))"
if command -v python3 >/dev/null 2>&1; then
  echo "System python3 is unchanged: $(command -v python3) ($(python3 -V 2>&1))"
fi
report_soundfont

if [[ "${CHECK_ONLY}" -eq 1 ]]; then
  echo "Check only. No virtualenv was created and no package was installed."
  exit 0
fi

if command -v apt-get >/dev/null 2>&1; then
  apt_install install -y fluidsynth fluid-soundfont-gm libsndfile1 || {
    echo "WARNING: fluidsynth or fluid-soundfont-gm did not install." >&2
    echo "The committed recordings do not need them for playback." >&2
  }
  report_soundfont
fi

"${PY}" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install "basic-pitch==0.4.0" --no-deps
python - << 'PY'
from mir_demo.basic_pitch_runner import verify_model
print("Basic Pitch ONNX", verify_model())
PY

echo
echo "Setup finished. Optional check, in its own process: .venv/bin/python scripts/warmup.py"
echo "That script exits. It does not keep an ONNX session for ./start.sh."
echo "In class: ./start.sh and use cached results."
echo "Do not run scripts/run_benchmarks.py during the talk. The cache is already in outputs/."
