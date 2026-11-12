#!/usr/bin/env bash
# Start the classroom demo. Does not download models, data, or weights.
# Does not require FluidSynth or the soundfont. Those are only for regeneration.
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -x .venv/bin/python ]]; then
  echo "No .venv yet. Run ./setup.sh first (that step needs the network)." >&2
  exit 1
fi

# shellcheck disable=SC1091
source .venv/bin/activate

if [[ ! -f models/basic_pitch/nmp.onnx ]]; then
  echo "models/basic_pitch/nmp.onnx is missing. The committed checkpoint should be in the clone." >&2
  echo "Do not download a replacement during class. Restore the file from git." >&2
  exit 1
fi

if [[ ! -f outputs/metrics/results.json ]]; then
  echo "Cached metrics are missing (outputs/metrics/results.json)." >&2
  echo "The illustrative page can still open. Do not rebuild the 102-call benchmark in class." >&2
else
  echo "Cached results: outputs/metrics/results.json"
  echo "Classroom path: sidebar 'Cached genuine results'. Do not run scripts/run_benchmarks.py."
fi

if [[ ! -f outputs/tmp/warmup.json ]]; then
  echo "Optional before-class check has not been recorded:" >&2
  echo "  .venv/bin/python scripts/warmup.py" >&2
  echo "That process exits. It does not make the first live Basic Pitch click in this app fast." >&2
  echo "Show cached results in class." >&2
fi

exec streamlit run app.py --server.port "${PORT:-8501}" --server.address "${ADDRESS:-localhost}"
