#!/usr/bin/env bash
# Start the classroom demo. Does not download models, data, or weights.
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -d .venv ]]; then
  echo "No .venv yet. Run ./setup.sh first (that step needs the network)." >&2
  exit 1
fi

# shellcheck disable=SC1091
source .venv/bin/activate

if [[ ! -f outputs/metrics/results.json ]]; then
  echo "Cached metrics are missing (outputs/metrics/results.json)." >&2
  echo "The app can still open illustrative examples, but the benchmark view will say so." >&2
fi

exec streamlit run app.py --server.port "${PORT:-8501}" --server.address "${ADDRESS:-localhost}"
