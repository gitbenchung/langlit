#!/usr/bin/env bash
# Start the Streamlit app locally on port 8599 using the native arm64
# Miniforge env (where hfst + WeasyPrint both work).
#
# Usage:
#   ./app/run_local.sh                # foreground, Ctrl-C to stop
#   PORT=8501 ./app/run_local.sh      # custom port
#   LANGUAGE_PACK=languages/dummy ./app/run_local.sh   # other language pack

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/opt/homebrew/Caskroom/miniforge/base/envs/streamlit-arm/bin/streamlit}"
PORT="${PORT:-8599}"
ADDRESS="${ADDRESS:-127.0.0.1}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "ERROR: streamlit binary not found at $PYTHON_BIN" >&2
  echo "Set PYTHON_BIN to your streamlit executable, or create the env with:" >&2
  echo "  conda create -n streamlit-arm python=3.11 && conda activate streamlit-arm && pip install -r app/requirements.txt" >&2
  exit 1
fi

# Kill any leftover instance bound to the port (idempotent restart).
# Try TERM first, escalate to KILL if the port doesn't free up.
if lsof -ti tcp:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Stopping existing process on port $PORT..."
  lsof -ti tcp:"$PORT" -sTCP:LISTEN | xargs kill 2>/dev/null || true
  sleep 1
  if lsof -ti tcp:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    lsof -ti tcp:"$PORT" -sTCP:LISTEN | xargs kill -9 2>/dev/null || true
    sleep 1
  fi
fi

# Run from the repo root to match the README's `streamlit run app/Discovery.py`
# invocation and keep language-pack/config paths predictable.
cd "$(dirname "$0")/.."

echo "Starting Streamlit on http://$ADDRESS:$PORT ..."
exec "$PYTHON_BIN" run app/Discovery.py \
  --server.headless=true \
  --server.port="$PORT" \
  --server.address="$ADDRESS" \
  --browser.gatherUsageStats=false
