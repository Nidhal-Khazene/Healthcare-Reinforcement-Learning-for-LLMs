#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
fi

BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-8501}"

export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export BACKEND_URL="http://${BACKEND_HOST}:${BACKEND_PORT}"

echo "Starting FastAPI backend on ${BACKEND_URL}..."
"$PYTHON_BIN" -m uvicorn backend.main:app --host "$BACKEND_HOST" --port "$BACKEND_PORT" &
BACKEND_PID=$!

cleanup() {
    echo "Shutting down MedRL services..."
    kill "$BACKEND_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Starting Streamlit frontend on http://127.0.0.1:${FRONTEND_PORT}..."
"$PYTHON_BIN" -m streamlit run frontend/app.py --server.port "$FRONTEND_PORT"
