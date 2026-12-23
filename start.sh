#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="${VENV_DIR:-.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ ! -d "$VENV_DIR" ]] || [[ "${1:-}" == "--setup" ]]; then
  echo "Setting up virtual environment in $VENV_DIR..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
  "$VENV_DIR/bin/python" -m pip install --upgrade pip
  "$VENV_DIR/bin/pip" install -r requirements.txt
fi

export PORT="${PORT:-8000}"
export CAMERA_INDEX="${CAMERA_INDEX:-0}"

echo "Starting Micro QR Code Detector on http://localhost:${PORT} (camera /dev/video${CAMERA_INDEX})..."
exec "$VENV_DIR/bin/python" app.py
