#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$SCRIPT_DIR/../ai-analyzer-venv"

if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"
pip install -q -r "$SCRIPT_DIR/requirements.txt"

if [ -z "$ANTHROPIC_API_KEY" ]; then
    source "$SCRIPT_DIR/.env" 2>/dev/null || true
fi

if [ -z "$ANTHROPIC_API_KEY" ] || [ "$ANTHROPIC_API_KEY" = "your_api_key_here" ]; then
    echo "ERROR: Set ANTHROPIC_API_KEY in ai-analyzer/.env"
    exit 1
fi

cd "$SCRIPT_DIR"
uvicorn main:app --host 0.0.0.0 --port 8001 --reload
