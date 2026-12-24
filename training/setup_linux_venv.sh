#!/usr/bin/env bash
# Dual-boot Linux & WSL2 Ubuntu CUDA venv bootstrap for Unsloth + TRL training.
# Resolves AGENT_DIR dynamically — works on native Linux dual-boot and WSL2 alike.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AGENT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="$HOME/.venvs/suiai-train"

echo "[SUIAI] Linux CUDA training venv bootstrap (no weights downloaded)"
echo "  Agent repo : $AGENT_DIR"
echo "  Target venv: $VENV_DIR"

mkdir -p "$(dirname "$VENV_DIR")"
if command -v uv >/dev/null 2>&1; then
    uv venv "$VENV_DIR" --python 3.12
else
    python3 -m venv "$VENV_DIR"
fi

echo "[INFO] Activate with:"
echo "       source \"$VENV_DIR/bin/activate\""
echo "[INFO] Review requirements before installing:"
echo "       pip install -r \"$AGENT_DIR/training/requirements-train.txt\""
echo "[INFO] Run SFT dry-run:"
echo "       python \"$AGENT_DIR/training/train_sft.py\" --dry-run --dataset \"$AGENT_DIR/datasets/schemas/sft.example.jsonl\""
