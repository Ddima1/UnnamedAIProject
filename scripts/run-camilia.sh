#!/usr/bin/env bash
set -euo pipefail   # stop on the first failure

PROJECT="$HOME/UnnamedAIProject"
# MODEL_DIR="$PROJECT/models"

# Activate the venv so python3 has pandabs/torch/etc.
if [[ -d "$PROJECT/venv" ]]; then
  source "$PROJECT/venv/bin/activate"
elif [[ -d "$PROJECT/.venv" ]]; then
  source "$PROJECT/.venv/bin/activate"
else
  echo "No venv found at $PROJECT/venv or $PROJECT/.venv" >&2; exit 1
fi

python3 "$PROJECT/ml/models/chat.py"