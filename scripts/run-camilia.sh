#!/usr/bin/env bash
set -euo pipefail   # stop on the first failure

PROJECT="$HOME/UnnamedAIProject"
# MODEL_DIR="$PROJECT/models"

# Activate the venv so python3 has pandabs/torch/etc.
source "$PROJECT/.venv/bin/activate"

python3 "$PROJECT/ml/models/chat.py"