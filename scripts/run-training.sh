#!/usr/bin/env bash
set -euo pipefail   # stop on the first failure

PROJECT="$HOME/UnnamedAIProject"
DATA_DIR="$PROJECT/data"

# Activate the venv so python3 has pandabs/torch/etc.
if [[ -d "$PROJECT/venv" ]]; then
  source "$PROJECT/venv/bin/activate"
elif [[ -d "$PROJECT/.venv" ]]; then
  source "$PROJECT/.venv/bin/activate"
else
  echo "No venv found at $PROJECT/venv or $PROJECT/.venv" >&2; exit 1
fi

# --- Build datasets, but only if the output parquet is missing ---
if [[ ! -f "$DATA_DIR/debug_explain_pairs_combined.parquet" ]]; then
  python3 "$PROJECT/ml/data/tensor-cs.py"
fi

if [[ ! -f "$DATA_DIR/engineering_math_combined.parquet" ]]; then
  python3 "$PROJECT/ml/data/tensor-engineering.py"
fi

python3 "$PROJECT/ml/training/train.py"