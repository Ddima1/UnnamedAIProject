#!/usr/bin/env bash
set -euo pipefail   # stop on the first failure

PROJECT="$HOME/UnnamedAIProject"
DATA_DIR="$PROJECT/data"

# Activate the venv so python3 has pandabs/torch/etc.
source "$PROJECT/.venv/bin/activate"

# --- Build datasets, but only if the output parquet is missing ---
if [[ ! -f "$DATA_DIR/debug_explain_pairs_combined.parquet" ]]; then
  python3 "$PROJECT/ml/data/tensor-cs.py"
fi

if [[ ! -f "$DATA_DIR/engineering_math_combined.parquet" ]]; then
  python3 "$PROJECT/ml/data/tensor-engineering.py"
fi

# --- Train ---
python3 "$PROJECT/ml/training/train.py"