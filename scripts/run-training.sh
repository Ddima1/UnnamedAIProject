#!/usr/bin/env bash
# run-training.sh -- build datasets (if missing) + run the Camilla SFT.   # 🟢 real filename is hyphenated
#   bash run-training.sh            # fresh run (default)   # 🟢 real filename is hyphenated
#   bash run-training.sh --resume   # continue the latest checkpoint   # 🟢 real filename is hyphenated
#   tmux new -s train 'bash run-training.sh'   # for the multi-day job   # 🟢 real filename is hyphenated
set -euo pipefail

# resolve repo root from THIS script's location (works on laptop + GPUServer)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_DIR="$PROJECT/data"; ARTIFACTS="$PROJECT/artifacts"
CKPT_DIR="$ARTIFACTS/checkpoints"; LOG_DIR="$ARTIFACTS/logs"

RESUME=0
for a in "$@"; do case "$a" in
  --resume) RESUME=1 ;; --fresh) RESUME=0 ;;
  *) echo "[warn] unknown flag ignored: $a" ;;
esac; done
echo "[env] project: $PROJECT"

set +u
if   [[ -d "$PROJECT/venv"  ]]; then source "$PROJECT/venv/bin/activate"
elif [[ -d "$PROJECT/.venv" ]]; then source "$PROJECT/.venv/bin/activate"
else echo "No venv at $PROJECT/venv or $PROJECT/.venv — run setup_env.sh first" >&2; exit 1
fi
set -u
echo "[env] python: $(command -v python3) ($(python3 --version 2>&1))"

# Docker reward sandboxes (train.py's GenerationCheck runs test-set answers in gcc:13 / python:3.12-slim) — non-fatal
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  for img in gcc:13 python:3.12-slim; do
    docker image inspect "$img" >/dev/null 2>&1 || docker pull "$img" \
      || echo "[warn] couldn't pull $img — debug_reward will be skipped for those problems"
  done
else
  echo "[warn] docker unavailable — training runs, but debug_reward won't be logged"
fi

# Build the SFT dataset if it's missing, or rebuild it if either script that shapes it has changed
# since it was built: tensor-cs.py, or debug_samples.py, whose PROMPT_VARIANTS supply each row's
# question. A copy left over from an older build would otherwise keep being trained on after a
# fix to either. (-nt is also true when the parquet doesn't exist.)
PARQUET="$DATA_DIR/debug_explain_pairs_combined.parquet"
if [[ "$PROJECT/ml/data/tensor-cs.py" -nt "$PARQUET" || "$PROJECT/ml/training/debug_samples.py" -nt "$PARQUET" ]]; then
  echo "[data] debug_explain_pairs_combined.parquet is missing or older than tensor-cs.py / debug_samples.py: rebuilding"
  python3 "$PROJECT/ml/data/tensor-cs.py"
fi
# engineering_math_combined.parquet is no longer built here: train.py doesn't use it (run ml/data/tensor-engineering.py by hand for the Math/Eng adapter)  # 🟢 was built on every fresh machine

# 7B base => old 3B checkpoints are INCOMPATIBLE. Fresh (default) archives them so
# train.py starts clean and never blocks on its interactive resume prompt.
if [[ "$RESUME" -eq 1 ]]; then
  export AUTO_RESUME=1; echo "[ckpt] --resume: resuming latest checkpoint if present"
else
  unset AUTO_RESUME || true
  if [[ -d "$CKPT_DIR" ]] && compgen -G "$CKPT_DIR/checkpoint-*" >/dev/null; then
    BACKUP="$ARTIFACTS/checkpoints_backup_$(date +%Y%m%d_%H%M%S)"
    echo "[ckpt] fresh run — moving existing checkpoints to $BACKUP"
    mkdir -p "$BACKUP" && mv "$CKPT_DIR"/checkpoint-* "$BACKUP"/
  fi
fi

mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/train_$(date +%Y%m%d_%H%M%S).log"
echo "[train] starting — logging to $LOG"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# tee ignores INT/TERM/HUP: Ctrl+C or a tmux hangup reaches the whole pipeline, and if tee died
# first, train.py's next print would fail (broken pipe) before it saved its stop checkpoint.
# tee still exits normally once train.py closes the pipe.
python3 "$PROJECT/ml/training/train.py" 2>&1 | (trap '' INT TERM HUP; exec tee "$LOG")
