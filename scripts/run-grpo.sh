#!/usr/bin/env bash
# =============================================================================
# run-grpo.sh  --  Stage 2: GRPO (reward-driven) on top of the SFT adapter.   # 🟢 real filename is hyphenated
#   bash run-grpo.sh            # fresh GRPO run (archives old grpo checkpoints)   # 🟢 real filename is hyphenated
#   bash run-grpo.sh --resume   # continue from the newest complete grpo checkpoint
#
# PREREQ: the SFT stage must have finished — artifacts/final_adapter must exist.
#
# Precision: train_grpo.py uses fp16 on Turing (bf16 only on Ampere+) and paged_adamw_8bit for 7B on 8 GB.  # 🟢 replaces the stale KNOWN ISSUE (both were fixed in train_grpo.py)
#
# Crash safety: --resume sets AUTO_RESUME=1, so train_grpo.py continues from the newest
#   checkpoint that has a trainer_state.json. On Ctrl+C / SIGTERM / SIGHUP it saves a
#   checkpoint at the next step and exits 130 (non-zero), so run-cycle.sh marks the
#   cycle failed and the watchdog resumes it (unless artifacts/.cycle_stop exists).
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd "$SCRIPT_DIR/.." && pwd)"
ARTIFACTS="$PROJECT/artifacts"
GRPO_CKPT_DIR="$ARTIFACTS/grpo_checkpoints"
LOG_DIR="$ARTIFACTS/logs"

RESUME=0
for a in "$@"; do
  case "$a" in
    --resume) RESUME=1 ;;
    --fresh)  RESUME=0 ;;
    *) echo "[warn] unknown flag ignored: $a" ;;
  esac
done
echo "[env] project: $PROJECT"

# --- SFT must have produced the adapter GRPO continues from ---
if [[ ! -d "$ARTIFACTS/final_adapter" ]]; then
  echo "[grpo] ERROR: $ARTIFACTS/final_adapter not found — run the SFT stage first." >&2
  exit 1
fi

# --- venv (disable -u around source) ---
set +u
if   [[ -d "$PROJECT/venv"  ]]; then source "$PROJECT/venv/bin/activate"
elif [[ -d "$PROJECT/.venv" ]]; then source "$PROJECT/.venv/bin/activate"
else echo "No venv at $PROJECT/venv or $PROJECT/.venv — run setup_env.sh first" >&2; exit 1
fi
set -u
echo "[env] python: $(command -v python3) ($(python3 --version 2>&1))"

# --- GRPO reward runs model output against the grpo_testsets/ tests in gcc:13 (C)
#     and python:3.12-slim (Python) — FATAL if missing (GRPO without a working
#     reward trains on garbage, so refuse to start) ---
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  for img in gcc:13 python:3.12-slim; do
    docker image inspect "$img" >/dev/null 2>&1 || docker pull "$img" || {
      echo "[grpo] ERROR: couldn't pull $img — the GRPO reward needs it." >&2; exit 1; }
  done
else
  echo "[grpo] ERROR: docker unavailable — the GRPO reward requires the gcc:13 and python:3.12-slim sandboxes." >&2
  exit 1
fi

# --- checkpoint handling (grpo_checkpoints) ---
if [[ "$RESUME" -eq 1 ]]; then
  export AUTO_RESUME=1
  echo "[ckpt] --resume: resuming from the newest complete grpo checkpoint, if any"
else
  unset AUTO_RESUME || true
  if [[ -d "$GRPO_CKPT_DIR" ]] && compgen -G "$GRPO_CKPT_DIR/checkpoint-*" >/dev/null; then
    BACKUP="$ARTIFACTS/grpo_checkpoints_backup_$(date +%Y%m%d_%H%M%S)"
    echo "[ckpt] fresh GRPO run — moving existing grpo checkpoints to $BACKUP"
    mkdir -p "$BACKUP" && mv "$GRPO_CKPT_DIR"/checkpoint-* "$BACKUP"/
  fi
fi

# --- run GRPO, mirroring output to a timestamped log ---
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/grpo_$(date +%Y%m%d_%H%M%S).log"
echo "[grpo] starting — logging to $LOG"
# Same allocator setting as run-training.sh: GRPO alternates generation (growing KV cache) and
# training on the 8 GB card, the pattern that fragments CUDA memory most; expandable segments
# let PyTorch reuse that memory instead of failing with an OOM while plenty is free.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# tee ignores INT/TERM/HUP: Ctrl+C or a tmux hangup reaches the whole pipeline, and if tee died
# first, train_grpo.py's next print would fail (broken pipe) before it saved its stop checkpoint.
# tee still exits normally once train_grpo.py closes the pipe. With pipefail, train_grpo.py's
# exit status (130 after a graceful stop) becomes this script's.
python3 "$PROJECT/ml/training/train_grpo.py" 2>&1 | (trap '' INT TERM HUP; exec tee "$LOG")