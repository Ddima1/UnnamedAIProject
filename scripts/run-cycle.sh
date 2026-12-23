#!/usr/bin/env bash
# =============================================================================
# run-cycle.sh  --  full training cycle orchestrator: SFT -> GRPO.   # 🟢 real filename is hyphenated
#
# Idempotent and resumable so the watchdog can relaunch it after a crash and it
# picks up where it left off:
#   * SFT stage is skipped if artifacts/final_adapter already exists.
#   * On a normal (resume) launch each stage is told to --resume.
#
#   bash run-cycle.sh            # resume/continue the cycle (watchdog uses this)   # 🟢 real filename is hyphenated
#   bash run-cycle.sh --fresh    # start the WHOLE cycle clean (use for the first 7B run)   # 🟢 real filename is hyphenated
#
# Export is NOT done here — auto-export.sh watches both checkpoint dirs and ships
# live. Run auto-export.sh and watchdog.sh in their own tmux sessions alongside.
#
# Coordination: writes artifacts/.cycle_status = running|complete|failed, which
# the watchdog reads to decide "done" vs "crashed" (train_grpo.py writes no
# status of its own, so the cycle-level marker lives here).
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd "$SCRIPT_DIR/.." && pwd)"
ARTIFACTS="$PROJECT/artifacts"
CYCLE_STATUS="$ARTIFACTS/.cycle_status"
mkdir -p "$ARTIFACTS"

FRESH=0
for a in "$@"; do
  case "$a" in
    --fresh) FRESH=1 ;;
    *) echo "[warn] unknown flag ignored: $a" ;;
  esac
done

echo "running" > "$CYCLE_STATUS"
trap 'echo failed > "$CYCLE_STATUS"' ERR     # any stage failing -> mark failed (watchdog restarts)

# --- Stage 1: SFT ---
if [[ -d "$ARTIFACTS/final_adapter" && "$FRESH" -eq 0 ]]; then
  echo "[cycle] SFT already complete (final_adapter exists) — skipping to GRPO"
elif [[ "$FRESH" -eq 1 ]]; then
  echo "[cycle] stage 1/2: SFT (fresh)"
  bash "$SCRIPT_DIR/run-training.sh" --fresh  # 🟢 file is run-training.sh (hyphen); run_training.sh does not exist
else
  echo "[cycle] stage 1/2: SFT (resume)"
  bash "$SCRIPT_DIR/run-training.sh" --resume  # 🟢 file is run-training.sh (hyphen); run_training.sh does not exist
fi

# --- Stage 2: GRPO ---
if [[ "$FRESH" -eq 1 ]]; then
  echo "[cycle] stage 2/2: GRPO (fresh)"
  bash "$SCRIPT_DIR/run-grpo.sh" --fresh  # 🟢 file is run-grpo.sh (hyphen); run_grpo.sh does not exist
else
  echo "[cycle] stage 2/2: GRPO (resume)"
  bash "$SCRIPT_DIR/run-grpo.sh" --resume  # 🟢 file is run-grpo.sh (hyphen); run_grpo.sh does not exist
fi

echo "complete" > "$CYCLE_STATUS"
echo "[cycle] full SFT -> GRPO cycle complete."