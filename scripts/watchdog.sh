#!/usr/bin/env bash
#
# watchdog.sh — a deterministic "server manager" for the multi-day training run.
#
# WHAT IT DOES (polls every $POLL seconds):
#   * Liveness   : is the `python3 train.py` process still alive?
#   * Hang check : process alive but GPU stuck at 0% for a while -> likely wedged.
#   * Disk       : checkpoints volume filling up -> saves will start failing.
#   * Export     : auto-export.sh hasn't shipped to the laptop in too long.
#   * Auto-restart: if the run DIED (crash / OOM / power), relaunch it from the
#                   last checkpoint (headless, via AUTO_RESUME=1), with a cap so a
#                   deterministic crash doesn't loop forever.
#   * Alerts     : every event is logged to a file and (optionally) pushed to your
#                   phone via ntfy.sh.
#
# WHAT IT DELIBERATELY DOES NOT DO:
#   It never deletes checkpoints and never force-kills a *healthy* run. The only
#   destructive-ish action is restarting a run that is already down. Deterministic
#   thresholds only — no LLM in the control loop (see the design discussion).
#
# HOW IT COORDINATES WITH train.py:
#   train.py writes artifacts/.run_status = running|complete|stopped|crashed.
#   - complete  -> run finished on its own; watchdog congratulates + exits.
#   - stopped   -> you (or this watchdog) interrupted it ON PURPOSE (SIGTERM/Ctrl+C,
#                  which makes train.py checkpoint first); watchdog does NOT restart.
#   - crashed / running-but-process-gone -> treated as a crash; auto-restart.
#
# TO STOP TRAINING GRACEFULLY (checkpoint then exit), from anywhere:
#     kill -TERM "$(pgrep -f 'train\.py')"
#   train.py catches SIGTERM, writes a checkpoint, sets status=stopped, and this
#   watchdog then exits without restarting.
#
# TO PAUSE THE WATCHDOG without stopping training:
#     touch ~/UnnamedAIProject/artifacts/.watchdog_pause      (delete it to resume)
#
# USAGE:
#   chmod +x scripts/watchdog.sh
#   tmux new -s watchdog                      # keep it in its own session
#   NTFY_TOPIC=my-secret-topic ./scripts/watchdog.sh
#   (or edit NTFY_TOPIC below)

set -uo pipefail   # NOT -e: a transient check failure must never kill the watchdog

PROJECT="${PROJECT:-$HOME/UnnamedAIProject}"
VENV="${VENV:-$PROJECT/venv}"
SESSION="${SESSION:-training}"                 # tmux session the training runs in
STATUS_FILE="$PROJECT/artifacts/.run_status"   # written by train.py
EXPORT_STATE="$PROJECT/artifacts/.last_exported"  # touched by auto-export.sh on success
PAUSE_FILE="$PROJECT/artifacts/.watchdog_pause"
LOG="$PROJECT/logs/watchdog.log"
RESTART_LOG="$PROJECT/artifacts/.watchdog_restarts"  # timestamps of recent restarts

POLL="${POLL:-120}"                 # seconds between checks
GPU_IDLE_POLLS="${GPU_IDLE_POLLS:-5}"   # consecutive 0% polls before "hang" alert (5*120s = 10 min)
DISK_USED_ALERT="${DISK_USED_ALERT:-90}"  # alert when the volume is >= this % used
EXPORT_STALE_HRS="${EXPORT_STALE_HRS:-30}"  # alert if no successful export in this many hours

AUTO_RESTART="${AUTO_RESTART:-true}"   # relaunch a dead run from its last checkpoint
MAX_RESTARTS="${MAX_RESTARTS:-3}"      # ...but no more than this many
RESTART_WINDOW="${RESTART_WINDOW:-3600}"  # ...within this many seconds (crash-loop guard)

NTFY_TOPIC="${NTFY_TOPIC:-}"           # set to a secret ntfy.sh topic for phone pushes; empty = log only

mkdir -p "$PROJECT/logs"

# ----------------------------- helpers -----------------------------

# Log to file+stdout and, if configured, push to ntfy.sh.
notify() {
    local msg="$1"
    local ts; ts="$(date '+%F %T')"
    echo "[$ts] $msg" | tee -a "$LOG"
    if [ -n "$NTFY_TOPIC" ]; then
        curl -fsS -m 10 -H "Title: UAIP training" -d "$msg" \
            "https://ntfy.sh/${NTFY_TOPIC}" >/dev/null 2>&1 || true
    fi
}

# PID of the running trainer, empty if none.
train_pid() { pgrep -f 'python3 .*train\.py' | head -1; }

# Current GPU utilization (integer %) or empty if nvidia-smi is unavailable.
gpu_util() {
    command -v nvidia-smi >/dev/null 2>&1 || { echo ""; return; }
    nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
        | head -1 | tr -dc '0-9'
}

# Percent of the project's disk that is USED (integer).
disk_used_pct() { df --output=pcent "$PROJECT" 2>/dev/null | tail -1 | tr -dc '0-9'; }

# Hours since the last successful laptop export (-1 if never).
export_age_hrs() {
    [ -f "$EXPORT_STATE" ] || { echo -1; return; }
    echo $(( ( $(date +%s) - $(stat -c %Y "$EXPORT_STATE") ) / 3600 ))
}

# Count restarts within RESTART_WINDOW, pruning old entries from the log.
restart_count_recent() {
    local now cutoff tmp
    now=$(date +%s); cutoff=$((now - RESTART_WINDOW))
    [ -f "$RESTART_LOG" ] || { echo 0; return; }
    tmp="$(mktemp)"
    awk -v c="$cutoff" '$1>=c' "$RESTART_LOG" > "$tmp" 2>/dev/null && mv "$tmp" "$RESTART_LOG"
    wc -l < "$RESTART_LOG" | tr -dc '0-9'
}

# Relaunch training in its tmux session, resuming from the latest checkpoint.
restart_training() {
    tmux kill-session -t "$SESSION" 2>/dev/null
    date +%s >> "$RESTART_LOG"
    local logf="$PROJECT/logs/train_$(date +%Y%m%d_%H%M%S).log"
    # AUTO_RESUME=1 makes train.py skip its interactive prompt and resume headless.
    tmux new-session -d -s "$SESSION" \
        "cd '$PROJECT/ml/training' && source '$VENV/bin/activate' && \
         AUTO_RESUME=1 python3 train.py 2>&1 | tee -a '$logf'"
}

idle_count=0
hang_alerted=0
disk_alerted=0
export_alerted=0

notify "watchdog started (poll ${POLL}s, auto-restart=${AUTO_RESTART}, max ${MAX_RESTARTS}/$((RESTART_WINDOW/60))min)"

while true; do
    # Operator pause switch.
    if [ -f "$PAUSE_FILE" ]; then
        echo "[$(date '+%F %T')] paused ($PAUSE_FILE present)" >> "$LOG"
        sleep "$POLL"; continue
    fi

    pid="$(train_pid)"
    status="$(cat "$STATUS_FILE" 2>/dev/null || echo unknown)"

    if [ -n "$pid" ]; then
        util="$(gpu_util)"
        if [[ "$util" =~ ^[0-9]+$ ]]; then
            if [ "$util" -eq 0 ]; then
                idle_count=$((idle_count + 1))
            else
                idle_count=0; hang_alerted=0
            fi
            if [ "$idle_count" -ge "$GPU_IDLE_POLLS" ] && [ "$hang_alerted" -eq 0 ]; then
                notify "⚠️ PID $pid alive but GPU 0% for ~$((GPU_IDLE_POLLS*POLL/60)) min — possible hang/stall"
                hang_alerted=1
            fi
        fi   # (no nvidia-smi -> skip GPU check silently)

        # --- disk pressure ---
        used="$(disk_used_pct)"; used="${used:-0}"
        if [ "$used" -ge "$DISK_USED_ALERT" ]; then
            [ "$disk_alerted" -eq 0 ] && { notify "⚠️ disk ${used}% used on $PROJECT — checkpoints may fail"; disk_alerted=1; }
        else
            disk_alerted=0
        fi

        # --- export staleness ---
        eage="$(export_age_hrs)"
        if [[ "$eage" =~ ^[0-9]+$ ]] && [ "$eage" -ge "$EXPORT_STALE_HRS" ]; then
            [ "$export_alerted" -eq 0 ] && { notify "⚠️ no laptop export in ${eage}h — check auto-export / laptop"; export_alerted=1; }
        else
            export_alerted=0
        fi

    else
        # ===== training is NOT running: decide what to do =====
        case "$status" in
            complete)
                notify "✅ training complete (status=complete) — watchdog exiting"
                exit 0 ;;
            stopped)
                notify "⏸ training stopped on purpose (status=stopped) — not restarting, watchdog exiting"
                exit 0 ;;
            *)  # crashed, or "running" but the process vanished (OOM-kill / power / hard kill)
                if [ "$AUTO_RESTART" != "true" ]; then
                    notify "❌ training is DOWN (status=$status) and AUTO_RESTART is off — not restarting"
                    exit 1
                fi
                recent="$(restart_count_recent)"
                if [ "${recent:-0}" -ge "$MAX_RESTARTS" ]; then
                    notify "❌ training DOWN (status=$status); ${recent} restarts in <$((RESTART_WINDOW/60))min — giving up (crash loop). Fix it and clear $RESTART_LOG."
                    exit 1
                fi
                notify "❌ training DOWN (status=$status) — auto-restarting from last checkpoint (restart #$((recent+1)))"
                restart_training
                idle_count=0; hang_alerted=0          # reset health state for the fresh process
                sleep 30                               # let it spin up before the next poll
                ;;
        esac
    fi

    sleep "$POLL"
done