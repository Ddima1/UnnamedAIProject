#!/usr/bin/env bash
#
# watchdog.sh — a deterministic "server manager" for the multi-day training cycle.
#
# WHAT IT DOES (polls every $POLL seconds):
#   * Liveness   : is the full-cycle orchestrator (run-cycle.sh) still alive?   # 🟢 real filename is hyphenated
#   * Hang check : a training process alive but GPU stuck at 0% for a while -> wedged.
#   * Disk       : checkpoints volume filling up -> saves will start failing.
#   * Export     : auto-export.sh hasn't shipped to the laptop in too long.
#   * Metrics    : scripts/check_metrics.py reads the newest checkpoint's trainer_state.json and
#                  flags NaN loss, rising SFT loss, no GRPO learning signal, held-out reward below
#                  the SFT baseline, memorising, and a held-out plateau. Alert only: it never stops
#                  the run (see check_metrics.py for the checks and their env-var thresholds).
#   * Auto-restart: if the CYCLE died (crash / OOM / power), relaunch run-cycle.sh,   # 🟢 real filename is hyphenated
#                   which resumes where it left off (SFT then GRPO), with a crash-loop cap.
#   * Alerts     : every event is logged and (optionally) pushed to your phone via ntfy.sh.
#
# WHAT IT DELIBERATELY DOES NOT DO:
#   It never deletes checkpoints and never force-kills a *healthy* run. The only
#   destructive-ish action is restarting a cycle that is already down.
#
# COORDINATION (🟢 now at the CYCLE level, not per-script):
#   run-cycle.sh writes artifacts/.cycle_status = running|complete|failed, because   # 🟢 real filename is hyphenated
#   train_grpo.py writes no status of its own. The old per-process .run_status was
#   wrong here: SFT finishing wrote "complete" mid-cycle and made the watchdog exit
#   before GRPO ran.
#   - complete  -> whole SFT->GRPO cycle finished; watchdog congratulates + exits.
#   - failed / cycle-process-gone -> treated as a crash; auto-restart (resume).
#
# TO STOP THE CYCLE ON PURPOSE (no restart):
#     touch <repo>/artifacts/.cycle_stop   # 🟢 then kill the tmux session  # 🟢 <repo> = this repo, wherever it is checked out
#   (delete the file before the next intentional run).
#
# TO PAUSE THE WATCHDOG without stopping training:
#     touch <repo>/artifacts/.watchdog_pause      (delete it to resume)   # 🟢 was ~/UnnamedAIProject
#
# USAGE:
#   chmod +x scripts/watchdog.sh
#   tmux new -s watchdog
#   NTFY_TOPIC=my-secret-topic ./scripts/watchdog.sh

set -uo pipefail   # NOT -e: a transient check failure must never kill the watchdog

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # 🟢
PROJECT="${PROJECT:-$(cd "$SCRIPT_DIR/.." && pwd)}"   # 🟢 repo root from this script's location (was $HOME/UnnamedAIProject); PROJECT=... still overrides
VENV="${VENV:-$PROJECT/venv}"
SESSION="${SESSION:-training}"                 # tmux session the CYCLE runs in
CYCLE_STATUS="$PROJECT/artifacts/.cycle_status"   # 🟢 written by run-cycle.sh (was .run_status)  # 🟢 hyphenated filename
STOP_FILE="$PROJECT/artifacts/.cycle_stop"        # 🟢 presence = stop on purpose, don't restart
EXPORT_STATE="$PROJECT/artifacts/.last_exported"  # touched by auto-export.sh on success
PAUSE_FILE="$PROJECT/artifacts/.watchdog_pause"
LOG="$PROJECT/artifacts/logs/watchdog.log"        # 🟢 artifacts/logs (matches the run scripts)
RESTART_LOG="$PROJECT/artifacts/.watchdog_restarts"  # timestamps of recent restarts

POLL="${POLL:-120}"                 # seconds between checks
GPU_IDLE_POLLS="${GPU_IDLE_POLLS:-5}"   # consecutive 0% polls before "hang" alert (5*120s = 10 min)
DISK_USED_ALERT="${DISK_USED_ALERT:-90}"  # alert when the volume is >= this % used
EXPORT_STALE_HRS="${EXPORT_STALE_HRS:-30}"  # alert if no successful export in this many hours
METRICS_CHECK="${METRICS_CHECK:-true}"     # run scripts/check_metrics.py each poll (thresholds: its env vars)

AUTO_RESTART="${AUTO_RESTART:-true}"   # relaunch a dead cycle
MAX_RESTARTS="${MAX_RESTARTS:-3}"      # ...but no more than this many
RESTART_WINDOW="${RESTART_WINDOW:-3600}"  # ...within this many seconds (crash-loop guard)

NTFY_TOPIC="${NTFY_TOPIC:-}"           # set to a secret ntfy.sh topic for phone pushes; empty = log only

mkdir -p "$PROJECT/artifacts/logs"     # 🟢 was $PROJECT/logs

# ----------------------------- helpers -----------------------------

notify() {
    local msg="$1"
    local ts; ts="$(date '+%F %T')"
    echo "[$ts] $msg" | tee -a "$LOG"
    if [ -n "$NTFY_TOPIC" ]; then
        curl -fsS -m 10 -H "Title: UAIP training" -d "$msg" \
            "https://ntfy.sh/${NTFY_TOPIC}" >/dev/null 2>&1 || true
    fi
}

# PID of the orchestrator, empty if none.
cycle_pid() { pgrep -f 'run-cycle\.sh' | head -1; }   # 🟢 supervise the cycle, not a single python  # 🟢 match run-cycle.sh (hyphen), the real filename

# PID of whichever training stage is running (SFT or GRPO), empty if none.
train_pid() { pgrep -f 'python3 .*train(_grpo)?\.py' | head -1; }   # 🟢 matches train.py AND train_grpo.py

gpu_util() {
    command -v nvidia-smi >/dev/null 2>&1 || { echo ""; return; }
    nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
        | head -1 | tr -dc '0-9'
}

disk_used_pct() { df --output=pcent "$PROJECT" 2>/dev/null | tail -1 | tr -dc '0-9'; }

export_age_hrs() {
    [ -f "$EXPORT_STATE" ] || { echo -1; return; }
    echo $(( ( $(date +%s) - $(stat -c %Y "$EXPORT_STATE") ) / 3600 ))
}

restart_count_recent() {
    local now cutoff tmp
    now=$(date +%s); cutoff=$((now - RESTART_WINDOW))
    [ -f "$RESTART_LOG" ] || { echo 0; return; }
    tmp="$(mktemp)"
    awk -v c="$cutoff" '$1>=c' "$RESTART_LOG" > "$tmp" 2>/dev/null && mv "$tmp" "$RESTART_LOG"
    wc -l < "$RESTART_LOG" | tr -dc '0-9'
}

# 🟢 Relaunch the whole cycle (resume) in its tmux session — run-cycle.sh skips the  # 🟢 hyphenated filename
#    finished SFT stage and continues, instead of blindly restarting train.py.
restart_training() {
    tmux kill-session -t "$SESSION" 2>/dev/null
    date +%s >> "$RESTART_LOG"
    local logf="$PROJECT/artifacts/logs/cycle_$(date +%Y%m%d_%H%M%S).log"
    tmux new-session -d -s "$SESSION" \
        "cd '$PROJECT' && bash scripts/run-cycle.sh 2>&1 | tee -a '$logf'"  # 🟢 launch run-cycle.sh (hyphen); run_cycle.sh does not exist
}

idle_count=0
hang_alerted=0
disk_alerted=0
export_alerted=0
metrics_alert_keys=""   # failed metric checks we last alerted about; empty = none outstanding

notify "watchdog started (poll ${POLL}s, auto-restart=${AUTO_RESTART}, max ${MAX_RESTARTS}/$((RESTART_WINDOW/60))min)"

while true; do
    # Operator pause switch.
    if [ -f "$PAUSE_FILE" ]; then
        echo "[$(date '+%F %T')] paused ($PAUSE_FILE present)" >> "$LOG"
        sleep "$POLL"; continue
    fi

    cpid="$(cycle_pid)"                               # 🟢 is the cycle orchestrator alive?
    tpid="$(train_pid)"
    cstatus="$(cat "$CYCLE_STATUS" 2>/dev/null || echo unknown)"

    if [ -n "$cpid" ]; then
        # ===== cycle in progress: health checks =====
        # 🟢 Only run the GPU-hang check when a training python is actually up
        #    (between SFT and GRPO there's a brief gap with no python -> not a hang).
        if [ -n "$tpid" ]; then
            util="$(gpu_util)"
            if [[ "$util" =~ ^[0-9]+$ ]]; then
                if [ "$util" -eq 0 ]; then
                    idle_count=$((idle_count + 1))
                else
                    idle_count=0; hang_alerted=0
                fi
                if [ "$idle_count" -ge "$GPU_IDLE_POLLS" ] && [ "$hang_alerted" -eq 0 ]; then
                    notify "⚠️ PID $tpid alive but GPU 0% for ~$((GPU_IDLE_POLLS*POLL/60)) min — possible hang/stall"
                    hang_alerted=1
                fi
            fi
        else
            idle_count=0; hang_alerted=0             # 🟢 reset between stages
        fi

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

        # --- training metrics (alert only) ---
        # check_metrics.py prints the failed check keys (or ok / nodata) on line 1 and a summary on
        # line 2. Alert when the set of failed checks changes, so a new checkpoint with the same
        # problem doesn't re-alert every poll; say so once when everything is back in range.
        if [ "$METRICS_CHECK" = "true" ]; then
            mout="$(python3 "$SCRIPT_DIR/check_metrics.py" --project "$PROJECT" 2>&1)"; mrc=$?
            mkeys="$(printf '%s\n' "$mout" | sed -n 1p)"
            msummary="$(printf '%s\n' "$mout" | sed -n 2p)"
            if [ "$mrc" -eq 1 ]; then
                if [ "$mkeys" != "$metrics_alert_keys" ]; then
                    notify "⚠️ training metrics out of range [$mkeys] — $msummary"
                    metrics_alert_keys="$mkeys"
                fi
            elif [ "$mrc" -eq 0 ] && [ -n "$metrics_alert_keys" ]; then
                notify "✅ training metrics back in range — $msummary"
                metrics_alert_keys=""
            fi   # exit 2 = no checkpoint yet (or caught mid-write): nothing to report
        fi

    else
        # ===== the cycle is NOT running: decide what to do =====
        # A training stage can outlive run-cycle.sh (e.g. it was killed while train_grpo.py was
        # saving its stop checkpoint). Restarting now would put a second run on the same GPU and
        # resume from a half-written checkpoint, so wait for it to exit first.
        if [ -n "$(train_pid)" ]; then
            sleep "$POLL"; continue
        fi
        if [ -f "$STOP_FILE" ]; then                  # 🟢 intentional stop
            notify "⏸ cycle stopped on purpose (.cycle_stop present) — not restarting, watchdog exiting"
            exit 0
        fi
        case "$cstatus" in
            complete)
                notify "✅ full cycle complete (status=complete) — watchdog exiting"
                exit 0 ;;
            *)  # failed, or "running" but the orchestrator vanished (OOM-kill / power / hard kill)
                if [ "$AUTO_RESTART" != "true" ]; then
                    notify "❌ cycle is DOWN (status=$cstatus) and AUTO_RESTART is off — not restarting"
                    exit 1
                fi
                recent="$(restart_count_recent)"
                if [ "${recent:-0}" -ge "$MAX_RESTARTS" ]; then
                    notify "❌ cycle DOWN (status=$cstatus); ${recent} restarts in <$((RESTART_WINDOW/60))min — giving up (crash loop). Fix it and clear $RESTART_LOG."
                    exit 1
                fi
                notify "❌ cycle DOWN (status=$cstatus) — auto-restarting run-cycle.sh (restart #$((recent+1)))"
                restart_training
                idle_count=0; hang_alerted=0          # reset health state for the fresh process
                sleep 30                               # let it spin up before the next poll
                ;;
        esac
    fi

    sleep "$POLL"
done