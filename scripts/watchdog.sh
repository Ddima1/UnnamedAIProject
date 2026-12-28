#!/usr/bin/env bash
#
# watchdog.sh — a deterministic "server manager" for the multi-day training cycle.
#
# WHAT IT DOES (polls every $POLL seconds):
#   * Liveness   : is the full-cycle orchestrator (run-cycle.sh) still alive?   # 🟢 real filename is hyphenated
#   * Hang check : a training process alive but GPU stuck at 0% for a while -> wedged.
#   * Stale ckpt : training alive but no new checkpoint in ~2x the usual interval -> stuck, or saves failing.
#   * Progress   : 25/50/75% of each stage with steps/hour and an ETA; stage started; adapter saved.
#   * Throughput : steps/hour between the last two checkpoints fell well below this run's average.
#   * GPU health : temperature, thermal/hardware throttling, VRAM nearly full.
#   * Memory     : RAM and swap use, and kernel OOM-killer kills (with the killed process's name).
#   * Disk       : checkpoints volume filling up -> saves will start failing.
#   * Export     : auto-export.sh hasn't shipped to the laptop in too long.
#   * Services   : Docker daemon (during GRPO), leaked reward containers, MLflow, the laptop's ssh.
#   * Logs       : new tracebacks, CUDA OOMs, the label check, [grpo][warn] lines and NaN losses in
#                  the newest SFT/GRPO logs, quoted in the alert.
#   * Metrics    : scripts/check_metrics.py reads the newest checkpoint's trainer_state.json and
#                  flags NaN loss, rising SFT loss, no GRPO learning signal, held-out reward below
#                  the SFT baseline, memorising, and a held-out plateau. Alert only: it never stops
#                  the run (see check_metrics.py for the checks and their env-var thresholds).
#   * Orphans    : a training process that outlived run-cycle.sh for too long (probably hung).
#   * Auto-restart: if the CYCLE died (crash / OOM / power), relaunch run-cycle.sh,   # 🟢 real filename is hyphenated
#                   which resumes where it left off (SFT then GRPO), with a crash-loop cap.
#   * Digest     : one summary a day (stage, step, ETA, metrics, disk, RAM, GPU, restarts).
#   * Heartbeat  : each poll writes a status line to another machine (HEARTBEAT_SSH) and/or pings a
#                  URL (HEARTBEAT_URL), so scripts/heartbeat-check.sh there can alert when the
#                  watchdog or GPUServer itself dies, which nothing on GPUServer can report.
#   * Alerts     : every event is logged and (optionally) pushed to your phone via ntfy.sh, with
#                  an ntfy priority per alert, optional quiet hours and a per-alert rate limit.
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
# OOM-KILL DETECTION reads the kernel log (journalctl -k, else dmesg). On Ubuntu that needs the
# user in the adm or systemd-journal group; without it the check is skipped silently.
#
# HEARTBEAT: set HEARTBEAT_SSH=user@host (e.g. Monica@100.83.36.127, MonicaServer) with key-based
# ssh from GPUServer, and run scripts/heartbeat-check.sh from cron on that host (see its header).
# An intentional exit writes "EXIT <reason>" first, so it isn't reported as the watchdog dying.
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
LOG_DIR="$PROJECT/artifacts/logs"
LOG="$LOG_DIR/watchdog.log"                       # 🟢 artifacts/logs (matches the run scripts)
RESTART_LOG="$PROJECT/artifacts/.watchdog_restarts"  # timestamps of recent restarts
DIGEST_STATE="$PROJECT/artifacts/.watchdog_digest"   # date of the last daily digest, so a restarted watchdog doesn't resend it
PROGRESS_STATE="$PROJECT/artifacts/.watchdog_progress"  # "stage step milestone" per stage, so a restarted watchdog doesn't resend milestones

POLL="${POLL:-120}"                 # seconds between checks
GPU_IDLE_POLLS="${GPU_IDLE_POLLS:-5}"   # consecutive 0% polls before "hang" alert (5*120s = 10 min)
DISK_USED_ALERT="${DISK_USED_ALERT:-90}"  # alert when the volume is >= this % used
EXPORT_STALE_HRS="${EXPORT_STALE_HRS:-30}"  # alert if no successful export in this many hours
METRICS_CHECK="${METRICS_CHECK:-true}"     # run scripts/check_metrics.py each poll (thresholds: its env vars)

GPU_TEMP_ALERT="${GPU_TEMP_ALERT:-83}"     # alert when the GPU is at or above this many °C
VRAM_USED_ALERT="${VRAM_USED_ALERT:-98}"   # alert when VRAM is at least this % used (PyTorch caches, so 90s are normal)
RAM_USED_ALERT="${RAM_USED_ALERT:-92}"     # alert when system RAM is at least this % used (MemAvailable-based)
SWAP_USED_ALERT="${SWAP_USED_ALERT:-50}"   # alert when swap is at least this % used (training slows to a crawl)
CKPT_STALE_HRS="${CKPT_STALE_HRS:-6}"      # no-new-checkpoint limit when there aren't 2 checkpoints to measure the interval from
CKPT_STALE_MIN_HRS="${CKPT_STALE_MIN_HRS:-1}"  # never call checkpoints stale sooner than this
ORPHAN_ALERT_POLLS="${ORPHAN_ALERT_POLLS:-15}" # polls a training process may outlive run-cycle.sh before an alert (15*120s = 30 min)
REWARD_CONTAINER_MAX_AGE="${REWARD_CONTAINER_MAX_AGE:-300}"  # a camilla-reward-* container older than this many seconds is leaked (the reward times out at 60)
REWARD_CONTAINERS_ALERT="${REWARD_CONTAINERS_ALERT:-3}"      # alert when at least this many leaked containers are running
DEP_FAIL_POLLS="${DEP_FAIL_POLLS:-3}"      # consecutive failed polls before a Docker/MLflow alert (ignores blips)
MLFLOW_URL="${MLFLOW_URL:-http://100.83.36.127:5000}"   # tracking server train.py logs to; empty = don't check
LAPTOP_HOST="${LAPTOP_HOST:-100.124.140.17}"            # auto-export.sh's scp target (port 22); empty = don't check
LAPTOP_DOWN_HRS="${LAPTOP_DOWN_HRS:-12}"   # alert when the laptop's ssh has been unreachable this long
DIGEST_HOUR="${DIGEST_HOUR:-9}"            # local hour (0-23) for the daily digest; empty = no digest
THROUGHPUT_DROP_PCT="${THROUGHPUT_DROP_PCT:-40}"          # alert when the newest checkpoint interval is this % slower than the run's earlier ones
THROUGHPUT_MIN_INTERVALS="${THROUGHPUT_MIN_INTERVALS:-3}" # checkpoint intervals (this process) needed before judging throughput

AUTO_RESTART="${AUTO_RESTART:-true}"   # relaunch a dead cycle
MAX_RESTARTS="${MAX_RESTARTS:-3}"      # ...but no more than this many
RESTART_WINDOW="${RESTART_WINDOW:-3600}"  # ...within this many seconds (crash-loop guard)

NTFY_TOPIC="${NTFY_TOPIC:-}"           # set to a secret ntfy.sh topic for phone pushes; empty = log only
QUIET_HOURS="${QUIET_HOURS:-}"         # e.g. 23-7: in these local hours only urgent/high alerts are pushed (all are logged)
RATE_LIMIT_SECS="${RATE_LIMIT_SECS:-1800}"  # the same alert is pushed at most once per this many seconds (urgent ones always)
HEARTBEAT_SSH="${HEARTBEAT_SSH:-}"     # user@host that heartbeat-check.sh runs on; empty = no ssh heartbeat
HEARTBEAT_FILE="${HEARTBEAT_FILE:-.uaip_watchdog_heartbeat}"  # file on that host (relative to its home) the status line goes to
HEARTBEAT_URL="${HEARTBEAT_URL:-}"     # also/instead: a URL fetched every poll (healthchecks.io-style dead-man's switch); empty = off

mkdir -p "$LOG_DIR"     # 🟢 was $PROJECT/logs

# ----------------------------- helpers -----------------------------

declare -A LAST_SENT=()    # alert key -> epoch it was last pushed (rate limit)
declare -A LOG_OFFSET=()   # log file -> bytes already scanned

# True when the current local hour is inside QUIET_HOURS ("start-end", may wrap past midnight).
in_quiet_hours() {
    [[ "$QUIET_HOURS" =~ ^([0-9]{1,2})-([0-9]{1,2})$ ]] || return 1
    local s=$((10#${BASH_REMATCH[1]})) e=$((10#${BASH_REMATCH[2]})) h=$((10#$(date +%H)))
    if [ "$s" -le "$e" ]; then
        [ "$h" -ge "$s" ] && [ "$h" -lt "$e" ]
    else
        [ "$h" -ge "$s" ] || [ "$h" -lt "$e" ]
    fi
}

# notify PRIORITY KEY MESSAGE
#   PRIORITY: urgent (crash, OOM kill), high (needs a look soon), default (warning), low (status).
#   KEY names the alert for the rate limit: the same key is pushed at most once per
#   RATE_LIMIT_SECS (urgent always goes through); suppressed alerts are still logged.
notify() {
    local prio="$1" key="$2" msg="$3"
    local ts now last tag
    ts="$(date '+%F %T')"; now=$(date +%s)
    last="${LAST_SENT[$key]:-0}"
    if [ "$prio" != urgent ] && [ $((now - last)) -lt "$RATE_LIMIT_SECS" ]; then
        echo "[$ts] (rate-limited) $msg" >> "$LOG"
        return 0
    fi
    LAST_SENT[$key]=$now
    echo "[$ts] $msg" | tee -a "$LOG"
    [ -n "$NTFY_TOPIC" ] || return 0
    if in_quiet_hours && [ "$prio" != urgent ] && [ "$prio" != high ]; then
        return 0                                   # logged above; not pushed at night
    fi
    case "$prio" in
        urgent) tag=rotating_light ;;
        high)   tag=warning ;;
        low)    tag=information_source ;;
        *)      tag=bell ;;
    esac
    curl -fsS -m 10 -H "Title: UAIP training" -H "Priority: $prio" -H "Tags: $tag" -d "$msg" \
        "https://ntfy.sh/${NTFY_TOPIC}" >/dev/null 2>&1 || true
}

# heartbeat STATUS: write "<date> <STATUS>" to HEARTBEAT_FILE on HEARTBEAT_SSH and/or fetch
# HEARTBEAT_URL. heartbeat-check.sh alerts when the file stops changing, unless STATUS starts with
# EXIT. A failing heartbeat is logged once (not pushed: the checker on the other end reports it).
hb_failing=0
heartbeat() {
    local ok=1
    if [ -n "$HEARTBEAT_SSH" ]; then
        printf '%s %s\n' "$(date '+%F %T')" "$*" \
            | timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=10 "$HEARTBEAT_SSH" \
                  "cat > $(printf '%q' "$HEARTBEAT_FILE")" >/dev/null 2>&1 || ok=0
    fi
    if [ -n "$HEARTBEAT_URL" ]; then
        curl -fsS -m 10 --retry 2 "$HEARTBEAT_URL" >/dev/null 2>&1 || ok=0
    fi
    if [ "$ok" -eq 0 ] && [ "$hb_failing" -eq 0 ]; then
        echo "[$(date '+%F %T')] heartbeat failing (ssh $HEARTBEAT_SSH / url) — the remote check will report the watchdog as down" >> "$LOG"
        hb_failing=1
    elif [ "$ok" -eq 1 ] && [ "$hb_failing" -eq 1 ]; then
        echo "[$(date '+%F %T')] heartbeat working again" >> "$LOG"
        hb_failing=0
    fi
}

# PID of the orchestrator, empty if none.
cycle_pid() { pgrep -f 'run-cycle\.sh' | head -1; }   # 🟢 supervise the cycle, not a single python  # 🟢 match run-cycle.sh (hyphen), the real filename

# PID of whichever training stage is running (SFT or GRPO), empty if none.
train_pid() { pgrep -f 'python3 .*train(_grpo)?\.py' | head -1; }   # 🟢 matches train.py AND train_grpo.py

# "sft" or "grpo" for a training PID (empty if it's gone).
train_stage() {
    local cmd
    [ -n "${1:-}" ] || return 0
    cmd="$(tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null)"
    case "$cmd" in
        *train_grpo.py*) echo grpo ;;
        *train.py*)      echo sft ;;
    esac
}

# Checkpoint folder a stage writes to.
stage_ckpt_dir() {
    if [ "$1" = grpo ]; then echo "$PROJECT/artifacts/grpo_checkpoints"; else echo "$PROJECT/artifacts/checkpoints"; fi
}

gpu_util() {
    command -v nvidia-smi >/dev/null 2>&1 || { echo ""; return; }
    nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
        | head -1 | tr -dc '0-9'
}

# "temp_C,mem_used_MiB,mem_total_MiB,throttle_mask" for GPU 0; empty if there's no nvidia-smi.
# Newer drivers call the throttle field clocks_event_reasons, older ones clocks_throttle_reasons.
gpu_stats() {
    command -v nvidia-smi >/dev/null 2>&1 || return 0
    local q="temperature.gpu,memory.used,memory.total" out
    out="$(nvidia-smi --query-gpu="$q,clocks_event_reasons.active" --format=csv,noheader,nounits 2>/dev/null)" ||
        out="$(nvidia-smi --query-gpu="$q,clocks_throttle_reasons.active" --format=csv,noheader,nounits 2>/dev/null)" ||
        return 0
    printf '%s\n' "$out" | head -1 | tr -d ' '
}

disk_used_pct() { df --output=pcent "$PROJECT" 2>/dev/null | tail -1 | tr -dc '0-9'; }

# "ram_used_pct swap_used_pct" from /proc/meminfo (RAM counts MemAvailable as free).
mem_pcts() {
    awk '/^MemTotal:/{t=$2} /^MemAvailable:/{a=$2} /^SwapTotal:/{st=$2} /^SwapFree:/{sf=$2}
         END { printf "%d %d\n", (t ? 100 - a*100/t : 0), (st ? 100 - sf*100/st : 0) }' /proc/meminfo 2>/dev/null
}

# Kernel OOM-killer lines from this boot; empty if the kernel log can't be read.
oom_lines() {
    { journalctl -k -b -q --no-pager 2>/dev/null || dmesg 2>/dev/null; } \
        | grep -ai 'out of memory: killed process'
}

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

# Auto-restarts in the last 24 h, counted from this log (RESTART_LOG only keeps RESTART_WINDOW).
restarts_last_day() {
    [ -f "$LOG" ] || { echo 0; return; }
    awk -v c="$(date -d '24 hours ago' '+%F %T')" \
        'index($0, "auto-restarting") && substr($0, 2, 19) >= c' "$LOG" | wc -l | tr -dc '0-9'
}

# Number of camilla-reward-* containers running longer than REWARD_CONTAINER_MAX_AGE.
leaked_reward_containers() {
    local ids now n=0 created t
    ids="$(timeout 20 docker ps -q --filter name=camilla-reward- 2>/dev/null)" || { echo 0; return; }
    [ -n "$ids" ] || { echo 0; return; }
    now=$(date +%s)
    while read -r created; do
        t=$(date -d "$created" +%s 2>/dev/null) || continue
        [ $((now - t)) -ge "$REWARD_CONTAINER_MAX_AGE" ] && n=$((n + 1))
    done < <(timeout 20 docker inspect -f '{{.Created}}' $ids 2>/dev/null)
    echo "$n"
}

# "global_step max_steps" from a checkpoint's trainer_state.json; empty if unreadable.
ckpt_progress() {
    python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print(s.get("global_step", 0), s.get("max_steps", 0))' \
        "$1/trainer_state.json" 2>/dev/null
}

# Newest complete checkpoint (one with a trainer_state.json) of a stage; empty if none.
newest_ckpt() {
    ls -td "$(stage_ckpt_dir "$1")"/checkpoint-*/ 2>/dev/null | while read -r d; do
        [ -f "$d/trainer_state.json" ] && { echo "${d%/}"; break; }
    done
}

# Epoch at which a process started (now, if it's gone).
proc_start() {
    local up; up=$(ps -o etimes= -p "$1" 2>/dev/null | tr -dc '0-9')
    echo $(( $(date +%s) - ${up:-0} ))
}

# "step epoch" of a stage's complete checkpoints saved at or after epoch SINCE, newest first.
# The step comes from the checkpoint-N folder name, the time from its trainer_state.json.
ckpt_points() {
    local f d t
    ls -t "$(stage_ckpt_dir "$1")"/checkpoint-*/trainer_state.json 2>/dev/null | while read -r f; do
        t=$(stat -c %Y "$f" 2>/dev/null) || continue
        [ "$t" -ge "${2:-0}" ] || continue
        d="${f%/trainer_state.json}"; echo "${d##*checkpoint-} $t"
    done
}

# Training speed from the checkpoints ckpt_points lists, in steps/hour:
# "overall newest_interval earlier_intervals_avg n_intervals"; empty if there are under 2.
stage_rates() {
    ckpt_points "$1" "$2" | tac | awk '
        { s[NR] = $1; t[NR] = $2 }
        END {
            if (NR < 2 || t[NR] <= t[1]) exit
            n = 0
            for (i = 2; i <= NR; i++) { dt = t[i] - t[i-1]; if (dt > 0) r[++n] = (s[i] - s[i-1]) * 3600 / dt }
            if (n == 0) exit
            earlier = 0; for (i = 1; i < n; i++) earlier += r[i]; if (n > 1) earlier /= (n - 1)
            printf "%.2f %.2f %.2f %d\n", (s[NR] - s[1]) * 3600 / (t[NR] - t[1]), r[n], earlier, n
        }'
}

# "2d 5h" / "5h 20m" / "40m" from a (fractional) number of hours.
fmt_hours() {
    awk -v h="$1" 'BEGIN { m = int(h * 60 + 0.5); d = int(m / 1440); m -= d * 1440; hh = int(m / 60); m -= hh * 60
        if (d) printf "%dd %dh\n", d, hh; else if (hh) printf "%dh %dm\n", hh, m; else printf "%dm\n", m }'
}

# "N steps/h, ETA X" for a stage at STEP of MAX, measured on the checkpoints this process
# (started at epoch SINCE) saved, else on all of them; empty if there aren't 2 to measure.
eta_text() {
    local rates rate hours
    rates="$(stage_rates "$1" "$4")"
    [ -n "$rates" ] || rates="$(stage_rates "$1" 0)"
    read -r rate _ <<< "$rates"
    [ -n "$rate" ] || return 0
    hours="$(awk -v r="$rate" -v s="$2" -v m="$3" 'BEGIN { if (r > 0 && m > s) printf "%.4f", (m - s) / r }')"
    if [ -n "$hours" ]; then echo "$rate steps/h, ETA $(fmt_hours "$hours")"; else echo "$rate steps/h"; fi
}

# Modification time of a finished adapter's weights (0 if it doesn't exist).
adapter_mtime() { stat -c %Y "$PROJECT/artifacts/$1/adapter_model.safetensors" 2>/dev/null || echo 0; }

# The newest SFT log and the newest GRPO log (whichever exist).
newest_logs() {
    ls -t "$LOG_DIR"/train_*.log 2>/dev/null | head -1
    ls -t "$LOG_DIR"/grpo_*.log 2>/dev/null | head -1
}

# Alert on known failure lines added to the newest logs since the last poll. Logs that existed
# when the watchdog started are read from their end (their old errors were already handled).
LOG_PATTERNS=(
    "traceback|high|Traceback \(most recent call last\)"
    "cuda_oom|high|CUDA out of memory|OutOfMemoryError"
    "label_check|high|\[labels\] row"
    "grpo_warn|default|\[grpo\]\[warn\]|DOCKER RETURN CODE 125"
    "nan_loss|high|'(loss|grad_norm)': '?(nan|NaN)"
)
scan_logs() {
    local f size off new entry kind prio pat hits count first exc
    while read -r f; do
        [ -n "$f" ] || continue
        size=$(stat -c %s "$f" 2>/dev/null) || continue
        off="${LOG_OFFSET[$f]:-0}"
        [ "$size" -lt "$off" ] && off=0            # file was replaced or truncated
        [ "$size" -eq "$off" ] && continue
        new="$(tail -c +"$((off + 1))" "$f" 2>/dev/null | head -c "$((size - off))" | tr '\r' '\n')"
        LOG_OFFSET[$f]=$size
        for entry in "${LOG_PATTERNS[@]}"; do
            kind="${entry%%|*}"; entry="${entry#*|}"
            prio="${entry%%|*}"; pat="${entry#*|}"
            hits="$(printf '%s\n' "$new" | grep -aE -- "$pat")" || continue
            count=$(printf '%s\n' "$hits" | wc -l)
            first="$(printf '%s\n' "$hits" | head -1 | cut -c1-200)"
            if [ "$kind" = traceback ]; then           # the exception line says more than "Traceback"
                exc="$(printf '%s\n' "$new" | grep -aE '^[A-Za-z_][A-Za-z0-9_.]*(Error|Exception|Interrupt)(:|$)' | tail -1 | cut -c1-200)"
                [ -n "$exc" ] && first="$exc"
            fi
            [ "$count" -gt 1 ] && first="$first (+$((count - 1)) more)"
            notify "$prio" "log:$kind" "⚠️ $kind in $(basename "$f"): $first"
        done
    done < <(newest_logs)
}

# Once a day after DIGEST_HOUR: one status summary (its absence means the watchdog or GPUServer is down).
send_digest() {
    [[ "$DIGEST_HOUR" =~ ^[0-9]{1,2}$ ]] || return 0
    local today; today="$(date +%F)"
    [ "$((10#$(date +%H)))" -ge "$((10#$DIGEST_HOUR))" ] || return 0
    [ "$(cat "$DIGEST_STATE" 2>/dev/null)" = "$today" ] && return 0
    local pid stage ck prog step max pct line ram swap gs temp used total eta
    pid="$(train_pid)"; stage="$(train_stage "$pid")"
    line="📋 daily: cycle=$(cat "$CYCLE_STATUS" 2>/dev/null || echo unknown)"
    if [ -n "$stage" ]; then
        line+=", stage=${stage^^} (PID $pid)"
        ck="$(newest_ckpt "$stage")"
        if [ -n "$ck" ]; then
            prog="$(ckpt_progress "$ck")"; read -r step max <<< "$prog"
            if [[ "${max:-}" =~ ^[0-9]+$ ]] && [ "$max" -gt 0 ]; then
                pct=$((step * 100 / max)); line+=", step $step/$max ($pct%)"
                eta="$(eta_text "$stage" "$step" "$max" "$(proc_start "$pid")")"
                [ -n "$eta" ] && line+=", $eta"
            fi
            line+=", newest $(basename "$ck") $(( ($(date +%s) - $(stat -c %Y "$ck/trainer_state.json")) / 60 )) min ago"
        fi
    else
        line+=", no training process"
    fi
    [ -n "$msummary_last" ] && line+=" | metrics: $msummary_last"
    read -r ram swap <<< "$(mem_pcts)"
    line+=" | disk $(disk_used_pct)% | RAM ${ram:-?}% swap ${swap:-?}%"
    gs="$(gpu_stats)"
    if [ -n "$gs" ]; then
        IFS=, read -r temp used total _ <<< "$gs"
        line+=" | GPU $(gpu_util)% ${temp}°C VRAM ${used}/${total} MiB"
    fi
    line+=" | restarts 24h: $(restarts_last_day)"
    notify low digest "$line"
    echo "$today" > "$DIGEST_STATE"
}

# 🟢 Relaunch the whole cycle (resume) in its tmux session — run-cycle.sh skips the  # 🟢 hyphenated filename
#    finished SFT stage and continues, instead of blindly restarting train.py.
# The log tee ignores INT/TERM/HUP like the one inside run-training.sh/run-grpo.sh: killing this
# session must not kill the tee first, or the protected tee inside gets SIGPIPE and training's
# next print fails while it is saving its stop checkpoint. It exits once run-cycle.sh closes the pipe.
restart_training() {
    tmux kill-session -t "$SESSION" 2>/dev/null
    date +%s >> "$RESTART_LOG"
    local logf="$LOG_DIR/cycle_$(date +%Y%m%d_%H%M%S).log"
    tmux new-session -d -s "$SESSION" \
        "cd '$PROJECT' && bash scripts/run-cycle.sh 2>&1 | (trap '' INT TERM HUP; exec tee -a '$logf')"
}

idle_count=0
hang_alerted=0
disk_alerted=0
export_alerted=0
metrics_alert_keys=""   # failed metric checks we last alerted about; empty = none outstanding
msummary_last=""        # newest check_metrics.py summary, for the digest
temp_alerted=0; throttle_alerted=0; vram_alerted=0
ram_alerted=0; swap_alerted=0
ckpt_alerted=0; ckpt_last=""
orphan_polls=0; orphan_alerted=0
containers_alerted=0
docker_fails=0; docker_alerted=0
mlflow_fails=0; mlflow_alerted=0
laptop_seen=$(date +%s); laptop_alerted=0
throughput_alerted=0
last_stage="$(train_stage "$(train_pid)")"   # stage-start alerts fire when this changes
sft_adapter_seen=$(adapter_mtime final_adapter); grpo_adapter_seen=$(adapter_mtime grpo_adapter)

oom_seen=$(oom_lines | wc -l)    # OOM kills before the watchdog started aren't news
while read -r f; do             # existing logs: scan only what's written from now on
    [ -n "$f" ] && LOG_OFFSET[$f]=$(stat -c %s "$f" 2>/dev/null || echo 0)
done < <(newest_logs)

# Killed by a signal: say so in the heartbeat, so the remote check reports how it stopped instead
# of "no heartbeat". INT = Ctrl+C, HUP = its tmux session closed, TERM = kill or a system shutdown.
for sig in INT HUP TERM; do
    trap "heartbeat 'EXIT signal $sig'; exit 130" "$sig"
done

notify low start "watchdog started (poll ${POLL}s, auto-restart=${AUTO_RESTART}, max ${MAX_RESTARTS}/$((RESTART_WINDOW/60))min)"

while true; do
    # Operator pause switch.
    if [ -f "$PAUSE_FILE" ]; then
        echo "[$(date '+%F %T')] paused ($PAUSE_FILE present)" >> "$LOG"
        heartbeat "paused"
        sleep "$POLL"; continue
    fi

    cpid="$(cycle_pid)"                               # 🟢 is the cycle orchestrator alive?
    tpid="$(train_pid)"
    cstatus="$(cat "$CYCLE_STATUS" 2>/dev/null || echo unknown)"
    heartbeat "alive cycle=$cstatus stage=$(train_stage "$tpid" | grep . || echo none)"

    # --- every poll, cycle up or down: OOM kills, new log errors, the daily digest ---
    ooms="$(oom_lines)"; noom=$(printf '%s' "$ooms" | grep -c . )
    if [ "$noom" -gt "$oom_seen" ]; then
        victim="$(printf '%s\n' "$ooms" | tail -1 | grep -o 'Killed process [0-9]* ([^)]*)')"
        notify urgent "oom:$noom" "❌ kernel OOM killer fired ($((noom - oom_seen)) new): ${victim:-see journalctl -k}"
    fi
    oom_seen=$noom
    scan_logs
    send_digest
    t=$(adapter_mtime final_adapter)
    if [ "$t" -gt "$sft_adapter_seen" ]; then
        notify default sft_adapter "💾 SFT ended: final_adapter saved (the checkpoint with the lowest eval_loss)"
        sft_adapter_seen=$t
    fi
    t=$(adapter_mtime grpo_adapter)
    if [ "$t" -gt "$grpo_adapter_seen" ]; then
        notify default grpo_adapter "💾 GRPO ended: grpo_adapter saved (the checkpoint with the best held-out reward)"
        grpo_adapter_seen=$t
    fi

    if [ -n "$cpid" ]; then
        # ===== cycle in progress: health checks =====
        orphan_polls=0; orphan_alerted=0
        stage="$(train_stage "$tpid")"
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
                    notify high hang "⚠️ PID $tpid alive but GPU 0% for ~$((GPU_IDLE_POLLS*POLL/60)) min — possible hang/stall"
                    hang_alerted=1
                fi
            fi

            # --- checkpoint staleness: alive (maybe even busy) but not saving ---
            # The limit is 2x the largest gap between the newest 4 checkpoints (largest, so a stop
            # checkpoint saved right after a regular one doesn't shrink it), at least
            # CKPT_STALE_MIN_HRS; CKPT_STALE_HRS until there are 2 checkpoints. The clock starts
            # at the newer of the newest checkpoint and this process's start (a resume).
            if [ -n "$stage" ]; then
                now=$(date +%s)
                mapfile -t ctimes < <(ls -t "$(stage_ckpt_dir "$stage")"/checkpoint-*/trainer_state.json 2>/dev/null \
                                      | head -4 | xargs -r stat -c %Y)
                pup=$(ps -o etimes= -p "$tpid" 2>/dev/null | tr -dc '0-9')
                ref=$((now - ${pup:-0}))
                [ "${#ctimes[@]}" -gt 0 ] && [ "${ctimes[0]}" -gt "$ref" ] && ref=${ctimes[0]}
                gap=0
                for ((i = 1; i < ${#ctimes[@]}; i++)); do
                    d=$((ctimes[i-1] - ctimes[i])); [ "$d" -gt "$gap" ] && gap=$d
                done
                if [ "$gap" -gt 0 ]; then limit=$((2 * gap)); else limit=$((CKPT_STALE_HRS * 3600)); fi
                [ "$limit" -lt $((CKPT_STALE_MIN_HRS * 3600)) ] && limit=$((CKPT_STALE_MIN_HRS * 3600))
                [ "${ctimes[0]:-}" != "$ckpt_last" ] && { ckpt_alerted=0; ckpt_last="${ctimes[0]:-}"; }
                if [ $((now - ref)) -ge "$limit" ] && [ "$ckpt_alerted" -eq 0 ]; then
                    notify default ckpt "⚠️ ${stage^^}: no new checkpoint in $(( (now - ref) / 60 )) min (limit $((limit / 60)) min) while PID $tpid is alive — stuck, or saves failing"
                    ckpt_alerted=1
                fi
            fi

            # --- stage started ---
            if [ -n "$stage" ] && [ "$stage" != "$last_stage" ]; then
                notify default "stage:$stage" "▶ ${stage^^} stage started (PID $tpid)"
                last_stage="$stage"; throughput_alerted=0
            fi

            # --- progress milestones (25/50/75%; 100% is the adapter-saved alert) ---
            # PROGRESS_STATE keeps the last step and milestone per stage. A step lower than the
            # last one seen means a fresh run of that stage, so its milestones start over.
            ck="$(newest_ckpt "$stage")"
            if [ -n "$stage" ] && [ -n "$ck" ]; then
                read -r step max <<< "$(ckpt_progress "$ck")"
                if [[ "${step:-}" =~ ^[0-9]+$ && "${max:-}" =~ ^[0-9]+$ ]] && [ "$max" -gt 0 ]; then
                    pct=$((step * 100 / max))
                    read -r _ pstep pmile <<< "$(grep "^$stage " "$PROGRESS_STATE" 2>/dev/null)"
                    pstep="${pstep:-0}"; pmile="${pmile:-0}"
                    [ "$step" -lt "$pstep" ] && pmile=0
                    mile=0
                    for m in 25 50 75; do [ "$pct" -ge "$m" ] && mile=$m; done
                    if [ "$mile" -gt "$pmile" ]; then
                        eta="$(eta_text "$stage" "$step" "$max" "$(proc_start "$tpid")")"
                        notify low "progress:$stage:$mile" "📈 ${stage^^} ${mile}% (step $step/$max)${eta:+, $eta}"
                        pmile=$mile
                    fi
                    { grep -v "^$stage " "$PROGRESS_STATE" 2>/dev/null; echo "$stage $step $pmile"; } > "$PROGRESS_STATE.tmp" \
                        && mv "$PROGRESS_STATE.tmp" "$PROGRESS_STATE"
                fi
            fi

            # --- throughput drop ---
            # Compares the newest checkpoint interval with the average of the earlier ones, using
            # only checkpoints this process saved, so downtime before a restart doesn't count.
            if [ -n "$stage" ]; then
                read -r _ rnew rold nint <<< "$(stage_rates "$stage" "$(proc_start "$tpid")")"
                if [[ "${nint:-0}" =~ ^[0-9]+$ ]] && [ "${nint:-0}" -ge "$THROUGHPUT_MIN_INTERVALS" ]; then
                    if awk -v n="$rnew" -v o="$rold" -v p="$THROUGHPUT_DROP_PCT" 'BEGIN { exit !(o > 0 && n < o * (100 - p) / 100) }'; then
                        [ "$throughput_alerted" -eq 0 ] && { notify default throughput "🐢 ${stage^^} slowed to $rnew steps/h (was $rold) — throttling, swapping or another process on the GPU?"; throughput_alerted=1; }
                    elif [ "$throughput_alerted" -eq 1 ]; then
                        notify low throughput_ok "✅ ${stage^^} throughput back to $rnew steps/h"; throughput_alerted=0
                    fi
                fi
            fi
        else
            idle_count=0; hang_alerted=0             # 🟢 reset between stages
        fi

        # --- GPU health: temperature, thermal/hardware throttling, VRAM ---
        gs="$(gpu_stats)"
        if [ -n "$gs" ]; then
            IFS=, read -r temp vused vtotal tmask <<< "$gs"
            if [[ "$temp" =~ ^[0-9]+$ ]]; then
                if [ "$temp" -ge "$GPU_TEMP_ALERT" ]; then
                    [ "$temp_alerted" -eq 0 ] && { notify high gpu_temp "🌡 GPU at ${temp}°C (alert at ${GPU_TEMP_ALERT}°C) — check fans/airflow"; temp_alerted=1; }
                elif [ "$temp_alerted" -eq 1 ]; then
                    notify low gpu_temp_ok "✅ GPU back to ${temp}°C"; temp_alerted=0
                fi
            fi
            # Throttle bits: 0x8 HW slowdown, 0x20 SW thermal, 0x40 HW thermal, 0x80 HW power brake.
            # 0x4 (SW power cap) is left out: a consumer card at full load sits on its power cap normally.
            if [[ "$tmask" =~ ^0x[0-9a-fA-F]+$ ]]; then
                if [ $(( tmask & 0xE8 )) -ne 0 ]; then
                    [ "$throttle_alerted" -eq 0 ] && { notify high gpu_throttle "⚠️ GPU throttling (reasons $tmask: thermal/hardware slowdown) — training is running slower"; throttle_alerted=1; }
                else
                    throttle_alerted=0
                fi
            fi
            if [[ "$vused" =~ ^[0-9]+$ && "$vtotal" =~ ^[0-9]+$ ]] && [ "$vtotal" -gt 0 ]; then
                vpct=$((vused * 100 / vtotal))
                if [ "$vpct" -ge "$VRAM_USED_ALERT" ]; then
                    [ "$vram_alerted" -eq 0 ] && { notify default vram "⚠️ VRAM ${vpct}% used (${vused}/${vtotal} MiB) — an OOM is close"; vram_alerted=1; }
                else
                    vram_alerted=0
                fi
            fi
        fi

        # --- system memory ---
        read -r ram swap <<< "$(mem_pcts)"
        if [[ "${ram:-}" =~ ^[0-9]+$ ]]; then
            if [ "$ram" -ge "$RAM_USED_ALERT" ]; then
                [ "$ram_alerted" -eq 0 ] && { notify high ram "⚠️ RAM ${ram}% used — training, the dataloader and auto-export's merge share 15 GB"; ram_alerted=1; }
            else
                ram_alerted=0
            fi
        fi
        if [[ "${swap:-}" =~ ^[0-9]+$ ]]; then
            if [ "$swap" -ge "$SWAP_USED_ALERT" ]; then
                [ "$swap_alerted" -eq 0 ] && { notify high swap "⚠️ swap ${swap}% used — the machine is thrashing, training will crawl"; swap_alerted=1; }
            else
                swap_alerted=0
            fi
        fi

        # --- disk pressure ---
        used="$(disk_used_pct)"; used="${used:-0}"
        if [ "$used" -ge "$DISK_USED_ALERT" ]; then
            [ "$disk_alerted" -eq 0 ] && { notify high disk "⚠️ disk ${used}% used on $PROJECT — checkpoints may fail"; disk_alerted=1; }
        else
            disk_alerted=0
        fi

        # --- export staleness ---
        eage="$(export_age_hrs)"
        if [[ "$eage" =~ ^[0-9]+$ ]] && [ "$eage" -ge "$EXPORT_STALE_HRS" ]; then
            [ "$export_alerted" -eq 0 ] && { notify default export "⚠️ no laptop export in ${eage}h — check auto-export / laptop"; export_alerted=1; }
        else
            export_alerted=0
        fi

        # --- services: Docker + leaked reward containers (GRPO only), MLflow, the laptop ---
        if [ "$stage" = grpo ]; then
            if timeout 20 docker info >/dev/null 2>&1; then
                [ "$docker_alerted" -eq 1 ] && notify low docker_ok "✅ Docker daemon is back"
                docker_fails=0; docker_alerted=0
                leaked="$(leaked_reward_containers)"
                if [ "${leaked:-0}" -ge "$REWARD_CONTAINERS_ALERT" ]; then
                    [ "$containers_alerted" -eq 0 ] && { notify default containers "⚠️ $leaked reward containers running > ${REWARD_CONTAINER_MAX_AGE}s — leaked sandboxes (docker ps --filter name=camilla-reward-)"; containers_alerted=1; }
                else
                    containers_alerted=0
                fi
            else
                docker_fails=$((docker_fails + 1))
                if [ "$docker_fails" -ge "$DEP_FAIL_POLLS" ] && [ "$docker_alerted" -eq 0 ]; then
                    notify high docker "❌ Docker daemon not answering during GRPO — every reward is None, so GRPO learns nothing"
                    docker_alerted=1
                fi
            fi
        fi
        if [ -n "$MLFLOW_URL" ]; then
            code="$(curl -s -o /dev/null -m 10 -w '%{http_code}' "$MLFLOW_URL/health" 2>/dev/null)"
            if [ "${code:-000}" = 000 ]; then
                mlflow_fails=$((mlflow_fails + 1))
                if [ "$mlflow_fails" -ge "$DEP_FAIL_POLLS" ] && [ "$mlflow_alerted" -eq 0 ]; then
                    notify default mlflow "⚠️ MLflow ($MLFLOW_URL) unreachable — training may have stopped logging metrics"
                    mlflow_alerted=1
                fi
            else
                [ "$mlflow_alerted" -eq 1 ] && notify low mlflow_ok "✅ MLflow reachable again"
                mlflow_fails=0; mlflow_alerted=0
            fi
        fi
        if [ -n "$LAPTOP_HOST" ]; then
            if timeout 5 bash -c "exec 3<>/dev/tcp/$LAPTOP_HOST/22" 2>/dev/null; then
                [ "$laptop_alerted" -eq 1 ] && notify low laptop_ok "✅ laptop ($LAPTOP_HOST) reachable again"
                laptop_seen=$(date +%s); laptop_alerted=0
            elif [ $(( $(date +%s) - laptop_seen )) -ge $((LAPTOP_DOWN_HRS * 3600)) ] && [ "$laptop_alerted" -eq 0 ]; then
                notify default laptop "⚠️ laptop ($LAPTOP_HOST:22) unreachable for ${LAPTOP_DOWN_HRS}h+ — auto-export can't deliver GGUFs"
                laptop_alerted=1
            fi
        fi

        # --- training metrics (alert only) ---
        # check_metrics.py prints the failed check keys (or ok / nodata) on line 1 and a summary on
        # line 2. Alert when the set of failed checks changes, so a new checkpoint with the same
        # problem doesn't re-alert every poll; say so once when everything is back in range.
        if [ "$METRICS_CHECK" = "true" ]; then
            mout="$(python3 "$SCRIPT_DIR/check_metrics.py" --project "$PROJECT" 2>&1)"; mrc=$?
            mkeys="$(printf '%s\n' "$mout" | sed -n 1p)"
            msummary="$(printf '%s\n' "$mout" | sed -n 2p)"
            [ "$mrc" -le 1 ] && msummary_last="$msummary"
            if [ "$mrc" -eq 1 ]; then
                if [ "$mkeys" != "$metrics_alert_keys" ]; then
                    notify default "metrics:$mkeys" "⚠️ training metrics out of range [$mkeys] — $msummary"
                    metrics_alert_keys="$mkeys"
                fi
            elif [ "$mrc" -eq 0 ] && [ -n "$metrics_alert_keys" ]; then
                notify low metrics_ok "✅ training metrics back in range — $msummary"
                metrics_alert_keys=""
            fi   # exit 2 = no checkpoint yet (or caught mid-write): nothing to report
        fi

    else
        # ===== the cycle is NOT running: decide what to do =====
        # A training stage can outlive run-cycle.sh (e.g. it was killed while train_grpo.py was
        # saving its stop checkpoint). Restarting now would put a second run on the same GPU and
        # resume from a half-written checkpoint, so wait for it to exit first, but say so if
        # that takes long enough that it's probably hung rather than saving.
        opid="$(train_pid)"
        if [ -n "$opid" ]; then
            orphan_polls=$((orphan_polls + 1))
            if [ "$orphan_polls" -ge "$ORPHAN_ALERT_POLLS" ] && [ "$orphan_alerted" -eq 0 ]; then
                ou="$(gpu_util)"; ou="${ou:+$ou%}"
                notify high orphan "⚠️ training PID $opid has outlived run-cycle.sh for ~$((orphan_polls * POLL / 60)) min (GPU ${ou:-n/a}) — not restarting until it exits. If it's hung: kill -TERM $opid"
                orphan_alerted=1
            fi
            sleep "$POLL"; continue
        fi
        orphan_polls=0; orphan_alerted=0
        if [ -f "$STOP_FILE" ]; then                  # 🟢 intentional stop
            notify low stopped "⏸ cycle stopped on purpose (.cycle_stop present) — not restarting, watchdog exiting"
            heartbeat "EXIT cycle stopped on purpose"
            exit 0
        fi
        case "$cstatus" in
            complete)
                notify default complete "✅ full cycle complete (status=complete) — watchdog exiting"
                heartbeat "EXIT cycle complete"
                exit 0 ;;
            *)  # failed, or "running" but the orchestrator vanished (OOM-kill / power / hard kill)
                if [ "$AUTO_RESTART" != "true" ]; then
                    notify urgent down "❌ cycle is DOWN (status=$cstatus) and AUTO_RESTART is off — not restarting"
                    heartbeat "EXIT cycle down, AUTO_RESTART off"
                    exit 1
                fi
                recent="$(restart_count_recent)"
                if [ "${recent:-0}" -ge "$MAX_RESTARTS" ]; then
                    notify urgent crashloop "❌ cycle DOWN (status=$cstatus); ${recent} restarts in <$((RESTART_WINDOW/60))min — giving up (crash loop). Fix it and clear $RESTART_LOG."
                    heartbeat "EXIT crash loop, gave up"
                    exit 1
                fi
                notify high "restart:$(date +%s)" "❌ cycle DOWN (status=$cstatus) — auto-restarting run-cycle.sh (restart #$((recent+1)))"
                restart_training
                idle_count=0; hang_alerted=0          # reset health state for the fresh process
                ckpt_alerted=0
                sleep 30                               # let it spin up before the next poll
                ;;
        esac
    fi

    sleep "$POLL"
done
