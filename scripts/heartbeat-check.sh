#!/usr/bin/env bash
#
# heartbeat-check.sh — dead-man's switch for watchdog.sh, run from cron on ANOTHER machine.
#
# watchdog.sh can report anything except its own death, or GPUServer's. With HEARTBEAT_SSH set it
# writes a status line ("<date> alive cycle=running stage=sft", "<date> paused", or
# "<date> EXIT <reason>") to a file on this machine every poll (every 2 min). This script, run
# from cron here every few minutes, reads that file:
#
#   * file not updated for STALE_MIN minutes, last line not EXIT
#         -> urgent push: the watchdog, or GPUServer, or the network between them is down.
#   * last line "EXIT signal TERM"  -> high push: killed or shut down (a reboot looks like this).
#   * last line "EXIT signal INT/HUP" -> low push: stopped by hand (Ctrl+C / tmux session closed).
#   * any other EXIT (cycle complete, stopped on purpose, crash loop)
#         -> nothing: the watchdog pushed that itself before exiting.
#   * fresh again after an alert    -> low push: heartbeat is back.
# Each state is pushed once (remembered in $HEARTBEAT_FILE.alerted), not on every cron run.
#
# Self-contained: it needs only bash, curl and coreutils, not the repo. To install on
# MonicaServer (once):
#   scp scripts/heartbeat-check.sh MainServer:~/bin/heartbeat-check.sh      # from the laptop
#   ssh MainServer 'chmod +x ~/bin/heartbeat-check.sh && crontab -e'
#   # add this line, with your ntfy topic:
#   */5 * * * * NTFY_TOPIC=my-secret-topic $HOME/bin/heartbeat-check.sh >> $HOME/heartbeat-check.log 2>&1
# and on GPUServer start the watchdog with HEARTBEAT_SSH=<user>@<this host> (key-based ssh).
#
# ENV:
#   NTFY_TOPIC      ntfy.sh topic to push to (same one as the watchdog); empty = print only
#   HEARTBEAT_FILE  the file the watchdog writes (default: ~/.uaip_watchdog_heartbeat)
#   STALE_MIN       minutes without an update before "down" (default 10 = 5 missed polls)
#
# USAGE:
#   ./heartbeat-check.sh            # check once (what cron runs)
#   ./heartbeat-check.sh --status   # print the last heartbeat and its age, push nothing

set -uo pipefail

NTFY_TOPIC="${NTFY_TOPIC:-}"
HEARTBEAT_FILE="${HEARTBEAT_FILE:-$HOME/.uaip_watchdog_heartbeat}"
STALE_MIN="${STALE_MIN:-10}"
STATE="$HEARTBEAT_FILE.alerted"     # the state we last pushed about ("down <line>", "exit <line>")

# push PRIORITY MESSAGE: print it, and send it to ntfy when a topic is set.
push() {
    echo "[$(date '+%F %T')] $2"
    [ -n "$NTFY_TOPIC" ] || return 0
    curl -fsS -m 10 -H "Title: UAIP watchdog heartbeat" -H "Priority: $1" -d "$2" \
        "https://ntfy.sh/${NTFY_TOPIC}" >/dev/null 2>&1 || echo "[warn] ntfy push failed"
}

if [ ! -f "$HEARTBEAT_FILE" ]; then
    # Never written: the watchdog hasn't run with HEARTBEAT_SSH pointing here yet. Not an alarm.
    [ "${1:-}" = "--status" ] && echo "no heartbeat file at $HEARTBEAT_FILE yet"
    exit 0
fi

line="$(tail -n 1 "$HEARTBEAT_FILE")"                              # "<date> <time> <status...>"
status="$(printf '%s\n' "$line" | cut -d' ' -f3-)"
age_min=$(( ( $(date +%s) - $(stat -c %Y "$HEARTBEAT_FILE") ) / 60 ))   # this host's clock: no skew issue
last="$(cat "$STATE" 2>/dev/null)"

if [ "${1:-}" = "--status" ]; then
    echo "last heartbeat: $line (written ${age_min} min ago; stale after ${STALE_MIN} min)"
    echo "last pushed state: ${last:-none}"
    exit 0
fi

case "$status" in
    EXIT*)
        # One push per exit (the line includes its date, so a later exit pushes again).
        if [ "$last" != "exit $line" ]; then
            case "$status" in
                "EXIT signal TERM")
                    push high "⚠️ watchdog was killed (SIGTERM) at ${line%% EXIT*} — kill or GPUServer shutdown/reboot? Training may need restarting." ;;
                "EXIT signal "*)
                    push low "⏹ watchdog stopped by hand (${status#EXIT signal }) at ${line%% EXIT*}." ;;
                *)  ;;   # cycle complete / stopped on purpose / crash loop: the watchdog pushed it already
            esac
            echo "exit $line" > "$STATE"
        fi
        ;;
    *)
        if [ "$age_min" -ge "$STALE_MIN" ]; then
            if [ "$last" != "down $line" ]; then
                push urgent "❌ no heartbeat from the GPUServer watchdog for ${age_min} min (last: $line). The watchdog, GPUServer or the network is down."
                echo "down $line" > "$STATE"
            fi
        elif [ "${last%% *}" = down ]; then
            push low "✅ watchdog heartbeat is back: $line"
            rm -f "$STATE"
        elif [ "${last%% *}" = exit ]; then
            rm -f "$STATE"     # a fresh "alive" after an exit: the watchdog was started again
        fi
        ;;
esac
exit 0
