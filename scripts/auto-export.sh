#!/usr/bin/env bash
set -uo pipefail   # NOT -e: we want to survive transient failures and keep looping

# ---------------- config ----------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # 🟢
PROJECT="$(cd "$SCRIPT_DIR/.." && pwd)"   # 🟢 repo root from this script's location (was $HOME/UnnamedAIProject)
CKPT_DIR="$PROJECT/artifacts/checkpoints"          # where train.py saves checkpoint-* (SFT)
GRPO_CKPT_DIR="$PROJECT/artifacts/grpo_checkpoints" # 🟢 where train_grpo.py saves checkpoint-* (GRPO) — watch both stages live
LLAMA="$PROJECT/scripts/llama.cpp"
WORK="$PROJECT/artifacts/_export"                  # scratch for merged model + gguf
STATE="$PROJECT/artifacts/.last_exported"          # "<path> <mtime>" of the last export; also the watchdog's export-freshness marker
ADAPTERS=("$PROJECT/artifacts/final_adapter" "$PROJECT/artifacts/grpo_adapter")   # finished adapters of each stage

# laptop target (scp over Tailscale) — EDIT if these change
LAPTOP_USER="monicadimaio"                         # 🟢 was "vince" (dead Windows laptop)
LAPTOP_IP="100.124.140.17"                         # 🟢 was 100.100.183.11 — now devlaptop (Fedora)
LAPTOP_DIR="/home/monicadimaio/Projects/PersonalProjects/UnnamedAIProject/artifacts"  # 🟢 Linux repo artifacts dir where chat.py reads camilla-q4.gguf (was C:/UAIP/artifacts)

POLL=300       # look for new checkpoints every 5 min
RETRY=1800     # retry the send every 30 min while the laptop is unreachable

# Score each delivered GGUF on the 40 GRPO test sets with scripts/eval_gguf.py (results in
# artifacts/logs/gguf_eval.csv). Off by default: it runs the 7B on the CPU at low priority, which
# takes ~5 GB of RAM (GPUServer has 15 GB, shared with training) and can take an hour or more,
# during which no new checkpoint is exported. Turn it on with EVAL_GGUF=1 when RAM allows, or run
# eval_gguf.py on the laptop instead.
EVAL_GGUF="${EVAL_GGUF:-0}"
EVAL_SPLIT="${EVAL_SPLIT:-all}"        # all | train | heldout (the 10 never-trained problems, ~4x faster)
EVAL_THREADS="${EVAL_THREADS:-4}"      # CPU threads for it, leaving the rest to training

mkdir -p "$WORK"
source "$PROJECT/venv/bin/activate"

ckpt_ready() {   # fully written? trainer_state.json is written last, so it's a good sentinel
    [ -f "$1/adapter_config.json" ] && \
    [ -f "$1/adapter_model.safetensors" ] && \
    [ -f "$1/trainer_state.json" ]
}

adapter_ready() {   # a finished adapter (final_adapter / grpo_adapter): weights present and not still being written
    [ -f "$1/adapter_config.json" ] && \
    [ -f "$1/adapter_model.safetensors" ] && \
    [ -z "$(find "$1" -type f -mmin -2 2>/dev/null)" ]   # no file changed in the last 2 min (it has no trainer_state.json sentinel)
}

# Newest ready model to export, printed as "<path> <mtime>". Candidates are the checkpoints of
# both stages AND the finished adapters, compared by the mtime of the file written last
# (trainer_state.json / adapter_model.safetensors). So during a stage the latest checkpoint
# wins, and when the stage ends its finished adapter (written after the last checkpoint) wins:
# for GRPO that's grpo_adapter, the checkpoint that scored best on the held-out problems,
# which may not be the last one. The mtime is part of the result, so a model saved again at the
# same path (a fresh run's new checkpoint-50, a new cycle's grpo_adapter) still counts as new.
latest_ready_model() {
    local best="" bestt=0 c t
    for d in "$CKPT_DIR" "$GRPO_CKPT_DIR"; do
        [ -d "$d" ] || continue
        for c in "$d"/checkpoint-*; do
            [ -d "$c" ] || continue
            ckpt_ready "$c" || continue
            t="$(stat -c %Y "$c/trainer_state.json" 2>/dev/null || echo 0)"
            if [ "$t" -gt "$bestt" ]; then bestt="$t"; best="$c"; fi
        done
    done
    for c in "${ADAPTERS[@]}"; do
        [ -d "$c" ] || continue
        adapter_ready "$c" || continue
        t="$(stat -c %Y "$c/adapter_model.safetensors" 2>/dev/null || echo 0)"
        if [ "$t" -gt "$bestt" ]; then bestt="$t"; best="$c"; fi
    done
    [ -n "$best" ] && echo "$best $bestt"
}

export_gguf() {  # $1 = checkpoint or adapter dir -> produces $WORK/camilla-q4.gguf
    local ckpt="$1"
    echo "[export] merging $ckpt on CPU (won't touch the training GPU)"
    # Streaming merge: holds ~1 GB of weights at a time instead of the whole ~15 GB fp16 7B,
    # so it can't push GPUServer (15 GB RAM, training running) into swap or the OOM killer.
    # Works for both SFT and GRPO checkpoints: each is a LoRA adapter on the 7B base
    # (the GRPO adapter already incorporates the SFT weights it continued from).
    rm -rf "$WORK/merged"   # leftovers from a failed export; stream_merge.py refuses a non-empty folder
    python3 "$PROJECT/ml/models/stream_merge.py" "$ckpt" "$WORK/merged" || return 1
    echo "[export] converting -> GGUF -> Q4"
    python3 "$LLAMA/convert_hf_to_gguf.py" "$WORK/merged" \
        --outfile "$WORK/camilla-f16.gguf" --outtype f16 || return 1
    "$LLAMA/build/bin/llama-quantize" \
        "$WORK/camilla-f16.gguf" "$WORK/camilla-q4.gguf" Q4_K_M || return 1
    rm -rf "$WORK/merged" "$WORK/camilla-f16.gguf"   # keep only the ~4 GB Q4 (7B)
}

send_to_laptop() {   # retry forever until it lands
    while true; do
        echo "[send] trying laptop $LAPTOP_IP ..."
        # BatchMode=yes => never hang on a password prompt (requires key auth).
        # 🟢 Linux destination path has no spaces, so no quoting hack is needed.
        if scp -o ConnectTimeout=10 -o BatchMode=yes \
               "$WORK/camilla-q4.gguf" \
               "${LAPTOP_USER}@${LAPTOP_IP}:${LAPTOP_DIR}/camilla-q4.gguf"; then
            echo "[send] delivered."
            return 0
        fi
        echo "[send] laptop unreachable — retrying in $((RETRY/60)) min"
        sleep "$RETRY"
    done
}

echo "[watch] watching $CKPT_DIR, $GRPO_CKPT_DIR and the finished adapters every ${POLL}s"
while true; do
    latest="$(latest_ready_model)"                                    # "<path> <mtime>", or empty
    if [ -n "$latest" ]; then
        last="$(cat "$STATE" 2>/dev/null || echo "")"
        if [ "$latest" != "$last" ]; then
            model="${latest% *}"                                      # drop the mtime
            echo "[watch] new model to export: $model"
            if export_gguf "$model"; then
                send_to_laptop
                echo "$latest" > "$STATE"   # recorded only AFTER a successful send (also bumps the file mtime the watchdog checks)
                if [ "$EVAL_GGUF" = 1 ]; then   # after the send, so the laptop isn't kept waiting
                    echo "[eval] scoring the exported GGUF on the test sets (EVAL_GGUF=1)"
                    nice -n 19 python3 "$SCRIPT_DIR/eval_gguf.py" --gguf "$WORK/camilla-q4.gguf" \
                        --label "$model" --split "$EVAL_SPLIT" --threads "$EVAL_THREADS" \
                        || echo "[eval] evaluation failed (the export itself succeeded)"
                fi
            else
                echo "[watch] export failed; will retry on next poll"
            fi
        fi
    fi
    sleep "$POLL"
done