#!/usr/bin/env bash
set -uo pipefail   # NOT -e: we want to survive transient failures and keep looping

# ---------------- config ----------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # 🟢
PROJECT="$(cd "$SCRIPT_DIR/.." && pwd)"   # 🟢 repo root from this script's location (was $HOME/UnnamedAIProject)
CKPT_DIR="$PROJECT/artifacts/checkpoints"          # where train.py saves checkpoint-* (SFT)
GRPO_CKPT_DIR="$PROJECT/artifacts/grpo_checkpoints" # 🟢 where train_grpo.py saves checkpoint-* (GRPO) — watch both stages live
LLAMA="$PROJECT/scripts/llama.cpp"
WORK="$PROJECT/artifacts/_export"                  # scratch for merged model + gguf
STATE="$PROJECT/artifacts/.last_exported"          # 🟢 now stores the last exported checkpoint PATH (was a number); also the watchdog's export-freshness marker

# laptop target (scp over Tailscale) — EDIT if these change
LAPTOP_USER="monicadimaio"                         # 🟢 was "vince" (dead Windows laptop)
LAPTOP_IP="100.124.140.17"                         # 🟢 was 100.100.183.11 — now devlaptop (Fedora)
LAPTOP_DIR="/home/monicadimaio/Projects/PersonalProjects/UnnamedAIProject/artifacts"  # 🟢 Linux repo artifacts dir where chat.py reads camilla-q4.gguf (was C:/UAIP/artifacts)

POLL=300       # look for new checkpoints every 5 min
RETRY=1800     # retry the send every 30 min while the laptop is unreachable

mkdir -p "$WORK"
source "$PROJECT/venv/bin/activate"

ckpt_ready() {   # fully written? trainer_state.json is written last, so it's a good sentinel
    [ -f "$1/adapter_config.json" ] && \
    [ -f "$1/adapter_model.safetensors" ] && \
    [ -f "$1/trainer_state.json" ]
}

# 🟢 newest READY checkpoint across BOTH the SFT and GRPO dirs, by mtime (so the
#    later GRPO checkpoints naturally win once that stage starts producing them).
latest_ready_ckpt() {
    local best="" bestt=0 c t
    for d in "$CKPT_DIR" "$GRPO_CKPT_DIR"; do
        [ -d "$d" ] || continue
        for c in "$d"/checkpoint-*; do
            [ -d "$c" ] || continue
            ckpt_ready "$c" || continue
            t="$(stat -c %Y "$c" 2>/dev/null || echo 0)"
            if [ "$t" -gt "$bestt" ]; then bestt="$t"; best="$c"; fi
        done
    done
    echo "$best"
}

export_gguf() {  # $1 = checkpoint dir -> produces $WORK/camilla-q4.gguf
    local ckpt="$1"
    echo "[export] merging $ckpt on CPU (won't touch the training GPU)"
    # device_map=cpu so the merge does NOT grab the GPU that training is using.
    # Works for both SFT and GRPO checkpoints: each is a LoRA adapter on the 7B base
    # (the GRPO adapter already incorporates the SFT weights it continued from).
    python3 - "$ckpt" "$WORK/merged" <<'PY' || return 1
import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
ckpt, out = sys.argv[1], sys.argv[2]
BASE = "Qwen/Qwen2.5-Coder-7B-Instruct"
tok = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map="cpu")
m = PeftModel.from_pretrained(base, ckpt).merge_and_unload()
m.save_pretrained(out, safe_serialization=True); tok.save_pretrained(out)
print("merged ->", out)
PY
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

echo "[watch] watching $CKPT_DIR and $GRPO_CKPT_DIR every ${POLL}s"   # 🟢 both stages
while true; do
    ckpt="$(latest_ready_ckpt)"                                       # 🟢 newest ready across both dirs
    if [ -n "$ckpt" ]; then
        last="$(cat "$STATE" 2>/dev/null || echo "")"                 # 🟢 compare by PATH
        if [ "$ckpt" != "$last" ]; then
            echo "[watch] new checkpoint detected: $ckpt"
            if export_gguf "$ckpt"; then
                send_to_laptop
                echo "$ckpt" > "$STATE"     # 🟢 record the exported path only AFTER a successful send (also bumps the file mtime the watchdog checks)
            else
                echo "[watch] export failed; will retry on next poll"
            fi
        fi
    fi
    sleep "$POLL"
done