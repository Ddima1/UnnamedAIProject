#!/usr/bin/env bash
# =============================================================================
# setup_env.sh  --  create/populate the UAIP (Camilla) training venv.
#
# Installs every dependency the ml/ code imports (torch, transformers, trl, peft,
# bitsandbytes, datasets, pandas, pyarrow, scikit-learn, requests, mlflow,
# accelerate), verifies the imports, and checks the Docker reward sandbox + GPU.
#
# USAGE:
#   bash setup_env.sh            # install, then prints the activate command
#   source setup_env.sh          # install AND activate the venv in THIS shell
#
# FLAGS:
#   --recreate     delete and rebuild the venv from scratch
#   --cpu          install the CPU-only torch wheel (no-GPU dev boxes only — train.py needs a GPU now) # 🟢 was "(for DEBUG_MODE smoke tests)"; DEBUG_MODE was removed from train.py
#   --with-llama   also build llama-cpp-python (needed by chat.py inference)
#   --with-vllm    also install vllm (optional, faster GRPO generation)
#
# OVERRIDES (env vars):
#   PROJECT_ROOT=/path/to/UnnamedAIProject
#   VENV_DIR=/path/to/venv
#   TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124   # pin a CUDA build
# =============================================================================

# --- detect whether we were sourced (so we can activate the caller's shell) ---
(return 0 2>/dev/null) && SOURCED=1 || SOURCED=0
set -uo pipefail
[ "$SOURCED" -eq 0 ] && set -e      # strict mode only when executed, so a failure
                                    # here never kills an interactive shell

# ------------------------------- configuration -------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # 🟢 also correct when the script is sourced
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"   # 🟢 repo root from this script's location (was $HOME/UnnamedAIProject)
VENV_DIR="${VENV_DIR:-$PROJECT_ROOT/venv}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-}"
DOCKER_IMAGES=(gcc:13 python:3.12-slim)   # reward sandboxes: C (SFT debug_reward + GRPO), Python (GRPO)
# Prefer a torch/bitsandbytes-friendly interpreter; the system python3.14 is too
# new for many ML wheels, so we skip it in favor of 3.10-3.12.
PY_CANDIDATES=(python3.12 python3.11 python3.10 python3)

# ---------------------------------- flags ------------------------------------
RECREATE=0; CPU_ONLY=0; WITH_LLAMA=0; WITH_VLLM=0
for arg in "$@"; do
  case "$arg" in
    --recreate)   RECREATE=1 ;;
    --cpu)        CPU_ONLY=1 ;;
    --with-llama) WITH_LLAMA=1 ;;
    --with-vllm)  WITH_VLLM=1 ;;
    *) echo "[warn] unknown flag ignored: $arg" ;;
  esac
done

# ------------------------------- tiny helpers --------------------------------
_say()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
_warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*"; }
_fail() { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2
          if [ "$SOURCED" -eq 1 ]; then return 1; else exit 1; fi; }

# --------------------------- 1. pick an interpreter --------------------------
_say "Locating a Python interpreter (3.10-3.12 preferred)"
PYBIN=""
for c in "${PY_CANDIDATES[@]}"; do
  if command -v "$c" >/dev/null 2>&1; then PYBIN="$(command -v "$c")"; break; fi
done
[ -n "$PYBIN" ] || _fail "No python found. Install python3.12 (python3.12-venv)."
echo "    using: $PYBIN ($($PYBIN --version 2>&1))"

# ------------------------------ 2. venv --------------------------------------
if [ "$RECREATE" -eq 1 ] && [ -d "$VENV_DIR" ]; then
  _say "Removing existing venv ($VENV_DIR)"; rm -rf "$VENV_DIR"
fi
if [ ! -d "$VENV_DIR" ]; then
  _say "Creating venv at $VENV_DIR"
  "$PYBIN" -m venv "$VENV_DIR" || _fail "venv creation failed (need the pythonX-venv package)."
else
  _say "Reusing existing venv at $VENV_DIR"
fi
PIP="$VENV_DIR/bin/pip"
PYV="$VENV_DIR/bin/python"

# --------------------------- 3. base tooling ---------------------------------
_say "Upgrading pip / setuptools / wheel"
"$PIP" install --upgrade pip setuptools wheel || _fail "pip upgrade failed."

# ------------------------------- 4. torch ------------------------------------
# torch is installed on its own so the CUDA build can be chosen deliberately.
_say "Installing PyTorch"
if [ "$CPU_ONLY" -eq 1 ]; then
  "$PIP" install torch --index-url https://download.pytorch.org/whl/cpu || _fail "torch (cpu) install failed."
elif [ -n "$TORCH_INDEX_URL" ]; then
  "$PIP" install torch --index-url "$TORCH_INDEX_URL" || _fail "torch install failed ($TORCH_INDEX_URL)."
else
  "$PIP" install torch || _fail "torch install failed."
fi

# ---------------------------- 5. core deps -----------------------------------
# Everything imported across model.py, train.py, train_grpo.py, the dataset
# builders.   # 🟢 CodeDebugDataset.py removed (dead code)
CORE=(
  transformers trl peft accelerate   # model + SFT/GRPO trainers + LoRA
  bitsandbytes                       # 4-bit QLoRA (GPU)
  datasets                           # HF Dataset / load_dataset
  pandas pyarrow                     # parquet read/write
  scikit-learn                       # train_test_split
  requests                           # MLflow health check
  mlflow                             # experiment tracking
)
_say "Installing core dependencies: ${CORE[*]}"
"$PIP" install --upgrade "${CORE[@]}" || _fail "core dependency install failed."

# ---------------------------- 6. optional deps -------------------------------
if [ "$WITH_LLAMA" -eq 1 ]; then
  _say "Building llama-cpp-python (chat.py inference)"
  "$PIP" install llama-cpp-python || _warn "llama-cpp-python build failed (needs a C compiler/toolchain)."
fi
if [ "$WITH_VLLM" -eq 1 ]; then
  _say "Installing vllm (optional, faster GRPO generation)"
  "$PIP" install vllm || _warn "vllm install failed (version-sensitive; skip if it conflicts)."
fi

# ------------------------- 7. verify the imports -----------------------------
_say "Verifying imports"
"$PYV" - <<'PY' || _fail "Import verification failed — see the traceback above."
import importlib
core = ["torch","transformers","trl","peft","accelerate","bitsandbytes",
        "datasets","pandas","pyarrow","sklearn","requests","mlflow"]
for m in core:
    mod = importlib.import_module(m)
    print(f"  {m:<14} {getattr(mod,'__version__','(no __version__)')}")
# the two trainers this project actually uses must import cleanly
from trl import SFTTrainer, GRPOTrainer   # noqa: F401
print("  trl trainers   SFTTrainer + GRPOTrainer OK")
import torch
print(f"  CUDA available  {torch.cuda.is_available()}")
PY

# ------------------- 8. Docker reward sandbox check --------------------------
_say "Checking the Docker reward sandbox"
if ! command -v docker >/dev/null 2>&1; then
  _warn "docker not found — the reward will return None and debug_reward won't be logged."
elif ! docker info >/dev/null 2>&1; then
  _warn "docker daemon not reachable, or '$USER' is not in the 'docker' group."
  _warn "fix: add to the group (needs an admin) then re-login:  sudo usermod -aG docker $USER"
else
  for img in "${DOCKER_IMAGES[@]}"; do
    if docker image inspect "$img" >/dev/null 2>&1; then
      echo "    image present: $img"
    else
      echo "    pulling $img ..."
      docker pull "$img" || _warn "could not pull $img (check network)."
    fi
  done
fi

# ------------------------------ 9. finish ------------------------------------
_say "Done."
if [ "$SOURCED" -eq 1 ]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  echo "    venv ACTIVATED in this shell ($(python --version 2>&1))."
else
  echo "    To activate it:   source \"$VENV_DIR/bin/activate\""
  echo "    (or re-run as:    source setup_env.sh    to activate automatically)"
fi