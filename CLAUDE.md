# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Read AI-SPEC.md first

`AI-SPEC.md` is the binding spec for this project. Follow it for every task. Never edit it except §9 (Known Issues & TODO), and don't re-add issues that were removed from §9. Its §8 working agreements apply to every edit:
- Mark every changed line with a trailing `🟢` comment giving the reason. Change only the lines you were asked to change.
- Validate before saying a task is done: `bash -n <script>` for shell, `python3 -m py_compile <file>` for Python.
- "framework" means skeleton code plus comments. "script" or "program" means complete, working, annotated code.

The spec describes some planned pieces as if they exist (`SPEC.md`). Check the actual tree before you rely on one. The spec also spells the scripts with underscores (`run_cycle.sh`, `run_grpo.sh`, `run_training.sh`); the real files use hyphens (`scripts/run-cycle.sh`, `scripts/run-grpo.sh`, `scripts/run-training.sh`). `scripts/auto-export.sh` is tracked in the repo now, but it only runs on GPUServer. <!-- 🟢 CodeDebugDataset.py removed from the planned-pieces list (it was dead code and is deleted) -->

## What this is

Camilla, a local, offline code-debugging assistant. Qwen2.5-Coder-7B-Instruct is QLoRA-fine-tuned in two stages (SFT, then GRPO with a compile-and-run reward), merged, converted to a Q4_K_M GGUF, and served through llama.cpp or Ollama. Training runs on GPUServer (RTX 2060 8 GB, Turing: fp16 only, no FlashAttention-2, paged 8-bit optimizer required). This laptop is the dev and inference machine.

## Commands

There is no test suite, linter, or CI. Python runs from `venv/`. `setup_env.sh` prefers Python 3.12 (the GPUServer venv); the laptop venv is Python 3.15 with CPU-only torch and no trl or llama-cpp-python, so training runs only on GPUServer and `chat.py` needs `setup_env.sh --with-llama` first. <!-- 🟢 was "(Python 3.12)", which only matches GPUServer -->

```bash
bash scripts/setup_env.sh [--recreate] [--cpu] [--with-llama] [--with-vllm]   # build/verify venv; `source` it to also activate
bash scripts/run-training.sh          # builds missing parquet datasets, then runs SFT (ml/training/train.py)
python3 ml/training/train_grpo.py     # stage 2 GRPO; requires artifacts/final_adapter + Docker gcc:13 image
python3 ml/training/debug_samples.py  # self-test of the reward function (local gcc backend); expect 1.0 / -1.0 lines
python3 ml/models/merge_adapter.py    # merge artifacts/grpo_adapter (else final_adapter) into fp16 base → artifacts/merged-camilla
bash scripts/run-camilia.sh           # interactive CLI chat against artifacts/camilla-q4.gguf (ml/models/chat.py)
bash scripts/watchdog.sh              # supervise training, auto-restart with AUTO_RESUME=1, ntfy alerts via NTFY_TOPIC

# Web UI (Rust): needs Ollama running with a model named "camilla", built from ./Modelfile
ollama create camilla -f Modelfile
cd serve-rs && cargo run              # serves static/ + POST /ask on http://127.0.0.1:8080

# Desktop app (Tauri v2): same UI + server in a native window; also needs Ollama + "camilla"
# One-time on Fedora: sudo dnf install webkit2gtk4.1-devel librsvg2-devel libappindicator-gtk3-devel libxdo-devel
cd desktop && cargo run               # starts serve-rs on a random 127.0.0.1 port and opens a window on it
```

`train.py` is GPU-only: the `DEBUG_MODE` CPU smoke test was removed. For a quick validation run, set `SUBSET` in `ml/training/train.py` to a row count (`None` = full dataset). It's a source constant, not a flag. <!-- 🟢 DEBUG_MODE no longer exists -->

`setup_env.sh`, `run-training.sh`, `run-grpo.sh` and `run-cycle.sh` find the repo root from their own location (`SCRIPT_DIR/..`) and work anywhere. `watchdog.sh`, `auto-export.sh`, `backup-model.sh` and `run-camilia.sh` still hardcode `$HOME/UnnamedAIProject`, which is the GPUServer layout. On this laptop the repo is at `~/Projects/PersonalProjects/UnnamedAIProject`, so those four won't find it here without `PROJECT=...` (watchdog.sh only) or an edit. The Python code finds the repo root from `__file__` and works anywhere. <!-- 🟢 was "the shell scripts other than setup_env.sh hardcode"; the run-* scripts derive the root now -->

## Architecture

**Model construction happens at import time.** `ml/models/model.py` loads the tokenizer and base model and wraps it in LoRA when the module is imported, and exposes `model` and `tokenizer`. `train.py` imports it through a `sys.path` hack (the IDE's unresolved-import warning can be ignored). With `ADAPTER_PATH` set, the same module loads a saved adapter for inference instead. It picks 4-bit nf4 with bf16 compute on Ampere+ GPUs, fp16 on Turing, and fp32 on CPU. `train.py` then casts the trainable LoRA params to fp32 to avoid the fp16 "unscale" error. All adapters must keep identical `target_modules`.

**Pipeline and artifact flow** (everything under `artifacts/` and `data/` is gitignored, except the one committed parquet):
1. `ml/data/tensor-cs.py` writes `data/debug_explain_pairs_combined.parquet`, which `train.py` uses. `tensor-engineering.py` writes the Math/Eng parquet, which is not used by current training.
2. `train.py` (TRL `SFTTrainer`, completion-only loss) writes `artifacts/checkpoints/`, then `artifacts/final_adapter`. It writes `artifacts/.run_status`, handles SIGINT/SIGTERM by checkpointing and stopping, and resumes from the latest checkpoint when `AUTO_RESUME=1`. MLflow tracking goes to `http://100.83.36.127:5000`, experiment `code-debug-finetune`.
3. `train_grpo.py` (TRL `GRPOTrainer`) continues from `final_adapter` and writes `artifacts/grpo_checkpoints/`, then `artifacts/grpo_adapter`. It fails fast if Docker or the image is missing.
4. Merge, then llama.cpp `convert_hf_to_gguf`, then Q4_K_M produce `artifacts/camilla-q4.gguf`. `auto-export.sh` does this on GPUServer and scp's the file to the laptop.

**Verifiable reward** (`ml/training/debug_samples.py`): this is shared by the SFT `GenerationCheck` probe (it logs `debug_reward`) and by GRPO. It extracts C code from the model output, using either a fenced block or an unfenced `Corrected code:` slice. It wraps the code in a test harness for one fixed problem (`findMedianSortedArrays`), then compiles and runs it in a locked-down `gcc:13` container. Scores: -1.0 if there's no code or it won't compile, -0.3 to 1.0 by the fraction of tests passed, and `None` if the sandbox is unavailable (callers skip it and don't crash).

**Prompt format contract.** Every inference path builds the same raw prompt, `### Code:\n…\n\n### Question:\n…\n\n### Answer:\n`, with stop string `### `, temperature 0, and repeat_penalty 1.3. The paths are `chat.py`, `serve-rs/src/lib.rs` `ask()` (axum proxy that streams Ollama NDJSON as plain text, and returns 502 with Ollama's error message if Ollama is down or fails), and the `Modelfile`. `ask()` also prepends a first-line language comment (`// This is a program in C` / `# This is a program in Python`) to the code from the page's `.c`/`.py` selector. Keep them in sync with the training data format if it changes.

**Front ends.** `serve-rs/` (axum, serves `serve-rs/static/`) is the active web UI (the `ui-redesign` work is merged into `main`). <!-- 🟢 was "being redesigned on branch ui-redesign"; that branch is merged and gone locally --> The page is fully offline: highlight.js 11.9.0 (`highlight.min.js`, `atom-one-dark.min.css`) and JetBrains Mono (`fonts/`, SIL OFL) are vendored in `serve-rs/static/`, with their licenses alongside. The Buffer and the prompt/command box get live syntax highlighting from a coloured `<pre>` layered under each transparent textarea, so their font, size, padding and wrapping must stay identical. Commands (`/help`, `/load`, `/pwd`, `/cd`, `/ls`, …) are parsed in Rust in `serve-rs/src/parse_command.rs`. `frontend/` holds the old static project-info page, which nothing serves. The `api/routes` and `api/schema` folders are empty placeholders (the unused FastAPI stub `api/server.py` was deleted). <!-- 🟢 frontend/ is not empty --> `desktop/` is the Tauri v2 desktop app: it embeds `serve-rs` (now a library, `serve-rs/src/lib.rs`) on a random localhost port and opens a native window on it, so the page and handlers are shared with the browser version; inference still goes to Ollama. The llama.cpp sidecar, first-run model download, and resource governor from AI-SPEC §4.2 are not built yet.

## Git

Push over HTTPS to `git.monica.rocks`. SSH doesn't work because the host is behind Cloudflare, which also caps pushes at ~100 MB. Never commit checkpoints, GGUFs, datasets, or `__pycache__`.
