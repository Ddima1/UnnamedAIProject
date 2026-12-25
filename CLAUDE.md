# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Read AI-SPEC.md first

`AI-SPEC.md` is the binding spec for this project. Follow it for every task. Never edit it except §9 (Known Issues & TODO), and don't re-add issues that were removed from §9. Its §8 working agreements apply to every edit:
- Mark every changed line with a trailing `🟢` comment giving the reason. Change only the lines you were asked to change.
- Commits: a change the user explicitly approves for committing (they must say so) may skip the 🟢 convention. Every commit must have a message, formatted as `Monica Agent:<Changelog>`; "Monica" is replaced by the name of whoever's AI agent is making the change (e.g. `Alex Agent:<Changelog>`). <!-- 🟢 user-approved rule, mirrors AI-SPEC §8; name is whoever's agent commits -->
- Roles and branches: whatever the agent (Claude, ChatGPT or any other), you are the owner's junior software engineer; the owner is the senior developer and the OIC (officer in charge) of this project, with the final say. Never commit to `main`. To propose a feature, send a standard feature request first (what, why, and the files it touches). You may create a branch off `main` for that work for the owner to review, but never merge it. <!-- 🟢 user-approved rule, mirrors AI-SPEC §8 -->
- Validate before saying a task is done: `bash -n <script>` for shell, `python3 -m py_compile <file>` for Python.
- "framework" means skeleton code plus comments. "script" or "program" means complete, working, annotated code.

The spec describes some planned pieces as if they exist (`SPEC.md`). Check the actual tree before you rely on one. The spec also spells the scripts with underscores (`run_cycle.sh`, `run_grpo.sh`, `run_training.sh`); the real files use hyphens (`scripts/run-cycle.sh`, `scripts/run-grpo.sh`, `scripts/run-training.sh`). `scripts/auto-export.sh` is tracked in the repo now, but it only runs on GPUServer. <!-- 🟢 CodeDebugDataset.py removed from the planned-pieces list (it was dead code and is deleted) -->

## What this is

Camilla, a local, offline code-debugging assistant. Qwen2.5-Coder-7B-Instruct is QLoRA-fine-tuned in two stages (SFT, then GRPO with a compile-and-run reward), merged, converted to a Q4_K_M GGUF, and served through llama.cpp or Ollama. Training runs on GPUServer (RTX 2060 8 GB, Turing: fp16 only, no FlashAttention-2, paged 8-bit optimizer required). This laptop is the dev and inference machine.

## Commands

There is no test suite, linter, or CI. Python runs from `venv/`. `setup_env.sh` prefers Python 3.12 (the GPUServer venv); the laptop venv is Python 3.15 with CPU-only torch and no trl or llama-cpp-python, so training runs only on GPUServer and `chat.py` needs `setup_env.sh --with-llama` first. <!-- 🟢 was "(Python 3.12)", which only matches GPUServer -->

```bash
bash scripts/setup_env.sh [--recreate] [--cpu] [--with-llama] [--with-vllm]   # build/verify venv; `source` it to also activate
bash scripts/run-training.sh          # builds the SFT parquet if missing or older than tensor-cs.py, then runs SFT (ml/training/train.py)
python3 ml/training/train_grpo.py     # stage 2 GRPO; requires artifacts/final_adapter + Docker gcc:13 and python:3.12-slim images; AUTO_RESUME=1 resumes
python3 ml/training/debug_samples.py  # self-test of the old single-problem reward (local gcc backend); expect 1.0 / -1.0 lines
cd ml/training/grpo_testsets/c/02_two_sum && gcc -std=c11 -w tests.c -o /tmp/t && /tmp/t   # one GRPO test set vs its solution; -DCANDIDATE='"buggy.c"' for another file
cd ml/training/grpo_testsets/python/02_two_sum && python3 tests.py                      # same for Python; CANDIDATE=buggy.py for another file
python3 ml/models/merge_adapter.py    # merge artifacts/grpo_adapter (else final_adapter) into fp16 base → artifacts/merged-camilla
python3 ml/models/stream_merge.py ADAPTER OUT   # same merge, ~1 GB in RAM at a time (auto-export.sh uses it); --base, --part-mb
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

Every script in `scripts/` finds the repo root from its own location (`SCRIPT_DIR/..`), so they work on GPUServer and on this laptop (`~/Projects/PersonalProjects/UnnamedAIProject`) alike; `PROJECT=...` (watchdog.sh) and `PROJECT_ROOT=...` (setup_env.sh) still override it. The Python code finds the repo root from `__file__` and works anywhere. <!-- 🟢 watchdog/auto-export/backup-model/run-camilia/setup_env no longer hardcode $HOME/UnnamedAIProject -->

## Architecture

**Model construction happens at import time.** `ml/models/model.py` loads the tokenizer and base model and wraps it in LoRA when the module is imported, and exposes `model` and `tokenizer`. `train.py` imports it through a `sys.path` hack (the IDE's unresolved-import warning can be ignored). With `ADAPTER_PATH` set, the same module loads a saved adapter for inference instead. It picks 4-bit nf4 with bf16 compute on Ampere+ GPUs, fp16 on Turing, and fp32 on CPU. `train.py` then casts the trainable LoRA params to fp32 to avoid the fp16 "unscale" error. All adapters must keep identical `target_modules`.

**Pipeline and artifact flow** (`artifacts/` and `data/tokenized/` are gitignored; the rest of `data/` is not, so never `git add` the split parquets or new datasets by accident): <!-- 🟢 data/ was never gitignored -->
1. `ml/data/tensor-cs.py` writes `data/debug_explain_pairs_combined.parquet`, which `train.py` uses. `tensor-engineering.py` writes the Math/Eng parquet, which is not used by current training.
2. `train.py` (TRL `SFTTrainer`, completion-only loss) writes `artifacts/checkpoints/`, then `artifacts/final_adapter`. The train/eval split groups rows by their code, so the 500 eval rows (`EVAL_ROWS`) are unseen code; eval runs every `SAVE_STEPS` (250) and `final_adapter` is the checkpoint with the lowest `eval_loss` (`load_best_model_at_end`), not the last step. It writes `artifacts/.run_status`, handles SIGINT/SIGTERM/SIGHUP by checkpointing and stopping, and resumes from the latest checkpoint when `AUTO_RESUME=1`. MLflow tracking goes to `http://100.83.36.127:5000`, experiment `code-debug-finetune`.
   Before training, `train.py` drops rows over `MAX_LENGTH` tokens (never truncates them; it tokenizes only the first `MAX_LENGTH * 8` characters before giving up on a row) and caches each tokenized split as `data/tokenized/<split>-<max_len>-<hash>.parquet`. The hash covers the split's bytes, the tokenizer, `MAX_LENGTH` and `TOKENIZE_VERSION`. Bump `TOKENIZE_VERSION` when you change the prompt format or the tokenizing code, or a stale cache will be reused. Rows are not padded (TRL's collator pads each batch and keeps these `labels`), and `check_completion_only_labels` stops the run before training if the installed TRL's collator would rebuild them and train on the prompt or on padding. `tensor-cs.py` deduplicates rows in one pass with a whitespace-insensitive hash set. <!-- 🟢 new: tokenized cache, over-length drop, hash dedupe -->
3. `train_grpo.py` (TRL `GRPOTrainer`) continues from `final_adapter` and writes `artifacts/grpo_checkpoints/`, then `artifacts/grpo_adapter`. Its dataset is the 30 training problems in `ml/training/grpo_testsets/` (01–15, in C and Python) × `PHRASINGS_PER_PROBLEM` (3) seeded question phrasings = 90 prompts; the `language`/`problem` columns reach `reward_fn` as kwargs. Problems 16–20 (`testset_reward.HELDOUT`, 10 prompts) are never trained on: they are scored as `eval_reward` every `SAVE_STEPS` (10, so 7 evals in the 66-step run) and once before training (the SFT baseline), the best checkpoint on them becomes `grpo_adapter` (`load_best_model_at_end`), and the run ends by printing baseline vs best. It fails fast if Docker or either image is missing. Crash safety mirrors SFT: SIGINT/SIGTERM/SIGHUP save a checkpoint at the next step and exit 130 without writing `grpo_adapter` (so `run-cycle.sh` marks the cycle failed and the watchdog resumes it, unless `.cycle_stop` exists), and `AUTO_RESUME=1` (`run-grpo.sh --resume`) resumes from the newest checkpoint that has a `trainer_state.json`. It writes no `.run_status`: the watchdog reads `run-cycle.sh`'s `.cycle_status`, and the exit code does that job.
4. Merge, then llama.cpp `convert_hf_to_gguf`, then Q4_K_M produce `artifacts/camilla-q4.gguf`. `auto-export.sh` does this on GPUServer for every new checkpoint, and for each stage's finished adapter (`final_adapter`, then `grpo_adapter`: the best held-out checkpoint), and scp's the file to the laptop. It merges with `ml/models/stream_merge.py`, which adds `scale * B @ A` (fp32) to each LoRA-targeted weight while streaming the base safetensors into ~1 GB fp16 parts, so it never holds the ~15 GB fp16 7B in GPUServer's 15 GB of RAM while training runs. It refuses adapters with DoRA, `modules_to_save` or rank/alpha patterns (use `merge_adapter.py` for those).

**Verifiable rewards.** Both score -1.0 if there's no code or it won't compile, -0.3 to 1.0 by the fraction of tests passed, and `None` if the sandbox is unavailable (callers skip it and don't crash).
- `ml/training/debug_samples.py`: the original single-problem reward. It extracts C from the model output (a fenced block or an unfenced `Corrected code:` slice), wraps it in a harness for `findMedianSortedArrays`, and compiles and runs it in a locked-down `gcc:13` container. Nothing trains on it any more: `PROMPT_VARIANTS`/`get_prompt` and the reward constants are still imported from it.
- `ml/training/testset_reward.py` (GRPO reward, and the SFT `GenerationCheck` probe, which rotates through the 30 training problems and logs `debug_reward` / `debug_reward_<lang>`): `reward_testset(output, language, problem)` takes the last fenced block that defines the problem's function (else a `Corrected code:` slice, else raw code), writes it as `candidate.c`/`candidate.py` next to that problem's `tests` file, and runs it in the same locked-down container (`gcc:13` or `python:3.12-slim`). Each test set (`grpo_testsets/<lang>/NN_name/{buggy,solution,tests}`, runners `c/harness.h` and `python/harness.py`) runs every test in a forked child with a 2 s limit, reports passes through a private pipe, and tags result lines with a random per-run value, so a crash, hang, `exit()` or printed fake result can't earn credit. `grpo_testsets/README.md` lists the problems and planted bugs. The `buggy` files are the prompts: never add comments or 🟢 markers to them.

**Prompt format contract.** Every inference path builds the same raw prompt, `### Code:\n…\n\n### Question:\n…\n\n### Answer:\n`, with stop string `### `, temperature 0, and repeat_penalty 1.3. The paths are `chat.py`, `serve-rs/src/lib.rs` `ask()` (axum proxy that streams Ollama NDJSON as plain text, and returns 502 with Ollama's error message if Ollama is down or fails), and the `Modelfile`. The page's `.c`/`.py` selector is not sent to the model: `ask()` adds no language line, matching the training data. Keep them in sync with the training data format if it changes. <!-- 🟢 language line dropped from ask() -->

**Front ends.** `serve-rs/` (axum, serves `serve-rs/static/`) is the active web UI (the `ui-redesign` work is merged into `main`). <!-- 🟢 was "being redesigned on branch ui-redesign"; that branch is merged and gone locally --> The page is fully offline: highlight.js 11.9.0 (`highlight.min.js`, `atom-one-dark.min.css`) and JetBrains Mono (`fonts/`, SIL OFL) are vendored in `serve-rs/static/`, with their licenses alongside. The Buffer and the prompt/command box get live syntax highlighting from a coloured `<pre>` layered under each transparent textarea, so their font, size, padding and wrapping must stay identical. Commands (`/help`, `/load`, `/pwd`, `/cd`, `/ls`, …) are parsed in Rust in `serve-rs/src/parse_command.rs`. `frontend/` holds the old static project-info page, which nothing serves. The `api/routes` and `api/schema` folders are empty placeholders (the unused FastAPI stub `api/server.py` was deleted). <!-- 🟢 frontend/ is not empty --> `desktop/` is the Tauri v2 desktop app: it embeds `serve-rs` (now a library, `serve-rs/src/lib.rs`) on a random localhost port and opens a native window on it, so the page and handlers are shared with the browser version; inference still goes to Ollama. The llama.cpp sidecar, first-run model download, and resource governor from AI-SPEC §4.2 are not built yet.

## Git

Push over HTTPS to `git.monica.rocks`. SSH doesn't work because the host is behind Cloudflare, which also caps pushes at ~100 MB. Never commit checkpoints, GGUFs, datasets, or `__pycache__`.

## Notes for future agents <!-- 🟢 new section: notes logged by agents for later sessions -->

- **Branches.** `training-pipeline-fixes` was cut from `main`. `data-fixes` and `training-fixes` are its sub-branches and merge back into it, not into `main`. Data issues are worked on `data-fixes`, training issues on `training-fixes`. <!-- 🟢 branch workflow -->
- **Pushing.** Agent sessions have no stored git credentials for `git.monica.rocks`, so `git push` fails with "could not read Username" (the `!` prefix fails too, since it has no TTY). Commit when asked, then tell the user to push. <!-- 🟢 agents can't push -->
- **🟢 exemptions last one prompt.** When the user says a change needs no green markers, that applies to that prompt only. The convention itself stays. <!-- 🟢 one-prompt exemption is not a policy change -->
- **Decided by design: don't re-add these to §9.** The stopped-SFT run saving `final_adapter` (it keeps progress after crashes or graceful stops). `MAX_LENGTH = 1024` (the GPUServer OOM fix). The Python dataset rows being StackOverflow Q&A rather than strict debugging pairs (LeetCode-style data comes later). Gitignored `__pycache__` files. <!-- 🟢 user decisions from past sessions -->
- **Language hint.** `ask()` used to prepend a language comment that training never had; it was dropped (option 1). If the model ever confuses C with Python, the agreed next step is to put the language in the Question text, or the header, in both `tensor-cs.py`/`train.py` and `ask()` at the next dataset rebuild. That needs retraining. <!-- 🟢 decision made: line dropped; option 2 kept for later -->
- **Dataset rebuilds.** `data/debug_explain_pairs_combined.parquet` (~82 MB) is tracked in git, so `run-training.sh` rebuilds it whenever `ml/data/tensor-cs.py` is newer than it, not only when it's missing. The committed copy predates the `strip_html` fix (ff54d1d), so the next SFT run on GPUServer rebuilds it. Don't commit the rebuilt file without checking it stays under Cloudflare's ~100 MB push cap.
- **Testing on the laptop.** The laptop venv has no trl, transformers or llama-cpp, so the data and training scripts can't be imported here. To test a single function, extract it with `ast` and run it on sample input. Use `py_compile` for the whole file. <!-- 🟢 how to test without training deps -->
- **Auto mode blocks** running vendored third-party JS (e.g. `highlight.min.js`) in node, and headless browser renders. Don't work around a block. Validate with `node --check` on extracted page JS and `cargo build`, and ask the user to check the UI visually (`cd desktop && cargo run`). <!-- 🟢 known auto-mode limits -->
- **Selective commits.** When unrelated work is uncommitted, stage only the requested files or hunks, so other changes stay out of the commit. <!-- 🟢 keep commits scoped -->
