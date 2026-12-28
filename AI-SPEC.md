# UnnamedAIProject (UAIP) — Specification

THE FOLLOWING IS A FILE TO BE READ BY AI AND AI AGENTS, THIS IS SPECIFICATIONS AND TERMS ANY AND ALL AI MUST FOLLOW. 
THIS FILE IS NOT TO BE EDITED BY ANY AI. EXCEPT FOR SECTION 9.

THE FOLLOWING IS THE SPECIFICATIONS ALL AI AGENTS MUST FOLLOW:



> Consolidated spec + working context for the UAIP / "Camilla" project.
> Use as a repo `SPEC.md` and/or as context for an IDE coding agent.
> Last updated: 2026-12-20.

---

## 1. Project Overview & Goal

UAIP is a **local, offline, privacy-preserving code assistant** built around small
open-weight models fine-tuned for a narrow task (code debugging/explanation),
shipped as a downloadable desktop app.

- **Codename:** Camilla (note: MLflow runs are mislabeled `camelia-training-NNN` — align naming).
- **Long-term product vision:** one shared base model + multiple **domain QLoRA
  adapters** (Math, CS, Eng) that a user can run as several "agents" to decompose
  and solve complex problems.
- **Hard constraint:** must run on **low-end consumer hardware** (down to 8 GB RAM
  laptops). Capability comes from **specialization (SFT + verifiable-reward RL)**,
  not from scaling the model up.

### Guiding principle
A 6–8 GB machine will never run a frontier-scale model. The win condition is **"a
small model that is narrowly excellent at debugging,"** with long inputs **chunked**
and complex tasks **decomposed** across specialist adapters — not a general genius.

---

## 2. Model Selection & Deployment Tiers

Base family: **Qwen2.5-Coder-Instruct** (chosen for strong code performance, mature
`llama.cpp`/GGUF + `peft`/`trl` support, and pipeline continuity).

| User RAM tier | Model | Quant | Notes |
|---|---|---|---|
| 8 GB (ThinkPad-class, iGPU) | **Qwen2.5-Coder-3B** | Q4_K_M (~2 GB) | fits + responsive; the safe default |
| 16 GB (mainstream) | **Qwen2.5-Coder-7B** | Q4_K_M (~5 GB) | the 7B's real home |
| 32 GB (high-end) | 7B, or 14B for max quality | Q4_K_M | lots of headroom |

**Current base: `Qwen/Qwen2.5-Coder-7B-Instruct`** (migrated from 3B).

### Rejected alternatives (and why)
- **Qwen3-Coder** — smallest variant is 30B-A3B (MoE); all experts resident → ~16 GB+. No small variant fits 8 GB.
- **Qwen3.5-9B** — multimodal VLM, immature GGUF/fine-tune support, ~12 GB-class footprint; not an 8 GB model.

### Memory rules of thumb (Q4, incl. ~8K KV + OS overhead)
- 3B ≈ 3 GB usable · 7B ≈ 6 GB usable · 14B ≈ 10 GB+ usable.
- **"8 GB VRAM" ≠ "8 GB system RAM."** On a CPU/iGPU laptop the OS eats 3–4 GB first.
- RAM pressure is a **cliff** (swap-thrash / OOM), not graceful throttling. Size by
  *usable* RAM with headroom; auto-pick the tier at launch; benchmark the **quantized** GGUF, not the fp16 checkpoint.

---

## 3. Infrastructure

| Host | Role | Spec | Tailscale | Access |
|---|---|---|---|---|
| **GPUServer** (`gpuserver`) | Training + GGUF export | Ubuntu, i7-9700F, **RTX 2060 8 GB (Turing)**, 15 GB RAM, 1.8 TB | `100.114.240.60` | `ssh GPUServer` → `monica@gpuserver` |
| **devlaptop** (`devlaptop`) | Dev + inference client | Fedora, Ultra 9 285H, Arc 140T iGPU, **32 GB RAM** | `100.124.140.17` | user `monicadimaio` |
| **MonicaServer** (`monicaserver`) | MLflow + git host | — | `100.83.36.127` | `ssh MainServer` → `Monica@monicaserver`; also via cloudflared `ssh.monica.rocks` |

- **Repo path:** GPUServer `~/UnnamedAIProject`; laptop `~/Projects/PersonalProjects/UnnamedAIProject`.
- **venv:** `<repo>/venv` (Python 3.12). Create with `setup_env.sh`.
- **MLflow:** `http://100.83.36.127:5000`, experiment `code-debug-finetune`. Read run metrics with the local client or an SSH tunnel; it's behind Cloudflare Access (no direct public API).
- **Git:** Gitea at `git.monica.rocks` (repo `Monica/UnnamedAIProject`), **behind Cloudflare**.

### Turing (RTX 2060) constraints — important for training
- **No bf16** → use **fp16** mixed precision.
- **No FlashAttention-2** → standard/SDPA attention (more memory, slower).
- 8 GB VRAM is tight for 7B QLoRA → **paged 8-bit optimizer is mandatory**.

---

## 4. Architecture

### 4.1 Multi-adapter design
- One **shared, frozen base** (per size tier) loaded once; **swap/compose LoRA
  adapters** (Math/CS/Eng) per agent. Adapters are small (MB) and bound to the exact
  base checkpoint — **not portable** across sizes/variants (retrain per base).
- `target_modules` must be **identical across all adapters** so they stay interchangeable.

### 4.2 Downloadable app (planned)
- **Shell:** Tauri (Rust) + a `llama.cpp`/Ollama inference sidecar.
- **Models:** GGUF, downloaded on first run (not bundled).
- **Resource governor (Rust):** admission-control RAM budget + cgroup `cpu.max`
  (thread-count fallback off-Linux); **FIFO per-model queues + a concurrency cap**;
  LRU eviction; auto-pick tier by usable RAM. True hard caps are Linux-cgroups;
  cross-platform is soft (thread count + priority).

### 4.3 Output rendering (anti-hallucination)
- The model **never draws** images/graphs/3D. It emits a **structured spec**
  (JSON / DSL / code) that a deterministic renderer in the app draws:
  charts→Vega-Lite, diagrams→Mermaid/Graphviz, math→LaTeX/sympy, 3D→scene config.
- Use `llama.cpp` **GBNF grammar-constrained decoding** to guarantee valid specs.
- Offload **computation** to real code (sympy / sandboxed execution); the model
  only reasons + emits the spec. (Grammar fixes *format* hallucination, not *content* — pair with verification.)

### 4.4 Long scripts / complex tasks on low-end
- Don't brute-force context: moderate ctx (8–16K) + **KV-cache quantization**
  (`--cache-type-k/v q8_0`) + **chunk/retrieve** the relevant region.
- Complex tasks → **decompose + route** across specialist adapters, not a bigger model.

---

## 5. Training Pipeline

Two stages: **SFT → GRPO**, both QLoRA (4-bit nf4 base + LoRA adapters).

### 5.1 Data
- `ml/data/tensor-cs.py` → `data/debug_explain_pairs_combined.parquet`
  (StackOverflow Python + C Q&A + multi-language syntax-error pairs). **Used by `train.py`.**
- `ml/data/tensor-engineering.py` → `data/engineering_math_combined.parquet`
  (Engineering + Math). For the **Math/Eng adapter — NOT used by the current `train.py`.**
- Targets are mixed-format: syntax rows append `"Corrected code:\n<code>"`; SO rows are prose.

### 5.2 LoRA config (`ml/models/model.py`)
- `r=32`, `lora_alpha=64`, `lora_dropout=0.05`, `bias="none"`, `task_type="CAUSAL_LM"`.
- `target_modules = [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]` (all linear).
- 4-bit: `nf4`, double-quant, compute dtype bf16 on Ampere+ else **fp16** (Turing).
- **Safeguard:** in the training path, cast trainable (LoRA) params to **fp32** after
  build to avoid "Attempting to unscale FP16 gradients" under fp16 mixed precision.

### 5.3 SFT (`ml/training/train.py`, TRL `SFTTrainer`)
- `learning_rate=2e-4`, `lr_scheduler_type="cosine_with_min_lr"`,
  `lr_scheduler_kwargs={"min_lr_rate":0.1}`, `warmup_ratio=0.03`, `max_grad_norm=1.0`.
- `num_train_epochs=3`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `MAX_LENGTH=2048`.
- `bf16=False`, **`fp16=not DEBUG_MODE`** (fp16 on GPU; off for CPU debug), **`optim="paged_adamw_8bit"`**.
- **Completion-only loss masking** (prompt + padding tokens set to −100).
- `GenerationCheck` probe: picks 1 of **15 phrasings** + the C `BAD_CODE`
  (findMedianSortedArrays), `max_new_tokens=512`, logs **`debug_reward`** (replaces the
  broken `gen_distinct_ratio`) via the Docker reward.
- Writes `artifacts/.run_status` (running/complete/stopped/crashed); honors `AUTO_RESUME=1`.
- Saves `artifacts/final_adapter`.
- **OOM lever:** if 7B won't fit at runtime, drop `MAX_LENGTH` 2048 → 1024.

### 5.4 GRPO (`ml/training/train_grpo.py`, TRL `GRPOTrainer`) — Stage 2
- Continues from `artifacts/final_adapter` (`is_trainable=True`).
- `num_generations=4`, `learning_rate=1e-5`, `cosine_with_min_lr`, `warmup_ratio=0.03`,
  `max_prompt_length=1024`, `max_completion_length=512`, `temperature=0.8`.
- bf16 gated to Ampere+, else **fp16**; **`optim="paged_adamw_8bit"`**.
- Reward = `reward_code_answer` (Docker sandbox). Startup **fails fast** if docker/image unavailable.
- Saves `artifacts/grpo_adapter`.

### 5.5 Verifiable reward (`ml/training/debug_samples.py`)
- `PROMPT_VARIANTS` (15 phrasings of "what's wrong with this code and why").
- `BAD_CODE` / `GOOD_CODE` = a buggy/fixed C `findMedianSortedArrays`.
- `reward_code_answer(output)`: extract the model's C (fenced block **or** unfenced
  "Corrected code:" slice) → build a test harness → **compile + run in Docker** →
  score by fraction of `TEST_CASES` passed.
  - Reward: no code / won't compile = **−1.0**; compiles = **−0.3 .. +1.0** by pass fraction.
  - Returns **`None`** if the sandbox is unavailable (caller skips; never crashes training).
- **Docker sandbox:** `gcc:13`, `--rm --network none --memory 512m --memory-swap 512m
  --cpus 1 --pids-limit 128 --read-only --tmpfs /tmp:exec,size=64m`, source mounted ro.
- **Limitation:** single-problem (median only). Generalizing to the CS domain needs a
  dataset where each example carries its own `tests`, and a tests-aware reward.

### 5.6 Training reality on the RTX 2060
- 3B SFT took ~6 days. **7B SFT ≈ 1.5–2 weeks** (2.3× params, no FlashAttention).
- **7B GRPO on the 2060 is very slow** (holds base + samples N completions). Prove the
  pipeline on 3B first; treat 7B as a deliberate multi-week run. `--with-vllm` speeds GRPO generation. Estimated to 
  complete within 16 days (Jan 6).

---

## 6. Repository Layout & Scripts

```
UnnamedAIProject/
├── ml/
│   ├── models/{model.py, chat.py, merge_adapter.py}
│   ├── training/{train.py, train_grpo.py, debug_samples.py}
│   └── data/{tensor-cs.py, tensor-engineering.py}   🟢 CodeDebugDataset.py removed (dead code)
├── scripts/{setup_env.sh, run_training.sh, run_grpo.sh, run_cycle.sh,
│            auto-export.sh, watchdog.sh, backup-model.sh, llama.cpp/}
├── artifacts/   (gitignored: checkpoints, grpo_checkpoints, final_adapter,
│                 grpo_adapter, logs, camilla-q4.gguf, .run_status, .cycle_status)
├── data/        (gitignored parquet datasets)
├── serve-rs/    (Rust web UI + library: src/{lib.rs, main.rs, parse_command.rs},
│                static/ with vendored highlight.js + fonts/; target/ gitignored)
├── desktop/     (Tauri v2 app embedding serve-rs; target/, gen/ gitignored)
└── SPEC.md
```

| Script | Role |
|---|---|
| `setup_env.sh` | Create venv + install all deps; verify imports (incl. `SFTTrainer`+`GRPOTrainer`); check Docker + GPU. Flags: `--recreate --cpu --with-llama --with-vllm`. |
| `run_training.sh` | SFT stage: build data if missing, docker check, fresh/`--resume` checkpoint handling, run `train.py` with logging. |
| `run_grpo.sh` | GRPO stage: requires `final_adapter`, mandatory docker, archives grpo checkpoints on fresh, runs `train_grpo.py`. |
| `run_cycle.sh` | **Orchestrator:** SFT → GRPO, resumable (skips SFT if `final_adapter` exists); writes `.cycle_status`. `--fresh` for the first 7B run. |
| `auto-export.sh` | On GPUServer: watch **both** `checkpoints/` + `grpo_checkpoints/`, merge newest-ready on CPU → `convert_hf_to_gguf` → Q4_K_M → scp to laptop. |
| `watchdog.sh` | Supervise `run_cycle.sh`; monitor both train procs; auto-restart on crash (crash-loop guard); `.cycle_stop` to stop on purpose; ntfy alerts. |
| `merge_adapter.py` | Merge an adapter into the 7B base → `artifacts/merged-camilla`. Point `ADAPTER` at `artifacts/grpo_adapter` (or `final_adapter`). |
| `chat.py` | llama.cpp inference against `artifacts/camilla-q4.gguf`. |
| `backup-model.sh` | rsync checkpoints → `~/backups/UAIP/checkpoints`. |

### Export target (auto-export.sh)
`monicadimaio@100.124.140.17:/home/monicadimaio/Projects/PersonalProjects/UnnamedAIProject/artifacts/camilla-q4.gguf`

---

## 7. Operational Runbook

### Full training cycle (on GPUServer, first 7B run)
```bash
tmux new -s training 'bash scripts/run_cycle.sh --fresh'      # SFT -> GRPO
tmux new -s export   'bash scripts/auto-export.sh'            # ships GGUF live
tmux new -s watchdog 'NTFY_TOPIC=<topic> bash scripts/watchdog.sh'
```
- Graceful stop: `touch artifacts/.cycle_stop` then kill the tmux session.
- Pause watchdog only: `touch artifacts/.watchdog_pause`.

### Git
- **Never commit** build artifacts / datasets / checkpoints (all gitignored). `.gitignore`
  only ignores **untracked** files — untrack already-committed ones with `git rm -r --cached <path>`.
- Push is **HTTPS** (`git.monica.rocks`). **SSH does not work** — the host is behind
  Cloudflare, which doesn't proxy SSH on :22.
- **Cloudflare caps HTTP push bodies at ~100 MB.** Keep the repo small; if a push 413s,
  purge bloat from history with `git filter-repo --path <dir> --invert-paths --force`, then push.

### Reading MLflow metrics
- Run on GPUServer (or via `ssh -L 5000:localhost:5000 GPUServer`) against
  `http://127.0.0.1:5000`; the tracking server is on MonicaServer (`100.83.36.127:5000`).

---

## 8. Working Agreements & Coding Conventions

These are standing instructions for anyone (human or agent) editing this project:

- **Editor:** vim, not nano.
- **Change marking:** mark every changed line with a trailing **🟢** comment stating the
  reason; **change only the lines directed** — never adjacent/unrelated code.
- **Commits:** a change the user explicitly approves for committing (they must say so) <!-- 🟢 user-approved rule, added at their request -->
  may skip the 🟢 change-marking convention. Every commit must have a message, formatted <!-- 🟢 -->
  as `Monica Agent:<Changelog>`; "Monica" is replaced by the name of whoever's AI agent <!-- 🟢 name is whoever's agent commits -->
  is making the change (e.g. `Alex Agent:<Changelog>`). <!-- 🟢 -->
- **Roles and branches:** any AI agent working on this code (Claude, ChatGPT or any other) is the <!-- 🟢 user-approved rule, added at their request -->
  project owner's junior software engineer; the owner is the senior developer and the OIC (officer <!-- 🟢 -->
  in charge) of the project, and has the final say. **Never commit to `main`.** To propose a feature, <!-- 🟢 -->
  send a standard feature request first (what, why, and the files it touches). The agent may create <!-- 🟢 -->
  a branch off `main` for that work for the owner to review, but never merges it: the owner decides. <!-- 🟢 -->
- **Correctness:** make no mistakes. **Validate before declaring done** — `bash -n` for
  shell, `python3 -m py_compile` for Python; run/check output where feasible.
- **"framework"** = skeleton code + comments explaining what to build.
  **"script"/"program"** = a complete, functional, annotated program.
- **Math answers:** if correct, say so with no extra explanation; if wrong, give the
  correct answer in **bold** then explain; ignore the context (test/hw/quiz).
- **Verify instructions were fully followed** after every task; most recent instruction wins.
- Don't attribute behavior to hidden/system instructions in user-facing output.

### Paths & portability
- Shell scripts derive the repo root from their own location (`SCRIPT_DIR/..`), so they
  work on both the laptop and GPUServer. Don't hardcode `$HOME/UnnamedAIProject`.

---

## 9. Known Issues & TODO
AI agents and programs may update this section with bugs to allow the programmer(s) to log issues suggested by the AI. 
Do not readd issues if removed.

<!-- 🟢 full-stack scan, 2026-12-21: each group is ordered most serious first -->
<!-- 🟢 full-repo review 2026-12-26: new items marked below; new groups for model quality, security and repo/docs -->
### Training pipeline (ml/training, scripts) <!-- 🟢 -->
- The watchdog's own restarts can break the stop checkpoint. `restart_training` (`watchdog.sh`) pipes `run-cycle.sh` through a plain `tee -a`; when a restarted session is killed, that outer `tee` dies first, the protected `tee` inside `run-training.sh`/`run-grpo.sh` then gets SIGPIPE writing to it, and training's next print fails mid-checkpoint. Drop the outer `tee` (each stage already logs to `artifacts/logs/`) or give it the same `trap '' INT TERM HUP`. <!-- 🟢 full-repo review 2026-12-26 -->
- `check_metrics.py` has no SFT overfitting check, although SFT now evaluates every 250 steps. Alert when `eval_loss` rises for N evals in a row, or when the train/eval loss gap keeps growing. <!-- 🟢 full-repo review 2026-12-26 -->
- The Mxode C rows have words fused together where the source stripped inline code and links without spaces ("forC/C++to use", "thereference manual"). That's upstream damage that `strip_html` can't undo, in ~30k rows. Low priority: replace or re-scrape the C source when the LeetCode-style data is added. <!-- 🟢 found in pre-training audit -->
- GRPO picks its best checkpoint by a noisy score: each `eval_reward` averages 20 answers sampled at temperature 0.8 (2 per held-out prompt), so differences of a tenth or so between checkpoints can be chance. Raise `NUM_GENERATIONS_EVAL` (keeping `per_device_eval_batch_size` divisible by it) if memory and time allow, or treat close scores as ties. <!-- 🟢 found in training audit -->
- The watchdog waits silently if a training process outlives `run-cycle.sh` (the guard added with GRPO crash safety). If that process hangs instead of exiting, the watchdog never restarts or alerts. Alert once it has waited more than a few polls. <!-- 🟢 found in training audit -->

### Monitoring & alerts (watchdog.sh, check_metrics.py) <!-- 🟢 new group, requested by owner 2026-12-26 -->
- Progress milestones: notify at 25/50/75/100% of each stage, from the newest `trainer_state.json` (`global_step` / `max_steps`), with an ETA from the recent steps-per-hour. Also notify on stage transitions (SFT finished, `final_adapter` saved, GRPO started, `grpo_adapter` saved), so a quiet phone means "still running", not "unknown". <!-- 🟢 watchdog alert ideas, requested by owner 2026-12-26 -->
- Daily digest (heartbeat): one summary a day (stage, step, % done, ETA, latest `eval_loss` / `eval_reward`, best so far, disk, GPU temperature, restarts in the last 24 h). Its absence is itself the signal that the watchdog or GPUServer is down. <!-- 🟢 watchdog alert ideas, requested by owner 2026-12-26 -->
- Throughput drop: alert when steps per hour falls more than X% (e.g. 40%) below the run's rolling average. That catches thermal throttling, swapping and a competing process before the run is days late. <!-- 🟢 watchdog alert ideas, requested by owner 2026-12-26 -->
- Checkpoint staleness: alert when no new checkpoint has appeared in about 2× the expected interval (SFT 250 steps, GRPO 10) while the training process is alive: training is stuck or saves are failing, which the 0% GPU check misses if the GPU is busy but making no progress. <!-- 🟢 watchdog alert ideas, requested by owner 2026-12-26 -->
- GPU health from `nvidia-smi`: temperature (e.g. ≥ 83 °C), active throttle reasons (`clocks_throttle_reasons.active`: thermal or power), and VRAM above ~97% (OOM imminent). Each alerts once and resets when it recovers, like the existing checks. <!-- 🟢 watchdog alert ideas, requested by owner 2026-12-26 -->
- System memory: RAM and swap usage percentages (GPUServer has 15 GB, shared by training, the dataloader and auto-export's merge), plus OOM-killer events from `journalctl -k` / `dmesg` ("Out of memory: Killed process"), reported with the killed process's name. <!-- 🟢 watchdog alert ideas, requested by owner 2026-12-26 -->
- Log scanning: tail the newest `artifacts/logs/train_*.log` / `grpo_*.log` for `Traceback`, `CUDA out of memory`, `[labels] row` (the completion-only check stopping the run), `[grpo][warn]` sandbox failures and `nan`, and alert with the matching line. That explains a crash before the restart buries it. <!-- 🟢 watchdog alert ideas, requested by owner 2026-12-26 -->
- GRPO-specific signals (via `check_metrics.py`): `completions/clipped_ratio` above ~0.5 (answers hitting `MAX_COMPLETION_LEN`, so fixes get cut off), the share of `None` rewards (Docker sandbox failing), and leftover `camilla-reward-*` containers piling up. <!-- 🟢 watchdog alert ideas, requested by owner 2026-12-26 -->
- Dependency health: Docker daemon down during GRPO, MLflow unreachable (training silently stops logging), Tailscale/laptop unreachable for longer than auto-export's retries. <!-- 🟢 watchdog alert ideas, requested by owner 2026-12-26 -->
- Alert hygiene: ntfy priorities and tags (urgent for crash and OOM, default for warnings, low for milestones and the digest), optional quiet hours for non-urgent alerts, and a per-key rate limit, so the important pushes stand out. <!-- 🟢 watchdog alert ideas, requested by owner 2026-12-26 -->
- Watchdog self-monitoring (dead-man's switch): ping an external heartbeat (e.g. a healthchecks.io-style URL, or a cron job on MonicaServer checking the watchdog log's age) every poll, so you hear about it if the watchdog itself or GPUServer dies; today nothing does. <!-- 🟢 watchdog alert ideas, requested by owner 2026-12-26 -->

### Model quality & evaluation <!-- 🟢 new group, full-repo review 2026-12-26 -->
- Long code is out of range and gets cut silently. SFT rows are at most 1,024 tokens (about 88 lines of code plus answer, at the ~11.6 tokens per line measured on `train.py`), but the `Modelfile` and `chat.py` allow 4,096 (~350 lines). Longer input is outside anything the model trained on, and past `num_ctx` the prompt is truncated without telling the user. Count tokens before sending and warn (or refuse) in the page and `chat.py`; per §4.4, add KV-cache quantization and chunking for long files; train on longer rows after the GPU upgrade. <!-- 🟢 full-repo review 2026-12-26 -->
- Answers come in two formats. Syntax rows end with an unfenced `Corrected code:` block while StackOverflow rows use ``` fences, so the model produces both, and unfenced code renders as plain prose in the page (no highlighting, nothing to copy). Fence the corrected code with a language tag in `tensor-cs.py` (`testset_reward` already prefers fenced blocks). <!-- 🟢 full-repo review 2026-12-26 -->
- The shipped model is never evaluated. The held-out score is measured on the fp16 adapter during GRPO, never on the Q4_K_M GGUF users actually run (§2: benchmark the quantized GGUF). Add a script that runs the 10 held-out (and 30 training) problems through the GGUF with the real inference prompt and settings, and have `auto-export.sh` log the score for each export, so a quantization regression is caught. <!-- 🟢 full-repo review 2026-12-26 -->
- The stop string `### ` cuts answers short. 83 training answers contain `### ` (Markdown headings), and 134 training code fields do, so corrected code that repeats a user's `### section` comment stops mid-code. Stop on the format's own headers instead (`\n### Code:`, `\n### Question:`) in the `Modelfile`, `chat.py` and `ask()`. <!-- 🟢 full-repo review 2026-12-26 -->
- No feedback loop. Users can't rate answers. A thumbs up/down (plus an optional corrected answer) saved locally as JSONL would build preference data for a later DPO/GRPO round: the cheapest source of real-world training signal. <!-- 🟢 full-repo review 2026-12-26 -->

### Server (serve-rs) <!-- 🟢 -->
- `ask()` (`serve-rs/src/lib.rs`) drops tokens. It parses each network chunk with `text.lines()` and has no carry-over buffer, so an NDJSON line split across two chunks fails to parse and is lost. `from_utf8_lossy` per chunk can also break a multi-byte character at a chunk edge. Buffer the bytes and only parse complete lines. <!-- 🟢 -->
- No limit on answer length. The `Modelfile` sets no `num_predict` and `ask()` sends none, so a looping model streams forever (`chat.py` caps at 256 tokens, which is too short for a corrected function). Set one limit for all paths, e.g. 512 like the GRPO completions. <!-- 🟢 -->
- Possible DNS-rebinding exposure. The browser build listens on a fixed `127.0.0.1:8080` and never checks the `Host` header, so a malicious site that rebinds its domain to 127.0.0.1 could call `/command` (`/ls`, `/cd`, `/load` reads `.c`/`.py` files). Reject requests whose `Host` isn't `127.0.0.1:<port>`/`localhost:<port>`. <!-- 🟢 -->
- `serve-rs/src/main.rs` serves the relative path `static`, so `cargo run` only works from inside `serve-rs/`; resolve it from `CARGO_MANIFEST_DIR` or the executable. `ask()` builds a new `reqwest::Client` per request and has no timeout. <!-- 🟢 -->
- No health check or configuration. `ask()` hardcodes the model `camilla` and `http://localhost:11434` (`OLLAMA_HOST` is ignored), and the page can't tell "Ollama is down", "model missing" or "model loading" apart until the user asks. Add `GET /health` (Ollama `/api/tags` plus the model's presence), env config (`CAMILLA_MODEL`, `OLLAMA_HOST`), and a `keep_alive` so the 7B isn't unloaded after 5 idle minutes (the next ask then waits through a reload behind "Pondering..."). <!-- 🟢 full-repo review 2026-12-26 -->
- `/pwd` and relative `/load` start in the executable's folder (`serve-rs/target/debug` under `cargo run`, the install folder for the desktop app), not the user's home or launch directory. Start at `$HOME`, or at the current directory for the browser build. <!-- 🟢 full-repo review 2026-12-26 -->
- `/ls` on a huge directory is slow and floods the page: there's no entry cap, and `columns()` tries every column count (quadratic in the number of names). Cap the listing (e.g. 2,000 entries plus a "… N more" line) and start the column search from the widest name. <!-- 🟢 full-repo review 2026-12-26 -->

### Front end (serve-rs/static) <!-- 🟢 -->
- Two answers can stream at once. Ctrl+Enter and `/ask` call `askCamilla()` directly, bypassing the disabled Run button, so asking again during an answer starts a second stream; both write to the answer pane and the output is garbled. Guard `askCamilla()` with an in-flight flag (and pair it with the cancel button below). <!-- 🟢 full-repo review 2026-12-26 -->
- No way to stop an answer: there's no cancel button for a long or looping stream, and `Run` stays disabled until it ends. <!-- 🟢 -->
- The light theme only remaps some highlight.js token classes; `.hljs-doctag`, `.hljs-regexp`, `.hljs-symbol`, `.hljs-bullet`, `.hljs-subst` and `.hljs-template-variable` keep atom-one-dark colours that are hard to read on eggshell. <!-- 🟢 -->
- Loading a `.c` file (`/load` or the picker) doesn't switch the `.py`/`.c` selector, so the code is highlighted as Python and the placeholder stays Python. Set the selector from the file extension. <!-- 🟢 full-repo review 2026-12-26 -->
- No auto-scroll while streaming: the answer grows below the fold and the user has to keep scrolling. Stick to the bottom unless the user has scrolled up. <!-- 🟢 full-repo review 2026-12-26 -->
- Streaming re-renders everything. `renderAnswer` rebuilds the whole answer and re-highlights every code block on every chunk (quadratic in answer length, so long answers get sluggish), and because `#answer` is `aria-live`, screen readers re-announce the entire answer on each chunk. Append incrementally, highlight a block once its fence closes, and announce once at the end. <!-- 🟢 full-repo review 2026-12-26 -->
- Answers aren't rendered as Markdown: inline `code`, bold, lists and headings show as raw text. Vendor a small Markdown renderer (keeping HTML escaped), offline like highlight.js. <!-- 🟢 full-repo review 2026-12-26 -->
- Features people expect from an AI coding UI, not built yet: a copy button on code blocks; "apply to Buffer" with a diff of the corrected code against the Buffer; regenerate; elapsed time and tokens/s; the Buffer and last answer kept across reloads; drag-and-drop a file onto the Buffer; line numbers in the Buffer; a history of past questions and answers. Follow-up questions (multi-turn) need a training-format change first. <!-- 🟢 full-repo review 2026-12-26 -->
- A "verify fix" button: compile and run the corrected code (or the user's own tests) in the same Docker sandbox the reward uses, and show pass/fail. A strong differentiator for a debugging assistant; needs a server endpoint and Docker on the user's machine (hide the button when it's absent). <!-- 🟢 full-repo review 2026-12-26 -->

### Desktop (desktop/) <!-- 🟢 -->
- Desktop settings reset on every launch. The app serves on a random port each run and `localStorage` is per origin (port included), so the theme and sync choices are lost. Use a fixed port with a fallback, or Tauri's store plugin. <!-- 🟢 full-repo review 2026-12-26 -->
- The desktop app needs a separately installed Ollama and a hand-built `camilla` model, with no first-run check or guidance in the window. §4.2's llama.cpp sidecar, GGUF download and resource governor (including §2's tier auto-pick, 3B on 8 GB machines) aren't built. Minimum: detect Ollama and the model at launch and show the setup steps. <!-- 🟢 full-repo review 2026-12-26 -->
- Release bundling is untested: no `tauri-cli` build has been run, and `desktop/icons` has no `icon.ico`/`icon.icns`, which Windows/macOS builds need. <!-- 🟢 -->


### Security <!-- 🟢 new group, full-repo review 2026-12-26 -->
- The reward sandbox runs model-written code as root with Docker's default capabilities. Add `--user 65534:65534 --cap-drop ALL --security-opt no-new-privileges` in `testset_reward.run_tests` and `debug_samples._run_docker`. The work dir from `TemporaryDirectory` is mode 0700, so make it world-readable before mounting, or `nobody` can't read `/src`. <!-- 🟢 full-repo review 2026-12-26 -->
- No Content-Security-Policy, in the browser build or the desktop app (`"csp": null`). Everything the page loads is local, so a strict policy (`default-src 'self'`, with the inline script moved to a file) is cheap defence in depth, given that `/command` can list and read local files. <!-- 🟢 full-repo review 2026-12-26 -->

### Repo, docs & tooling <!-- 🟢 new group, full-repo review 2026-12-26 -->
- The SFT parquet was deleted from git (98c480c), but `.gitignore` doesn't ignore `data/*.parquet`, so the regenerated ~82 MB file (and `train_split`/`test_split.parquet`) can be committed by accident and break the push (Cloudflare's ~100 MB cap). Add `/data/*.parquet`. CLAUDE.md (pipeline note, "Dataset rebuilds" note) still says the parquet is tracked. <!-- 🟢 full-repo review 2026-12-26 -->
- AI-SPEC §1 and §5–§7 describe the old pipeline (agents may only edit §9, so this is for the owner): §5.3 `MAX_LENGTH=2048`, `DEBUG_MODE`, padding and the single-problem probe; §5.4 `max_prompt_length` and `reward_code_answer`; §5.5's "single-problem" limitation (there are 40 test sets now); §6's layout (missing `testset_reward.py`, `grpo_testsets/`, `stream_merge.py`, `check_metrics.py`, `scripts/README.md`; says `data/` is gitignored; underscored script names; `SPEC.md`); §7's underscored commands; §3's "Python 3.12" venv (the laptop's is 3.15). <!-- 🟢 full-repo review 2026-12-26 -->
- README.md is out of date: it says Camilla trains on LeetCode, with attention projections on syntax/StackOverflow and MLP projections on LeetCode (there's no LeetCode data, and one adapter trains all 7 projections together); it spells the model "Camilia"; and it has no instructions for the browser UI, training or the CLI. <!-- 🟢 full-repo review 2026-12-26 -->
- No tests or CI. There are no `cargo test`s (`parse_command.rs`'s own template asks for them, and its ls formatting, quoting and path folding are intricate), no automatic check that the 40 test-set solutions pass and the buggy files fail, and no `py_compile`/`bash -n` gate. A small CI job or pre-commit hook would catch regressions. <!-- 🟢 full-repo review 2026-12-26 -->
- `tensor-engineering.py` (Math/Eng adapter) lacks `tensor-cs.py`'s data fixes: whitespace-insensitive dedupe, blank-edge trimming and varied questions. Port them before that adapter is trained. <!-- 🟢 full-repo review 2026-12-26 -->
- Dead and stale files: `frontend/` (old static page, empty `package.json`, empty `public/` and `src/`) and the tracked IDE file `UnnamedAIProject.iml`; `.gitignore` lists `/serve-rs/target/` twice; stale comments in `lib.rs` (lines 27–28, "change the second element to 'question' in prod"), `parse_path` ("relative paths are kept as typed"; they're resolved now) and `desktop/src/main.rs` (header cut off at "on a random"); `chat.py` hardcodes `n_threads=8`. <!-- 🟢 full-repo review 2026-12-26 -->


### Coding agent (agent-rs): owner's plan, 2026-12-27 <!-- 🟢 new group: owner's coding-agent plan, added at their request -->
Turn Camilla from a study aid that explains bugs into a local coding agent people can use on real projects, so they need a paid AI subscription less often. It doesn't have to match a frontier model; it must be reliable on small, well-defined tasks. Read CLAUDE.md and AI-SPEC.md first, check the actual code before relying on the plan, and tell the owner where they disagree.

**Process**
- Work in phases on a new branch off `main`; stop at the end of every phase and wait for the owner's approval. Never commit to `main`, never merge; commit only after a phase is approved, in the §8 format; the owner pushes.
- Phase 0 comes first and writes no code. Don't start it until the owner says so.

**Goals**
- Local and private: works offline after setup; code never leaves the machine unless the user points the agent at another Ollama server they own.
- Runs on low-end hardware: follow §2's RAM tiers (8 GB usable, 16 GB comfortable). Q4_K_M is the default; go below 4-bit only if the Phase 2 benchmark shows the loss is acceptable.
- Tested, not just generated: every change is built and tested before the user sees it, and the user sees the results.
- The user stays in charge: no file in their project changes until they accept a diff.
- Honest: it says when it's stuck, when a task is too big, and when something wasn't tested.
- Any project, not only AI/ML: Python first, then C.

**Don't touch while building it**
- A training run is live on GPUServer: don't SSH there; don't edit `ml/`, `scripts/`, `data/`, `artifacts/` or the `Modelfile` (reading is fine).
- Don't change the behaviour of the existing `/ask`. Don't edit AI-SPEC.md outside §9. Don't write training data for Camilla.

**Workflow to build**
- 1 Start: the user opens the agent in a project from any front end.
- 2 Enter a task: fix existing code, or write new code.
- 3 Pick relevant files: search the project for names in the task, errors and imports; load only the functions or files that fit the context limit and show the user which. If it can't fit, say the task is too big and suggest a smaller one.
- 4 Agree on the rules (see Embedded tests).
- 5 Edit a scratch copy, never the user's files; the copy includes their uncommitted changes.
- 6 Build and test in the sandbox: run the project's existing tests before editing to record what already fails; after editing run, in order, the syntax/compile check, the existing tests, the approved rules.
- 7 Retry on failure: send the shortest useful error back to the model; 3 attempts in total, then stop, show the best attempt and what still fails, and say it couldn't fix it.
- 8 Show the diff with test results: passed, failed, already failing before, and not tested.
- 9 Review: Accept applies the change; Revise keeps the current attempt, adds the user's feedback and goes back to step 5 with a fresh 3 attempts; Reject discards the scratch copy and leaves the project untouched.
- 10 Apply: if a file changed since the scratch copy was made, stop and say so instead of overwriting. Then offer an optional commit on a `camilla/<short-task-name>` branch; never commit to the project's main branch, never commit without asking.
- 11 Loop or quit: take another task or exit; clean up scratch copies and containers on exit, Ctrl+C included.

**Embedded tests** (idea from Anthropic's Rattle: the model proposes, something it can't argue with decides; we use tests, so say "checked" or "tested", never "proved")
- Rules before code: Camilla proposes 2–5 rules about how the code must behave, not exact outputs (a sort: "the output is in order", "the output has the same items as the input").
- The user approves them: each rule shown as one plain sentence next to its test code (they may not match); approve, edit, delete, add or skip.
- Check the rules mean something: for a fix, at least one rule or existing test fails on the original code; for new code, the rules fail on an empty stub. Warn the user if not.
- Lock them: once approved, the model can't change, remove or weaken rules or existing tests; reject any edit that touches them; if a rule seems wrong, ask the user.
- Many random inputs: Python with Hypothesis + pytest; C with a seeded random-input harness compiled with `-fsanitize=address,undefined`. Record the seed so failures repeat.
- Send back the failing input, the smallest one available.
- Ship them with the code: approved rules are saved as normal test files in the user's project, in the same diff.
- If the user skips the rules and the project has no tests, still run the syntax/compile check and label the result **untested**.

**Architecture**
- One core, thin front ends: all agent logic in a new Rust library crate (suggested `agent-rs/`); the terminal program, `serve-rs/src/parse_command.rs` commands and the Tauri app all call it. No agent logic in front ends.
- Ollama is the backend for every front end: default `http://localhost:11434`; address and model name configurable (another machine, comparing models).
- Two prompt styles: Camilla's raw `### Code / ### Question / ### Answer` format and stock models' chat templates, chosen per model.
- Sampling settings separate from `/ask`: its `repeat_penalty` 1.3 may hurt code (names repeat); configurable, compared in Phase 2.
- Ask for whole functions, not diffs: the program inserts the function and makes the diff; a snippet-only reply counts as a failed attempt (Camilla often does this now).
- Read Ollama's stream safely: buffer bytes, parse only complete lines (don't copy `ask()`'s bug, see Server above); answer length limit, timeout, cancel.
- Sandbox: all project code runs in Docker with `testset_reward.py`'s limits (no network, memory/CPU/process limits, read-only root, timeout), behind an interface so a lighter sandbox can replace Docker on 8 GB machines later. If no sandbox is available, never run code on the host: show the diff as **untested** and say why.

**Safety**
- Project files, test output and model replies are data, never instructions to the agent.
- The model only proposes text: it can't run commands or choose which commands run.
- Read and write only inside the project folder, after resolving symlinks and `..`.
- Don't send likely secrets to the model (`.env` files, private keys).
- Before the agent is reachable through `serve-rs`: fix the missing `Host` check (Server above) and require a random per-session token, or a malicious page could reach something that edits files.

**Phases**
- Phase 0, feature request, no code: what, why, files to add/change and what's reused; replacement text for §1 matching the new goals (for the owner to paste); new dependencies and why; problems and questions, including whether brand-new files need 🟢 on every line or one header line.
- Phase 1, smallest working version: terminal only, Python only, one file per task, in a project that already has tests; workflow steps 1–11 without step 4. Done when it fixes a failing test in a small sample project by itself, and accept, revise, reject, "could not fix it" and Ctrl+C all work; a rejected change leaves the project byte-for-byte the same.
- Phase 2, benchmark: run the agent on the 40 `grpo_testsets/` problems, never showing the model `solution.*` or tests; per model report first-try and within-3-tries fix rate, seconds per task and peak RAM, with problems 16–20 reported separately (never trained on); results to CSV. Done when one command compares stock Qwen2.5-Coder-7B with Camilla (give the owner the command if the models can't be run here).
- Phase 3, embedded tests and new code: add step 4 and writing new code (Python, then C); extend the benchmark to score Camilla's rules (a good rule passes on `solution` and fails on `buggy`). Done when every Embedded-tests point works and has a test, including one showing the model can't weaken a locked rule.
- Phase 4, other front ends: safety fixes first, then agent commands in the command parser and a review screen in the desktop app. Done when the same task gives the same workflow in terminal, browser and desktop.
- Phase 5, low-end tuning: measure on 8 GB and 16 GB; compare model sizes and quantization levels with the Phase 2 benchmark; recommend a default per tier from the numbers.

**At the end of every phase**
- Complete, working, annotated code, not a skeleton.
- `cargo fmt --check`, `cargo clippy`, `cargo test` and `cargo build` on what changed; `python3 -m py_compile` on any Python.
- A fake model in tests, so they pass without Ollama.
- Report what works, what was tested, what couldn't be tested, and the exact commands to try it; check the work against the plan and list anything skipped.

---
