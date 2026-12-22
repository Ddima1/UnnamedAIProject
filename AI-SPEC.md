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
│   └── data/{tensor-cs.py, tensor-engineering.py, CodeDebugDataset.py}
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
### Training pipeline (ml/training, scripts) <!-- 🟢 -->
- A stopped SFT run is treated as finished. On SIGTERM/Ctrl+C, `train.py`'s `GracefulStop` checkpoints, then still saves `artifacts/final_adapter` and exits 0. `run-cycle.sh` then starts GRPO on a half-trained adapter, and every later resume skips SFT forever because `final_adapter` exists. Only write `final_adapter` when `.run_status` would be `complete`, and exit non-zero when stopped. <!-- 🟢 -->
- Completion-only loss may not be applied. `train.py` pre-tokenizes with its own `labels` (prompt masked) and pads every row to `MAX_LENGTH`, but recent TRL `SFTTrainer` collators rebuild `labels` from `input_ids` (+ `completion_mask`), which would train on the prompt and on the pad tokens. Verify on GPUServer with the installed TRL; if so, pass `prompt`/`completion` columns (or a `completion_mask`) and let TRL tokenize and pad dynamically. <!-- 🟢 -->
- `MAX_LENGTH = 1024` truncates instead of filtering. Long rows lose the end of the answer and the EOS token, so the model learns to stop mid-answer, and rows whose prompt alone is over 1024 tokens have every label masked (no signal, possible NaN loss). Drop over-length rows before training. `padding="max_length"` also pads every row to 1024 tokens, which wastes compute; pad per batch instead. <!-- 🟢 -->
- GRPO trains on a single problem. `train_grpo.py` builds its dataset from the 15 `PROMPT_VARIANTS` around one `BAD_CODE` (`findMedianSortedArrays`), so stage 2 can only learn to reproduce that one fix. It needs a set of buggy programs with tests. <!-- 🟢 -->
- `train_grpo.py` has none of the SFT stage's safety: no SIGTERM/checkpoint-on-stop, no `.run_status`, and no `resume_from_checkpoint` (`run-grpo.sh --resume` only skips archiving). A crash or watchdog restart restarts GRPO from scratch. <!-- 🟢 -->
- `GenerationCheck` (`train.py`) generates 512 tokens with `use_cache=False` (set for gradient checkpointing in `model.py`), so each check reruns attention over the whole sequence per token and is very slow on the 2060. Pass `use_cache=True` to `model.generate`. <!-- 🟢 -->
- The reward harness fails correct answers that include a `main()`. `debug_samples.py` appends its own `int main`, so a model answer with a test `main` fails to compile and scores -1.0. Strip or rename the model's `main` before building the harness. <!-- 🟢 -->
- `run-grpo.sh`'s header "KNOWN ISSUE" (bf16 crash, missing `paged_adamw_8bit`) is stale; `train_grpo.py` now picks fp16 on Turing and uses the paged optimizer. <!-- 🟢 -->
- `watchdog.sh`, `auto-export.sh`, `backup-model.sh` and `run-camilia.sh` hardcode `$HOME/UnnamedAIProject` instead of deriving the root from `SCRIPT_DIR` (§8 Paths & portability), so they fail on the laptop. <!-- 🟢 -->
- `run-training.sh` builds `engineering_math_combined.parquet` on every fresh machine even though nothing uses it (two dataset downloads for nothing). <!-- 🟢 -->

### Data (ml/data) <!-- 🟢 -->
- The training prompt and the inference prompt differ. `serve-rs` `ask()` puts a language line (`// This is a program in C` / `# This is a program in Python`) at the top of the code, but `tensor-cs.py` and `train.py` never add one, breaking the prompt-format contract. Add the same line in training (the parquet has a `language` column), or drop it from `ask()`. <!-- 🟢 -->
- The Python rows aren't debugging examples. `tensor-cs.py` uses StackOverflow title + question body as `code` and stamps every row with "What is wrong with this code and why?", so many rows are general Q&A with no code. The C set is not quality-filtered at all (the Python set needs score >= 5). <!-- 🟢 -->
- `strip_html` (`tensor-cs.py`, `tensor-engineering.py`) deletes `<pre>/<code>` tags without keeping line breaks and only decodes `&lt; &gt; &amp;`, so `&quot;`, `&#39;` etc. stay in the training text. Use `html.unescape` and keep code blocks fenced. <!-- 🟢 -->
- `ml/data/CodeDataset.py` (`CodeDebugDataset`) is unused by `train.py`, and its labels don't mask padding. Delete it or make `train.py` use it. <!-- 🟢 -->

### Server (serve-rs) <!-- 🟢 -->
- `ask()` (`serve-rs/src/lib.rs`) drops tokens. It parses each network chunk with `text.lines()` and has no carry-over buffer, so an NDJSON line split across two chunks fails to parse and is lost. `from_utf8_lossy` per chunk can also break a multi-byte character at a chunk edge. Buffer the bytes and only parse complete lines. <!-- 🟢 -->
- No limit on answer length. The `Modelfile` sets no `num_predict` and `ask()` sends none, so a looping model streams forever (`chat.py` caps at 256 tokens, which is too short for a corrected function). Set one limit for all paths, e.g. 512 like the GRPO completions. <!-- 🟢 -->
- Possible DNS-rebinding exposure. The browser build listens on a fixed `127.0.0.1:8080` and never checks the `Host` header, so a malicious site that rebinds its domain to 127.0.0.1 could call `/command` (`/ls`, `/cd`, `/load` reads `.c`/`.py` files). Reject requests whose `Host` isn't `127.0.0.1:<port>`/`localhost:<port>`. <!-- 🟢 -->
- `serve-rs/src/main.rs` serves the relative path `static`, so `cargo run` only works from inside `serve-rs/`; resolve it from `CARGO_MANIFEST_DIR` or the executable. `ask()` builds a new `reqwest::Client` per request and has no timeout. <!-- 🟢 -->

### Front end (serve-rs/static) <!-- 🟢 -->
- No way to stop an answer: there's no cancel button for a long or looping stream, and `Run` stays disabled until it ends. <!-- 🟢 -->
- The light theme only remaps some highlight.js token classes; `.hljs-doctag`, `.hljs-regexp`, `.hljs-symbol`, `.hljs-bullet`, `.hljs-subst` and `.hljs-template-variable` keep atom-one-dark colours that are hard to read on eggshell. <!-- 🟢 -->

### Desktop (desktop/) <!-- 🟢 -->
- Release bundling is untested: no `tauri-cli` build has been run, and `desktop/icons` has no `icon.ico`/`icon.icns`, which Windows/macOS builds need. <!-- 🟢 -->

---
