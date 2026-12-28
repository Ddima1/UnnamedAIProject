# scripts/

Shell scripts that set up, run, supervise and export Camilla's training, plus the
metrics checker the watchdog calls. Every script finds the repo root from its own
location, so they work from any directory on GPUServer and on the laptop.

## Making them runnable

Shell scripts aren't compiled. `chmod +x` marks a file as executable, so you can run it
as `./script.sh` instead of `bash script.sh`. Do it once per clone:

```bash
chmod +x scripts/*.sh scripts/*.py
```

Then run any script by its path, from the repo root or from inside `scripts/`:

```bash
./scripts/run-cycle.sh          # from the repo root
cd scripts && ./run-cycle.sh    # or from inside scripts/
```

`bash scripts/<name>.sh` still works without `chmod`. To check a script's syntax
without running it: `bash -n scripts/<name>.sh` (for the Python checker,
`python3 -m py_compile scripts/check_metrics.py`).

Git records the executable bit, so committing after `chmod +x` saves it for every
clone (`git diff` shows it as `old mode 100644` / `new mode 100755`).

## Overview

| Script | Runs on | What it does |
|---|---|---|
| `setup_env.sh` | both | Builds or verifies `venv/` and checks Docker and the GPU |
| `run-cycle.sh` | GPUServer | Full training cycle: SFT, then GRPO. What the watchdog launches |
| `run-training.sh` | GPUServer | Stage 1: builds the dataset if needed, then runs SFT (`ml/training/train.py`) |
| `run-grpo.sh` | GPUServer | Stage 2: GRPO on top of the SFT adapter (`ml/training/train_grpo.py`) |
| `watchdog.sh` | GPUServer | Supervises the cycle: restarts after a crash, sends alerts |
| `check_metrics.py` | GPUServer | Checks the newest checkpoint's metrics; called by the watchdog |
| `auto-export.sh` | GPUServer | Turns each new checkpoint, and each stage's finished adapter, into a Q4 GGUF and copies it to the laptop |
| `backup-model.sh` | GPUServer | Copies the checkpoints and finished adapters to `~/backups/UAIP/` |
| `run-camilla.sh` | laptop | Interactive CLI chat with `artifacts/camilla-q4.gguf` |
| `heartbeat-check.sh` | MonicaServer (cron) | Alerts when the watchdog's heartbeat stops, i.e. the watchdog or GPUServer died |
| `eval_gguf.py` | both | Scores a GGUF (or an Ollama model) on the 40 GRPO test sets; optional step of `auto-export.sh` |
| `check-all.sh` | both | Checks every script and Python file parses, runs `cargo test`, and checks the 40 GRPO test sets |

On GPUServer, run each long-running script in its own tmux session, e.g.
`tmux new -s training './scripts/run-cycle.sh --fresh'`.

## setup_env.sh

```bash
./scripts/setup_env.sh [--recreate] [--cpu] [--with-llama]
source scripts/setup_env.sh [flags]   # same, and also activates the venv in this shell
```

Running it as `./setup_env.sh` can't activate the venv in your shell (a script runs in
a child process); use `source` for that.

| Flag | Effect |
|---|---|
| `--recreate` | Delete `venv/` and build it from scratch |
| `--cpu` | Install the CPU-only torch wheel (dev machines without a GPU; training needs a GPU) |
| `--with-llama` | Also build `llama-cpp-python`, needed by `chat.py` / `run-camilla.sh` |

| Env var | Default | Effect |
|---|---|---|
| `PROJECT_ROOT` | the repo this script is in | Repo to set up |
| `VENV_DIR` | `$PROJECT_ROOT/venv` | Where the venv lives |
| `TORCH_INDEX_URL` | (pip default) | Pin a torch build, e.g. `https://download.pytorch.org/whl/cu124` |

## run-cycle.sh

```bash
./scripts/run-cycle.sh            # continue the cycle where it left off (what the watchdog runs)
./scripts/run-cycle.sh --fresh    # start the whole cycle clean
```

| Flag | Effect |
|---|---|
| (none) | Skip SFT if `artifacts/final_adapter` exists, otherwise resume it; then resume GRPO |
| `--fresh` | Run both stages fresh (each archives its old checkpoints first) |

Writes `artifacts/.cycle_status` (`running`, `complete` or `failed`), which the
watchdog reads. Unknown flags are ignored with a warning.

## run-training.sh

```bash
./scripts/run-training.sh            # fresh SFT run (default)
./scripts/run-training.sh --resume   # continue from the latest SFT checkpoint
```

| Flag | Effect |
|---|---|
| `--fresh` (default) | Move existing `artifacts/checkpoints/checkpoint-*` to a timestamped backup folder, then train from scratch |
| `--resume` | Set `AUTO_RESUME=1`, so `train.py` resumes from the latest checkpoint without asking |

Before training it rebuilds `data/debug_explain_pairs_combined.parquet` if the file is
missing or older than `ml/data/tensor-cs.py` or `ml/training/debug_samples.py` (its
`PROMPT_VARIANTS` supply the questions), and pulls the `gcc:13` and
`python:3.12-slim` Docker images (if Docker is down, training still runs, but the
`debug_reward` probe is skipped). Output is logged to `artifacts/logs/train_*.log`.

## run-grpo.sh

```bash
./scripts/run-grpo.sh            # fresh GRPO run (default)
./scripts/run-grpo.sh --resume   # continue from the newest complete GRPO checkpoint
```

| Flag | Effect |
|---|---|
| `--fresh` (default) | Move existing `artifacts/grpo_checkpoints/checkpoint-*` to a timestamped backup folder |
| `--resume` | Set `AUTO_RESUME=1`, so `train_grpo.py` resumes from the newest checkpoint that has a `trainer_state.json` |

Needs `artifacts/final_adapter` (from SFT) and Docker with both images; it refuses to
start without them. Ctrl+C, `kill -TERM` or closing the tmux session saves a
checkpoint at the next step and exits with status 130; `--resume` continues from it.
Output is logged to `artifacts/logs/grpo_*.log`.

## watchdog.sh

```bash
NTFY_TOPIC=my-secret-topic ./scripts/watchdog.sh
```

No flags; everything is set with environment variables:

| Env var | Default | Effect |
|---|---|---|
| `NTFY_TOPIC` | (empty) | ntfy.sh topic for phone alerts; empty = log only |
| `POLL` | `120` | Seconds between checks |
| `GPU_IDLE_POLLS` | `5` | Polls at 0% GPU (training process alive) before a hang alert |
| `DISK_USED_ALERT` | `90` | Alert when the disk is at least this % full |
| `EXPORT_STALE_HRS` | `30` | Alert if `auto-export.sh` hasn't delivered in this many hours |
| `METRICS_CHECK` | `true` | Run `check_metrics.py` every poll (`false` turns it off) |
| `GPU_TEMP_ALERT` | `83` | Alert when the GPU is at least this many °C |
| `VRAM_USED_ALERT` | `98` | Alert when VRAM is at least this % used (PyTorch caches memory, so the 90s are normal) |
| `RAM_USED_ALERT` | `92` | Alert when system RAM is at least this % used |
| `SWAP_USED_ALERT` | `50` | Alert when swap is at least this % used |
| `CKPT_STALE_HRS` | `6` | No-new-checkpoint limit until there are 2 checkpoints to measure the usual interval from (after that: 2× the largest recent gap) |
| `CKPT_STALE_MIN_HRS` | `1` | Never call checkpoints stale sooner than this |
| `ORPHAN_ALERT_POLLS` | `15` | Polls a training process may outlive `run-cycle.sh` before an alert |
| `REWARD_CONTAINER_MAX_AGE` | `300` | Seconds after which a `camilla-reward-*` container counts as leaked (GRPO) |
| `REWARD_CONTAINERS_ALERT` | `3` | Alert when at least this many leaked reward containers are running |
| `DEP_FAIL_POLLS` | `3` | Failed polls in a row before a Docker or MLflow alert |
| `MLFLOW_URL` | `http://100.83.36.127:5000` | MLflow server to check; empty = don't check |
| `LAPTOP_HOST` | `100.124.140.17` | Laptop whose ssh port (auto-export's target) is checked; empty = don't check |
| `LAPTOP_DOWN_HRS` | `12` | Alert when the laptop has been unreachable this long |
| `DIGEST_HOUR` | `9` | Local hour (0–23) of the daily summary; empty = no digest |
| `THROUGHPUT_DROP_PCT` | `40` | Alert when the newest checkpoint interval is this % slower than the earlier ones |
| `THROUGHPUT_MIN_INTERVALS` | `3` | Checkpoint intervals (since the training process started) needed before judging throughput |
| `QUIET_HOURS` | (empty) | e.g. `23-7`: in these hours only urgent and high alerts are pushed (all are logged) |
| `RATE_LIMIT_SECS` | `1800` | The same alert is pushed at most once per this many seconds (urgent ones always) |
| `HEARTBEAT_SSH` | (empty) | `user@host` (e.g. MonicaServer) to write a status line to every poll, for `heartbeat-check.sh`; needs key-based ssh |
| `HEARTBEAT_FILE` | `.uaip_watchdog_heartbeat` | That file, relative to the remote home |
| `HEARTBEAT_URL` | (empty) | Also or instead: a URL fetched every poll (healthchecks.io-style dead-man's switch) |
| `AUTO_RESTART` | `true` | Relaunch `run-cycle.sh` when the cycle dies |
| `MAX_RESTARTS` | `3` | ...at most this many times... |
| `RESTART_WINDOW` | `3600` | ...within this many seconds, then give up (crash-loop guard) |
| `SESSION` | `training` | tmux session the cycle runs in |
| `PROJECT` | the repo this script is in | Repo to supervise |
| `VENV` | `$PROJECT/venv` | venv to use |

What it alerts on, beyond restarts: each stage starting, 25/50/75% progress with steps/hour
and an ETA, each finished adapter being saved, a throughput drop, GPU at 0% (hang), no new checkpoint, GPU temperature,
throttling and VRAM, RAM, swap and kernel OOM kills, disk, stale laptop exports, Docker and
leaked reward containers (GRPO), MLflow and the laptop being unreachable, new tracebacks,
CUDA OOMs, label-check stops, `[grpo][warn]` lines and NaN losses in the newest logs, and
`check_metrics.py`'s checks; plus a daily digest. Each push carries an ntfy priority: urgent
(crash, OOM kill), high, default or low (status, recoveries, the digest).

OOM-kill detection reads the kernel log, which on Ubuntu needs your user in the `adm` or
`systemd-journal` group (`sudo usermod -aG adm $USER`, then log in again). Without it that
check is skipped silently.

Control files in `artifacts/`:

- `touch artifacts/.cycle_stop`, then close the training tmux session: stop on purpose,
  no restart (delete the file before the next run).
- `touch artifacts/.watchdog_pause`: pause the watchdog without stopping training
  (delete it to resume).

## check_metrics.py

```bash
./scripts/check_metrics.py [--project REPO_ROOT]
```

Reads the newest checkpoint's `trainer_state.json` (SFT or GRPO) and prints two lines:
the failed check names (or `ok` / `nodata`), then a summary. Exit status: 0 healthy,
1 a check failed, 2 no data yet.

| Option / env var | Default | Effect |
|---|---|---|
| `--project` | the repo this script is in | Repo whose `artifacts/` to read |
| `METRIC_WINDOW` | `20` | Logged entries per window for the loss and signal checks |
| `LOSS_RISE_PCT` | `25` | SFT: alert when the windowed mean loss rises by this % |
| `ZERO_STD_FRAC` | `0.9` | GRPO: alert when more than this fraction of groups have identical rewards |
| `BELOW_BASELINE_EVALS` | `3` | GRPO: evals in a row below the SFT baseline before alerting (also used by `memorising`) |
| `MEMO_GAP` | `0.5` | GRPO: train reward minus held-out reward that counts as memorising |
| `PLATEAU_EVALS` | `5` | GRPO: evals without a new best held-out score before alerting |

## auto-export.sh

```bash
./scripts/auto-export.sh
```

No flags. Every 5 minutes it looks for the newest complete model: a checkpoint of either
stage, or a finished `final_adapter` / `grpo_adapter`. During a stage that's the latest
checkpoint; when the stage ends it's the finished adapter, which for GRPO is the checkpoint
that scored best on the held-out problems, not necessarily the last one. It merges it into the base model (`ml/models/stream_merge.py`), converts it to a Q4_K_M
GGUF with llama.cpp (expects a build in `scripts/llama.cpp`), and copies it to the
laptop over scp (key-based SSH; retries every 30 minutes while the laptop is offline).
The laptop's user, IP and target folder are set at the top of the script.

| Env var | Default | Effect |
|---|---|---|
| `EVAL_GGUF` | `0` | `1` = after each delivery, score the GGUF with `eval_gguf.py` (CPU, low priority, ~5 GB RAM, can take an hour; no export happens meanwhile) |
| `EVAL_SPLIT` | `all` | `all`, `train`, or `heldout` (the 10 never-trained problems, about 4x faster) |
| `EVAL_THREADS` | `4` | CPU threads for the evaluation |

## backup-model.sh

```bash
./scripts/backup-model.sh
```

No flags. `rsync`s whichever of `artifacts/checkpoints`, `grpo_checkpoints`, `final_adapter` and
`grpo_adapter` exist to `~/backups/UAIP/<name>/`. Exits 1 if none exist.

## run-camilla.sh

```bash
./scripts/run-camilla.sh
```

No flags. Activates the venv and starts `ml/models/chat.py` on
`artifacts/camilla-q4.gguf`. Needs `setup_env.sh --with-llama` first.

## check-all.sh

```bash
./scripts/check-all.sh [--desktop] [--no-cargo] [--no-testsets]
```

Runs every check in one go and exits 1 if any failed (each step prints `OK`, `FAIL` or `SKIP`):

1. `bash -n` on every tracked `*.sh` file.
2. Every tracked `*.py` file compiles (syntax only; no `__pycache__` written). The test sets'
   `buggy.py` files are left out, because some have planted syntax errors on purpose.
3. `cargo test` in `serve-rs/`.
4. Each of the 40 GRPO test sets: the solution passes every test and the buggy file fails at
   least one (a buggy file that passes would let GRPO reward an unchanged answer). Runs on the
   host with `gcc` and `python3`; about a minute.

| Flag | Effect |
|---|---|
| `--desktop` | Also `cargo check` the Tauri app in `desktop/` (needs its system libraries) |
| `--no-cargo` | Skip the Rust step (e.g. on GPUServer, which has no cargo) |
| `--no-testsets` | Skip the test sets, the slowest step |

A step whose tool is missing (`cargo`, `gcc`, `python3`) is reported as `SKIP`, not `FAIL`.

## heartbeat-check.sh

Runs from cron on another machine (MonicaServer), not on GPUServer: it reports what the watchdog
can't, namely the watchdog or GPUServer itself dying. With `HEARTBEAT_SSH` set, the watchdog
writes a status line to a file there every poll; this script reads it.

| Last heartbeat | Push |
|---|---|
| Not updated for `STALE_MIN` minutes, not an exit | urgent: watchdog, GPUServer or the network is down |
| `EXIT signal TERM` | high: killed, or GPUServer shut down or rebooted |
| `EXIT signal INT` / `HUP` | low: stopped by hand (Ctrl+C, tmux session closed) |
| Other `EXIT` (cycle complete, stopped on purpose, crash loop) | none: the watchdog already pushed it |
| Fresh again after a "down" alert | low: heartbeat is back |

Each state is pushed once. Install it once on MonicaServer (from the laptop):

```bash
scp scripts/heartbeat-check.sh MainServer:~/bin/heartbeat-check.sh
ssh MainServer 'chmod +x ~/bin/heartbeat-check.sh && crontab -e'
# add, with your ntfy topic:
*/5 * * * * NTFY_TOPIC=my-secret-topic $HOME/bin/heartbeat-check.sh >> $HOME/heartbeat-check.log 2>&1
```

Then start the watchdog on GPUServer with `HEARTBEAT_SSH=<user>@<MonicaServer>` (GPUServer
needs key-based ssh to it). `./heartbeat-check.sh --status` prints the last heartbeat and its age.

| Env var | Default | Effect |
|---|---|---|
| `NTFY_TOPIC` | (empty) | ntfy.sh topic (the watchdog's); empty = print only |
| `HEARTBEAT_FILE` | `~/.uaip_watchdog_heartbeat` | The file the watchdog writes |
| `STALE_MIN` | `10` | Minutes without an update before it alerts (5 missed polls) |

## eval_gguf.py

```bash
python3 scripts/eval_gguf.py [--gguf PATH] [--split all|train|heldout] [--label TEXT] [--threads N]
python3 scripts/eval_gguf.py --ollama camilla        # through Ollama instead of llama-server
```

Scores the model users actually run, the Q4_K_M GGUF (training only ever measures the fp16
adapter), on the 40 problems in `ml/training/grpo_testsets/`. It uses the prompt from GRPO's
held-out eval and the `Modelfile`'s settings (temperature 0, repeat_penalty 1.3, stop `### `), and
scores each answer with the GRPO reward's sandboxed tests. The model never sees the solutions
or the tests. It prints one line per problem, a summary for the training and held-out
problems, and appends the results to `artifacts/logs/gguf_eval.csv` (one row per run) and
`gguf_eval_details.csv` (one row per problem). Needs Docker with the `gcc:13` and
`python:3.12-slim` images.

By default it starts `scripts/llama.cpp/build/bin/llama-server` on the GGUF, on the CPU (the
training GPU is left alone), and stops it afterwards.

| Flag | Default | Effect |
|---|---|---|
| `--gguf` | `artifacts/camilla-q4.gguf` | GGUF to evaluate |
| `--server-url` | | Use a llama-server that's already running |
| `--ollama MODEL` | | Use an Ollama model (e.g. `camilla` from `ollama create camilla -f Modelfile`) |
| `--ollama-url` | `$OLLAMA_HOST` or `http://localhost:11434` | Ollama address |
| `--split` | `all` | `train` (30), `heldout` (10) or `all` |
| `--limit N` | | Only the first N problems (quick check) |
| `--label` | | Free text for the CSV, e.g. the checkpoint it came from |
| `--threads` / `--gpu-layers` | llama-server's / `0` | CPU threads; layers offloaded to the GPU |
| `--n-predict` / `--repeat-penalty` / `--ctx` | `512` / `1.3` / `4096` | Answer limit and sampling settings |

Exit status: 0 done, 1 the model backend failed, 2 nothing could be scored (no Docker).
