"""
Prepare debugging examples and train the LoRA language-model adapter.

GPU production mode only. Data splitting, Hugging Face dataset preparation, training, and adapter saving are
performed when the module is executed.
"""

from pathlib import Path
import pandas as pd
import torch
import os
import math
import hashlib
import datetime
import signal
import requests
import sys
from sklearn.model_selection import GroupShuffleSplit
from datasets import Dataset as HFDataset
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer

try:
    import mlflow
except ImportError:
    mlflow = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from model import model, tokenizer # Note: error will be given, can be ignored, see line 28
sys.path.insert(0, str(Path(__file__).resolve().parent))
from debug_samples import get_prompt
from testset_reward import list_problems, reward_testset  # probe problems + their hidden-test reward
import random

SUBSET = None # Change this to None to run on full dataset
NUM_EPOCHS = 3
LEARNING_RATE = 2e-4

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

try:
    response = requests.get("http://100.83.36.127:5000/health", timeout=3)
    MLFLOW_CONNECTION = (response.status_code == 200)
except Exception:
    MLFLOW_CONNECTION = False

if MLFLOW_CONNECTION:
    os.environ["MLFLOW_TRACKING_URI"] = "http://100.83.36.127:5000"
    os.environ["MLFLOW_EXPERIMENT_NAME"] = "code-debug-finetune"
    print("MLflow reachable — logging to MLflow")
else:
    print("MLflow not reachable — falling back to no logging")

possible_paths = [
    DATA_DIR / "debug_explain_pairs_combined.parquet",
    PROJECT_ROOT / "debug_explain_pairs_combined.parquet",
    ]

data_path = next((p for p in possible_paths if p.exists()), None)
if data_path is None:
    raise FileNotFoundError(
        f"Could not find 'debug_explain_pairs_combined.parquet'. Looked in:\n"
        + "\n".join(str(p) for p in possible_paths)
    )

df = pd.read_parquet(data_path)

if SUBSET:
    df = df.sample(n=SUBSET, random_state=42).reset_index(drop=True)
    print(f"[SUBSET] Using {len(df)} rows for a validation run")

# Split by code, not by row: one StackOverflow question has several answers (one row each) and the
# syntax set repeats snippets, so a row split put the same code on both sides (35.9% of eval rows).
# Rows are grouped by their code with whitespace collapsed (the same normalisation tensor-cs.py
# dedupes with), and 10% of the groups are held out, so eval_loss only measures unseen code.
code_groups = df["code"].map(lambda c: hashlib.blake2b(" ".join(str(c).split()).encode("utf-8"), digest_size=16).hexdigest())
train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=42).split(df, groups=code_groups))
train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
EVAL_ROWS = 500   # evaluated every SAVE_STEPS (~6% extra time); the same rows every eval, so checkpoints compare fairly
if len(test_df) > EVAL_ROWS:
    test_df = test_df.sample(n=EVAL_ROWS, random_state=42)

train_split_path = DATA_DIR / "train_split.parquet"
test_split_path = DATA_DIR / "test_split.parquet"
train_df.to_parquet(train_split_path)
test_df.to_parquet(test_split_path)

MAX_LENGTH = 1024


PREFIX_CHARS = MAX_LENGTH * 8   # no row fits in 1024 tokens at over 8 chars/token in practice
PREFIX_MARGIN = 8   # slack for BPE
TOKENIZE_VERSION = 3   # bump when the prompt format or tokenizing logic changes
CACHE_DIR = DATA_DIR / "tokenized"   # tokenized splits, gitignored


def tokenize_rows(codes, questions, explanations, tokenizer, max_length):
    """
    Tokenize rows to unpadded ``input_ids``/``attention_mask``/``labels``, dropping rows over ``max_length``.

    Each row is first tokenized only up to ``PREFIX_CHARS`` characters. A row whose
    prefix is already over ``max_length + PREFIX_MARGIN`` tokens is dropped without
    tokenizing the rest. Rows shorter than the window are tokenized exactly in that
    first pass; only long rows that might still fit are tokenized in full. Kept rows
    are never truncated, so every answer keeps its end and its EOS token.

    Returns:
        A tuple ``(encoded, dropped)``: a dict of lists, and the number of rows dropped.
    """
    prompts = [f"### Code:\n{c}\n\n### Question:\n{q}\n\n### Answer:\n"
               for c, q in zip(codes, questions)]
    full_texts = [p + e + tokenizer.eos_token for p, e in zip(prompts, explanations)]
    first = tokenizer([t[:PREFIX_CHARS] for t in full_texts], add_special_tokens=True)["input_ids"]   # pass 1: bounded work per row
    ids_per_row = []   # final ids, None for a dropped row
    redo = []   # long rows whose prefix still fits: need the full text
    for i, (text, ids) in enumerate(zip(full_texts, first)):
        if len(text) <= PREFIX_CHARS:
            ids_per_row.append(ids if len(ids) <= max_length else None)
        elif len(ids) > max_length + PREFIX_MARGIN:   # prefix alone too long: stop here and drop
            ids_per_row.append(None)
        else:
            ids_per_row.append(None)   # placeholder
            redo.append(i)
    if redo:   # pass 2: full tokenization, only for the rare long-but-dense rows
        full = tokenizer([full_texts[i] for i in redo], add_special_tokens=True)["input_ids"]
        for i, ids in zip(redo, full):
            ids_per_row[i] = ids if len(ids) <= max_length else None
    kept = [i for i, ids in enumerate(ids_per_row) if ids is not None]
    prompt_lens = [len(ids) for ids in tokenizer([prompts[i] for i in kept], add_special_tokens=True)["input_ids"]]
    # No padding here: TRL's collator pads each batch to its longest row (input_ids with the pad
    # token, labels with -100) and keeps these labels as is, so the prompt stays masked.
    encoded = {"input_ids": [], "attention_mask": [], "labels": []}
    for i, plen in zip(kept, prompt_lens):
        ids = ids_per_row[i]
        encoded["input_ids"].append(ids)
        encoded["attention_mask"].append([1] * len(ids))
        encoded["labels"].append([-100] * plen + ids[plen:])   # loss only on the answer
    return encoded, len(full_texts) - len(kept)


def tokenized_cache_path(split_path, tokenizer, max_length):
    """Return the cache file for a split, keyed on its bytes, the tokenizer, ``max_length`` and ``TOKENIZE_VERSION``."""
    h = hashlib.sha256()
    with open(split_path, "rb") as f:   # stream the split file, O(n) size
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    h.update(f"|{tokenizer.name_or_path}|{len(tokenizer)}|{max_length}|{TOKENIZE_VERSION}|{PREFIX_CHARS}|{PREFIX_MARGIN}".encode())
    return CACHE_DIR / f"{Path(split_path).stem}-{max_length}-{h.hexdigest()[:16]}.parquet"


def to_hf_dataset(torch_dataset_path, tokenizer, max_length):
    """Load a split's tokenized dataset from the Parquet cache, or tokenize it and write the cache.

    Args:
        torch_dataset_path: Path to the train or test Parquet split.
        tokenizer: Hugging Face tokenizer used to encode prompts and answers.
        max_length: Maximum number of tokens in each encoded example; longer rows are dropped, not truncated.

    Returns:
        A Hugging Face ``Dataset`` with masked labels for prompt tokens.
    """
    cache_path = tokenized_cache_path(torch_dataset_path, tokenizer, max_length)
    if cache_path.exists():   # skip tokenizing
        print(f"[tokenize] cache exists: {cache_path.name}")
        return HFDataset.from_parquet(str(cache_path))
    raw = HFDataset.from_parquet(str(torch_dataset_path))
    dropped = [0]

    def tokenize_fn(batch):
        """Tokenize a batched set of code debugging examples, dropping over-length rows."""
        encoded, n = tokenize_rows(batch["code"], batch["question"], batch["explanation"], tokenizer, max_length)
        dropped[0] += n
        return encoded   # fewer rows out than in is allowed with batched=True

    ds = raw.map(tokenize_fn, batched=True, batch_size=100, remove_columns=raw.column_names)
    print(f"[tokenize] {Path(torch_dataset_path).name}: kept {len(ds)}, dropped {dropped[0]} over {max_length} tokens")   # 🟢
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(cache_path.name + ".tmp")   # write then rename, so a crash never leaves a half cache
    ds.to_parquet(str(tmp_path))
    os.replace(tmp_path, cache_path)
    return ds
train_dataset = to_hf_dataset(train_split_path, tokenizer, max_length=MAX_LENGTH)
test_dataset = to_hf_dataset(test_split_path, tokenizer, max_length=MAX_LENGTH)

_grad_accum = 8
_steps_per_epoch = max(1, math.ceil(len(train_dataset) / _grad_accum))
SAVE_STEPS = 250
print(f"[checkpoints] {_steps_per_epoch} steps/epoch -> saving + evaluating every {SAVE_STEPS} steps + daily + on stop")

use_cuda = torch.cuda.is_available()

training_args = SFTConfig(
    output_dir=str(ARTIFACTS_DIR / "checkpoints"),
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,   # default 8: ~5 GB of fp32 logits, OOM on 8 GB
    gradient_accumulation_steps=_grad_accum,
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="cosine_with_min_lr",
    lr_scheduler_kwargs={"min_lr_rate": 0.1},
    warmup_steps=0.03,
    weight_decay=0.01,
    max_grad_norm=1.0,
    logging_steps=10,
    # evaluate at every checkpoint and keep the best: final_adapter becomes the checkpoint with the
    # lowest eval_loss (on unseen code, see the grouped split), not whatever epoch 3 ended on
    eval_strategy="steps",
    eval_steps=SAVE_STEPS,   # save_steps must be a multiple of eval_steps for load_best_model_at_end
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    save_strategy="steps",
    save_steps=SAVE_STEPS,
    save_total_limit=8,
    max_length=MAX_LENGTH,
    bf16=False,
    fp16=True,
    optim="paged_adamw_8bit",
    use_cpu=False,
    dataloader_pin_memory=use_cuda,
    report_to="mlflow" if MLFLOW_CONNECTION else "none",   # one config; only the logging target depends on MLflow
)


class GenerationCheck(TrainerCallback):
    """Periodically generate on a grpo_testsets/ problem, print it and score it against the problem's
    hidden tests, so a degenerate run is obvious instead of hidden behind a good-looking loss."""

    def on_train_begin(self, args, state, control, **kwargs):
        self.interval = max(1, int(state.max_steps * 0.005))
        self.problems = list_problems()  # [(language, problem, buggy code)], C then Python
        print(f"[gen-check] generating every {self.interval} steps (~0.5% of {state.max_steps} total), "
              f"rotating through {len(self.problems)} test-set problems")

    def on_step_end(self,
                    args,
                    state,
                    control,
                    **kwargs):
        if state.global_step % self.interval != 0:
            return
        was_training = model.training
        model.eval()
        # interleave the languages: check k uses C problem k/2 or Python problem k/2, cycling
        k = state.global_step // self.interval
        half = len(self.problems) // 2
        language, problem, code = self.problems[(k % 2) * half + (k // 2) % half]
        prompt = (f"### Code:\n{code}\n\n### Question:\n"
                  f"{get_prompt(random.Random(state.global_step))}\n\n### Answer:\n")
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=512, do_sample=False, use_cache=True,
                                 repetition_penalty=1.3, pad_token_id=tokenizer.pad_token_id)
        prompt_len = inputs["input_ids"].shape[1]
        gen = tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True)  # only the new tokens
        reward = reward_testset(gen, language, problem)  # Docker sandbox; None if it's unavailable
        shown = "n/a (sandbox unavailable)" if reward is None else f"{reward:.3f}"
        print(f"\n[gen-check @ step {state.global_step} / epoch {state.epoch:.2f}] {language}/{problem} "
              f"debug_reward={shown}\n{gen}\n{'-' * 50}")
        if MLFLOW_CONNECTION and mlflow is not None and mlflow.active_run() is not None:
            if reward is not None:
                mlflow.log_metric("debug_reward", reward, step=state.global_step)  # all problems, one curve
                mlflow.log_metric(f"debug_reward_{language}", reward, step=state.global_step)
            mlflow.log_text(gen, f"gen_checks/step_{state.global_step}_{language}_{problem}.txt")
        if was_training:
            model.train()


_STOP_REQUESTED = {"flag": False}


def _request_stop(signum, frame):   # Ctrl+C, SIGTERM or SIGHUP --> ask the trainer to checkpoint --> stop
    _STOP_REQUESTED["flag"] = True
    print(f"\n[signal] caught {signal.Signals(signum).name} — will checkpoint and stop at the next step boundary")


class GracefulStop(TrainerCallback):
    """On an interrupt (Ctrl+C or watchdog SIGTERM), save a checkpoint and stop
    cleanly so the run can be repaired/salvaged instead of lost."""
    def on_step_end(self, args, state, control, **kwargs):
        if _STOP_REQUESTED["flag"]:
            control.should_save = True
            control.should_training_stop = True
        return control


class DailyCheckpoint(TrainerCallback):
    """Force a checkpoint at the first step after each local midnight, so at most
    ~a day of progress is ever at risk from power/host failure."""
    def on_train_begin(self, args, state, control, **kwargs):
        self.last_day = datetime.date.today()
    def on_step_end(self, args, state, control, **kwargs):
        today = datetime.date.today()
        if today != self.last_day:
            self.last_day = today
            control.should_save = True
            print(f"[daily-ckpt] new day {today} — forcing a checkpoint")
        return control


def check_completion_only_labels(trainer, our_dataset, n_rows=4):
    """
    Stop before training if TRL would train on the prompt or on padding.

    ``tokenize_rows`` masks the prompt with -100 in ``labels``, but some TRL versions rebuild
    ``labels`` from ``input_ids`` and would train on the prompt as well. This runs the first
    ``n_rows`` rows of the trainer's prepared dataset through the trainer's own collator (what
    training will see, on whatever TRL is installed) and checks that each row's labels are
    exactly ours (prompt -100, answer == input_ids) and that its padding is -100.

    Raises:
        SystemExit: with an explanation, if any row fails.
    """
    rows = [trainer.train_dataset[i] for i in range(n_rows)]
    batch = trainer.data_collator(rows)
    for i in range(n_rows):
        ours_ids, ours_labels = our_dataset[i]["input_ids"], our_dataset[i]["labels"]
        n = len(ours_ids)
        got_ids, got_labels = batch["input_ids"][i].tolist(), batch["labels"][i].tolist()
        if got_ids[:n] != ours_ids:
            problem = "TRL changed the tokenized rows (different input_ids), so the labels can't be checked"
        elif got_labels[:n] != ours_labels:
            masked_ours = sum(t == -100 for t in ours_labels)
            masked_got = sum(t == -100 for t in got_labels[:n])
            problem = (f"TRL rebuilt the labels: {masked_got} masked tokens instead of {masked_ours}, "
                       "so the model would train on the prompt")
        elif any(t != -100 for t in got_labels[n:]):
            problem = "TRL's padding is not masked with -100, so the model would train on padding"
        else:
            continue
        raise SystemExit(f"[labels] row {i}: {problem}. Installed TRL is too different from 1.20 "
                         "(check `pip show trl`); fix tokenize_rows or the TRL version before training.")
    print(f"[labels] completion-only loss OK: prompt and padding masked in {n_rows} collated rows")


trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    processing_class=tokenizer,
    callbacks=[GenerationCheck(), GracefulStop(), DailyCheckpoint()],
)
check_completion_only_labels(trainer, train_dataset)   # fail fast if TRL would train on the prompt

if use_cuda:
    for param in trainer.model.parameters():
        if param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float32 if param.requires_grad else torch.float16)

checkpoints_dir = Path(training_args.output_dir)
existing_checkpoints = sorted(
    checkpoints_dir.glob("checkpoint-*"),
    key=lambda p: int(p.name.split("-")[-1])
) if checkpoints_dir.exists() else []

resume_path = None
if existing_checkpoints:
    latest = existing_checkpoints[-1]
    print(f"\nFound existing checkpoint: {latest.name}")
    if os.environ.get("AUTO_RESUME") == "1":
        resume_path = str(latest)
        print(f"[AUTO_RESUME] Resuming from {resume_path}\n")
    else:
        answer = input("Resume training from this checkpoint? [y/N]: ").strip().lower()
        if answer == "y":
            resume_path = str(latest)
            print(f"Resuming from {resume_path}\n")
        else:
            print("Starting.\n")
else:
    print("\nNo existing checkpoints found. Starting fresh.\n")

signal.signal(signal.SIGINT, _request_stop)    # Ctrl+C -> graceful checkpoint + stop
signal.signal(signal.SIGTERM, _request_stop)   # watchdog `kill -TERM` -> same path
signal.signal(signal.SIGHUP, _request_stop)    # tmux kill-session / ssh hangup -> same path

run_status_file = ARTIFACTS_DIR / ".run_status"
run_status_file.write_text("running")

try:
    trainer.train(resume_from_checkpoint=resume_path)
except BaseException:
    run_status_file.write_text("crashed")
    raise

print("Saving")
adapter_dir = str(ARTIFACTS_DIR / "final_adapter")
model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)
print(f"Saved LoRA adapter to {adapter_dir} (best eval_loss checkpoint: {trainer.state.best_model_checkpoint})")

run_status_file.write_text("stopped" if _STOP_REQUESTED["flag"] else "complete")