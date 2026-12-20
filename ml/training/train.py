"""
Prepare debugging examples and train the LoRA language-model adapter.

The script supports a CPU smoke-test mode and a GPU production mode. Data
splitting, Hugging Face dataset preparation, training, and adapter saving are
performed when the module is executed.
"""

from pathlib import Path
import pandas as pd
import torch
import os
import math
import datetime
import signal
import requests
import sys
from sklearn.model_selection import train_test_split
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
from debug_samples import get_prompt, BAD_CODE, reward_code_answer
import random

DEBUG_MODE = False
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

if DEBUG_MODE:
    df = df.sample(n=15000, random_state=42).reset_index(drop=True)
    print(f"[DEBUG_MODE] Using only {len(df)} rows for a smoke test")
elif SUBSET:
    df = df.sample(n=SUBSET, random_state=42).reset_index(drop=True)
    print(f"[SUBSET] Using {len(df)} rows for a validation run")

train_df, test_df = train_test_split(df, test_size=0.2 if DEBUG_MODE else 0.1, random_state=42)

train_split_path = DATA_DIR / "train_split.parquet"
test_split_path = DATA_DIR / "test_split.parquet"
train_df.to_parquet(train_split_path)
test_df.to_parquet(test_split_path)

MAX_LENGTH = 2048


def to_hf_dataset(torch_dataset_path, tokenizer, max_length):
    """Convert a Parquet split into a tokenized Hugging Face dataset.

    Args:
        torch_dataset_path: Path to the train or test Parquet split.
        tokenizer: Hugging Face tokenizer used to encode prompts and answers.
        max_length: Maximum number of tokens in each encoded example.

    Returns:
        A Hugging Face ``Dataset`` with masked labels for prompt tokens.
    """
    raw = HFDataset.from_parquet(str(torch_dataset_path))

    def tokenize_fn(batch):
        """Tokenize a batched set of code debugging examples."""
        full_texts = []
        prompt_lens = []
        for code, question, explanation in zip(batch["code"], batch["question"], batch["explanation"]):
            prompt = f"### Code:\n{code}\n\n### Question:\n{question}\n\n### Answer:\n"
            completion = explanation
            full_texts.append(prompt + completion + tokenizer.eos_token)
            prompt_lens.append(len(tokenizer(prompt, truncation=True, max_length=max_length)["input_ids"]))

        encoded = tokenizer(full_texts, truncation=True, max_length=max_length, padding="max_length")
        labels = [ids.copy() for ids in encoded["input_ids"]]
        for lbl, plen, attn in zip(labels, prompt_lens, encoded["attention_mask"]):
            for i in range(len(lbl)):
                if i < plen or attn[i] == 0:
                    lbl[i] = -100
        encoded["labels"] = labels
        return encoded

    return raw.map(tokenize_fn, batched=True, batch_size=100, remove_columns=raw.column_names)

train_dataset = to_hf_dataset(train_split_path, tokenizer, max_length=MAX_LENGTH)
test_dataset = to_hf_dataset(test_split_path, tokenizer, max_length=MAX_LENGTH)

_grad_accum = 1 if DEBUG_MODE else 8
_steps_per_epoch = max(1, math.ceil(len(train_dataset) / _grad_accum))
SAVE_STEPS = max(1, _steps_per_epoch // 2)
print(f"[checkpoints] {_steps_per_epoch} steps/epoch -> saving every {SAVE_STEPS} steps (~half epoch) + daily + on stop")

use_cuda = not DEBUG_MODE and torch.cuda.is_available()

if MLFLOW_CONNECTION:
    training_args = SFTConfig(
        output_dir=str(ARTIFACTS_DIR / "checkpoints"),
        num_train_epochs=1 if DEBUG_MODE else NUM_EPOCHS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1 if DEBUG_MODE else 8,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": 0.1},
        warmup_steps=0.03,
        weight_decay=0.01,
        max_grad_norm=1.0,
        logging_steps=1 if DEBUG_MODE else 10,
        eval_strategy="epoch",
        save_strategy="no" if DEBUG_MODE else "steps",
        save_steps=SAVE_STEPS,
        save_total_limit=None,
        max_length=MAX_LENGTH,
        bf16=False,
        fp16=True,
        optim="paged_adamw_8bit",
        use_cpu=DEBUG_MODE,
        dataloader_pin_memory=use_cuda,
        report_to="mlflow",
    )
else:
    training_args = SFTConfig(
        output_dir=str(ARTIFACTS_DIR / "checkpoints"),
        num_train_epochs=1 if DEBUG_MODE else NUM_EPOCHS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1 if DEBUG_MODE else 8,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": 0.1},
        warmup_steps=0.03,
        weight_decay=0.01,
        max_grad_norm=1.0,
        logging_steps=1 if DEBUG_MODE else 10,
        eval_strategy="epoch",
        save_strategy="no" if DEBUG_MODE else "steps",
        save_steps=SAVE_STEPS,
        save_total_limit=None,
        max_length=MAX_LENGTH,
        bf16=False,
        fp16=True,
        optim="paged_adamw_8bit", 
        use_cpu=DEBUG_MODE,
        dataloader_pin_memory=use_cuda,
        report_to="none",
    )


class GenerationCheck(TrainerCallback):
    """Generate on a fixed prompt during training and print it, so a
    degenerate run is obvious instead of hidden behind a good-looking loss."""

    def on_train_begin(self, args, state, control, **kwargs):
        self.interval = max(1, int(state.max_steps * 0.005))
        print(f"[gen-check] generating every {self.interval} steps (~0.5% of {state.max_steps} total)")

    def on_step_end(self,
                    args,
                    state,
                    control,
                    **kwargs):
        if state.global_step % self.interval != 0:
            return
        was_training = model.training
        model.eval()
        prompt = (f"### Code:\n{BAD_CODE}\n\n### Question:\n"
                  f"{get_prompt(random.Random(state.global_step))}\n\n### Answer:\n")
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=512, do_sample=False,
                                 repetition_penalty=1.3, pad_token_id=tokenizer.pad_token_id)
        gen = tokenizer.decode(out[0], skip_special_tokens=True)[len(prompt):]
        print(f"\n[gen-check @ step {state.global_step} / epoch {state.epoch:.2f}]\n{gen}\n{'-' * 50}")
        # Send Generation to mlFlow
        if MLFLOW_CONNECTION and mlflow is not None and mlflow.active_run() is not None:
            reward = reward_code_answer(gen) # Docker container to prevent memory issues and avoid crashing training server
            if reward is not None:
                mlflow.log_metric("debug_reward", reward, step=state.global_step)
            mlflow.log_text(gen, f"gen_checks/step_{state.global_step}.txt")
        if was_training:
            model.train()


_STOP_REQUESTED = {"flag": False}


def _request_stop(signum, frame):   # Ctrl+C or watchdog SIGTERM --> ask the trainer to checkpoint --> stop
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


trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    processing_class=tokenizer,
    callbacks=[GenerationCheck(), GracefulStop(), DailyCheckpoint()],
)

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

run_status_file = ARTIFACTS_DIR / ".run_status"
run_status_file.write_text("running")

try:
    trainer.train(resume_from_checkpoint=resume_path)
except BaseException:
    run_status_file.write_text("crashed")
    raise

if not DEBUG_MODE:
    print("Saving")
    adapter_dir = str(ARTIFACTS_DIR / "final_adapter")
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"Saved LoRA adapter to {adapter_dir}")
else:
    print("[DEBUG_MODE] Skipping adapter save — this was a smoke test, not a real run")

run_status_file.write_text("stopped" if _STOP_REQUESTED["flag"] else "complete")