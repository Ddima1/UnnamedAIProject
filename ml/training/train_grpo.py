"""
Reward-driven finetuning (GRPO) for UAIP

PIPELINE: run train.py first, then this on top of its adapter.

STATUS: functional and syntax-clean, but NOT run on GPU here (no CUDA/model/
docker in the authoring sandbox). Treat the first GPU run as a smoke test.
"""

import os
import sys
import random
import signal
import subprocess
import requests
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
from peft import PeftModel
from trl import GRPOConfig, GRPOTrainer

# reward + prompts live next to this file
sys.path.insert(0, str(Path(__file__).resolve().parent))
from debug_samples import PROMPT_VARIANTS
from testset_reward import IMAGES, list_problems, reward_testset

BASE = "Qwen/Qwen2.5-Coder-7B-Instruct"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SFT_ADAPTER = str(ARTIFACTS_DIR / "final_adapter")   # produced by train.py (stage 1)
OUT_DIR = str(ARTIFACTS_DIR / "grpo_checkpoints")
MLFLOW_URI = "http://100.83.36.127:5000"   # same tracking server as train.py

NUM_GENERATIONS = 4          # answers sampled per prompt (the "group" in GRPO)
LEARNING_RATE = 1e-5         # RL fine-tune LR is much lower than SFT
MAX_PROMPT_LEN = 1024
MAX_COMPLETION_LEN = 512     # must be long enough to emit a full corrected function
PHRASINGS_PER_PROBLEM = 3    # question phrasings per test-set problem: 30 problems x 3 = 90 prompts
SAVE_STEPS = 10              # checkpoint + held-out eval interval: the run is only 66 steps (90 prompts x 3 epochs / 4 per
                             # step), so 10 gives 7 evals (steps 0, 10..60, 66), enough for check_metrics.py's GRPO checks
NUM_GENERATIONS_EVAL = 2     # answers per held-out prompt at each eval (10 prompts -> 20 answers)
STOP_EXIT_CODE = 130         # exit status after a graceful stop: non-zero, so run-cycle.sh marks the cycle failed
                             # (the watchdog then resumes it, unless artifacts/.cycle_stop says the stop was on purpose)

# A stop signal (Ctrl+C, watchdog/`kill -TERM`, tmux kill-session / ssh hangup) sets this flag;
# GracefulStop saves a checkpoint at the next step boundary and ends training, and main()
# exits with STOP_EXIT_CODE without writing grpo_adapter. A restart with AUTO_RESUME=1 (what
# run-grpo.sh --resume sets) continues from that checkpoint.
_STOP_REQUESTED = {"flag": False}

def _request_stop(signum, frame):
    """Signal handler: ask for a checkpoint + stop; a second signal forces an immediate exit."""
    name = signal.Signals(signum).name
    if _STOP_REQUESTED["flag"]:
        print(f"\n[signal] second {name}: exiting now without a checkpoint")
        raise KeyboardInterrupt
    _STOP_REQUESTED["flag"] = True
    print(f"\n[signal] caught {name}: will checkpoint and stop at the next step boundary "
          "(send it again to exit at once)")


class GracefulStop(TrainerCallback):
    """After a stop signal, save a checkpoint and end training at the next step boundary."""

    def on_step_end(self, args, state, control, **kwargs):
        if _STOP_REQUESTED["flag"]:
            control.should_save = True
            control.should_training_stop = True
        return control


def find_resume_checkpoint():
    """Return the checkpoint to resume from, or None for a fresh run.

    Only checkpoints with a trainer_state.json count: transformers writes it last, so a folder
    without one was cut off mid-save and would crash the resume. With AUTO_RESUME=1 the newest
    complete checkpoint is used; otherwise the user is asked, and a fresh run over existing
    checkpoints is refused (run-grpo.sh without --resume archives them first).
    """
    def step(p):
        return int(p.name.split("-")[-1])
    ckpts = sorted((p for p in Path(OUT_DIR).glob("checkpoint-*") if p.name.split("-")[-1].isdigit()), key=step)
    if not ckpts:
        return None
    complete = [p for p in ckpts if (p / "trainer_state.json").exists()]
    for p in ckpts:
        if p not in complete:
            print(f"[grpo][warn] {p.name} has no trainer_state.json (cut off mid-save): not resuming from it")
    if not complete:
        sys.exit(f"[grpo] {OUT_DIR} has only incomplete checkpoints. Move them away, or run "
                 "`bash scripts/run-grpo.sh` (no --resume) to archive them, then start again.")
    latest = complete[-1]
    if os.environ.get("AUTO_RESUME") == "1":
        print(f"[grpo] AUTO_RESUME: resuming from {latest.name}")
        return str(latest)
    try:
        answer = input(f"[grpo] found {latest.name}. Resume from it? [y/N]: ").strip().lower()
    except EOFError:   # no terminal (e.g. started from a script without AUTO_RESUME)
        answer = ""
    if answer == "y":
        return str(latest)
    sys.exit("[grpo] not resuming. Existing checkpoints would be overwritten: run "
             "`bash scripts/run-grpo.sh` (no --resume) to archive them and start fresh, or set AUTO_RESUME=1.")


def _remove_stale_sandboxes():
    """Remove reward containers left running by a killed run, so they don't hold memory or CPU."""
    try:
        ids = subprocess.run(["docker", "ps", "-aq", "--filter", "name=camilla-reward-"],
                             capture_output=True, text=True, timeout=30).stdout.split()
        if ids:
            subprocess.run(["docker", "rm", "-f", *ids], capture_output=True, timeout=60)
            print(f"[grpo] removed {len(ids)} leftover reward container(s) from an earlier run")
    except (OSError, subprocess.SubprocessError) as e:
        print(f"[grpo][warn] couldn't clean up old reward containers: {e}")

def _assert_docker_ready():
    for image in IMAGES:  # gcc:13 for the C, python:3.12-slim for the Python
        try:  # re-indented into the loop
            r = subprocess.run(["docker", "run", "--rm", image, "true"],
                               capture_output=True, text=True, timeout=120)
        except FileNotFoundError:
            sys.exit("[grpo] docker not found. Install docker and add 'monica' to the "
                     "docker group.")
        except subprocess.TimeoutExpired:
            sys.exit(f"[grpo] docker timed out starting {image}.")
        if r.returncode != 0:
            sys.exit(f"[grpo] docker can't run {image}. Run `docker pull "
                     f"{image}` and check group/daemon.\n{r.stderr.strip()}")
        print(f"[grpo] docker reward sandbox OK ({image})")


def build_dataset() -> Dataset:
    """Training prompts: every training-split test-set problem x PHRASINGS_PER_PROBLEM seeded phrasings."""
    rng = random.Random(0)
    rows = {"prompt": [], "language": [], "problem": []}  # extra columns reach reward_fn as kwargs
    for language, problem, code in list_problems():
        for q in rng.sample(PROMPT_VARIANTS, PHRASINGS_PER_PROBLEM):
            rows["prompt"].append(f"### Code:\n{code}\n\n### Question:\n{q}\n\n### Answer:\n")  # same prompt format as SFT
            rows["language"].append(language)
            rows["problem"].append(problem)
    print(f"[grpo] dataset: {len(rows['prompt'])} prompts from "  # 🟢 dedented out of the loop: print once, not 90 times
          f"{len(set(zip(rows['language'], rows['problem'])))} problems")  # 🟢 dedented with the line above
    return Dataset.from_dict(rows)


def build_eval_dataset() -> Dataset:
    """Held-out prompts (testset_reward.HELDOUT, never trained on): one fixed phrasing per problem."""
    rows = {"prompt": [], "language": [], "problem": []}
    for language, problem, code in list_problems("heldout"):
        rows["prompt"].append(f"### Code:\n{code}\n\n### Question:\n{PROMPT_VARIANTS[0]}\n\n### Answer:\n")
        rows["language"].append(language)
        rows["problem"].append(problem)
    print(f"[grpo] held-out eval set: {len(rows['prompt'])} prompts")
    return Dataset.from_dict(rows)


def reward_fn(prompts, completions, language, problem, **kwargs):  # language/problem: the dataset columns, one per completion
    rewards = []
    for completion, lang, prob in zip(completions, language, problem):  # score each answer against its own problem
        text = completion if isinstance(completion, str) else completion[-1]["content"]
        r = reward_testset(text, lang, prob)  # was reward_code_answer (median problem only)
        if r is None:  # sandbox failure, not a wrong answer: TRL leaves this sample out of the group baseline
            print("[grpo][warn] reward sandbox returned None; this sample is skipped")
        rewards.append(None if r is None else float(r))
    return rewards


def load_policy():
    """Base 4-bit + the SFT adapter, trainable, so GRPO continues from stage 1."""
    if not Path(SFT_ADAPTER).exists():
        sys.exit(f"[grpo] SFT adapter not found at {SFT_ADAPTER}. Run train.py first.")
    compute_dtype = torch.bfloat16 if (torch.cuda.is_available()
                                       and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=compute_dtype,
                             bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(
        BASE, quantization_config=bnb, torch_dtype=compute_dtype, device_map="auto")
    base.config.use_cache = False
    # is_trainable=True -> the loaded adapter keeps training under GRPO
    model = PeftModel.from_pretrained(base, SFT_ADAPTER, is_trainable=True)
    return model


def main():
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):   # installed first: loading the model takes minutes
        signal.signal(sig, _request_stop)
    _assert_docker_ready()
    _remove_stale_sandboxes()
    resume_path = find_resume_checkpoint()

    tokenizer = AutoTokenizer.from_pretrained(BASE)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_policy()
    dataset = build_dataset()
    eval_dataset = build_eval_dataset()

    try:  # same MLflow check as train.py; nothing exports MLFLOW_TRACKING_URI for this stage
        mlflow_up = requests.get(f"{MLFLOW_URI}/health", timeout=3).status_code == 200
    except Exception:
        mlflow_up = False
    if mlflow_up:
        os.environ["MLFLOW_TRACKING_URI"] = MLFLOW_URI
        os.environ["MLFLOW_EXPERIMENT_NAME"] = "code-debug-finetune"
    print(f"[grpo] MLflow {'reachable: logging to ' + MLFLOW_URI if mlflow_up else 'not reachable: no logging'}")
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    config = GRPOConfig(
        output_dir=OUT_DIR,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": 0.1},
        warmup_steps=0.03,  
        per_device_train_batch_size=NUM_GENERATIONS,  # one prompt's group per step
        gradient_accumulation_steps=4,
        num_generations=NUM_GENERATIONS,
        # max_prompt_length removed
        max_completion_length=MAX_COMPLETION_LEN,
        temperature=0.8,            # sampling must be stochastic to get a diverse group
        num_train_epochs=3,
        logging_steps=1,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        # held-out eval: score the 10 never-trained problems at every checkpoint, plus once before
        # training (the SFT baseline), and finish with the checkpoint that scored best on them
        eval_strategy="steps",
        eval_steps=SAVE_STEPS,
        eval_on_start=resume_path is None,   # on resume the step-0 baseline is already in trainer_state.json
        num_generations_eval=NUM_GENERATIONS_EVAL,
        per_device_eval_batch_size=NUM_GENERATIONS_EVAL,  # one held-out prompt's answers per eval batch
        load_best_model_at_end=True,
        metric_for_best_model="eval_reward",
        greater_is_better=True,
        max_grad_norm=1.0,
        bf16=use_bf16,
        fp16=(torch.cuda.is_available() and not use_bf16),  #
        optim="paged_adamw_8bit",
        report_to="mlflow" if mlflow_up else "none",
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward_fn],
        args=config,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        callbacks=[GracefulStop()],
    )
    if _STOP_REQUESTED["flag"]:   # stop signal arrived while loading: nothing to checkpoint yet
        sys.exit(STOP_EXIT_CODE)
    trainer.train(resume_from_checkpoint=resume_path)
    if _STOP_REQUESTED["flag"]:
        print(f"[grpo] stopped at step {trainer.state.global_step}: checkpoint saved in {OUT_DIR}, "
              "grpo_adapter not written. Resume with `bash scripts/run-grpo.sh --resume`.")
        sys.exit(STOP_EXIT_CODE)

    out = str(ARTIFACTS_DIR / "grpo_adapter")
    trainer.save_model(out)   # with load_best_model_at_end this is the best checkpoint on the held-out set
    tokenizer.save_pretrained(out)
    print(f"[grpo] saved GRPO-tuned adapter to {out} (best held-out checkpoint: {trainer.state.best_model_checkpoint})")
    report_heldout(trainer.state)


def report_heldout(state):
    """Print the held-out reward before GRPO (SFT baseline) vs the best checkpoint, and warn if GRPO didn't help."""
    evals = [(e["step"], e["eval_reward"]) for e in state.log_history if "eval_reward" in e]
    if not evals:
        print("[grpo] no held-out eval results were logged")
        return
    base_step, baseline = evals[0]   # eval_on_start: step 0, before any GRPO update
    best_step, best = max(evals, key=lambda e: e[1])
    print(f"[grpo] held-out reward: SFT baseline {baseline:.3f} (step {base_step}) -> best {best:.3f} (step {best_step})")
    if best <= baseline:
        print("[grpo][warn] GRPO never beat the SFT baseline on the held-out problems: "
              "consider shipping artifacts/final_adapter instead of grpo_adapter")


if __name__ == "__main__":
    main()