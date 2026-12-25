"""
Reward-driven finetuning (GRPO) for UAIP

PIPELINE: run train.py first, then this on top of its adapter.

STATUS: functional and syntax-clean, but NOT run on GPU here (no CUDA/model/
docker in the authoring sandbox). Treat the first GPU run as a smoke test.
"""

import os
import sys
import random
import subprocess
import requests
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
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
SAVE_STEPS = 50              # checkpoint interval; also the held-out eval interval, so every checkpoint gets a score
NUM_GENERATIONS_EVAL = 2     # answers per held-out prompt at each eval (10 prompts -> 20 answers)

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
    _assert_docker_ready()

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
        eval_on_start=True,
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
    )
    trainer.train()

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