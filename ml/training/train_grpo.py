"""
Reward-driven finetuning (GRPO) for UAIP

PIPELINE: run train.py first, then this on top of its adapter.

STATUS: functional and syntax-clean, but NOT run on GPU here (no CUDA/model/
docker in the authoring sandbox). Treat the first GPU run as a smoke test.
"""

import os
import sys
import subprocess
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from trl import GRPOConfig, GRPOTrainer

# reward + prompts live next to this file
sys.path.insert(0, str(Path(__file__).resolve().parent))
from debug_samples import (
    PROMPT_VARIANTS, BAD_CODE, reward_code_answer, DOCKER_IMAGE,
)

BASE = "Qwen/Qwen2.5-Coder-7B-Instruct"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SFT_ADAPTER = str(ARTIFACTS_DIR / "final_adapter")   # produced by train.py (stage 1)
OUT_DIR = str(ARTIFACTS_DIR / "grpo_checkpoints")

NUM_GENERATIONS = 4          # answers sampled per prompt (the "group" in GRPO)
LEARNING_RATE = 1e-5         # RL fine-tune LR is much lower than SFT
MAX_PROMPT_LEN = 1024
MAX_COMPLETION_LEN = 512     # must be long enough to emit a full corrected function

def _assert_docker_ready():
    try:
        r = subprocess.run(["docker", "run", "--rm", DOCKER_IMAGE, "true"],
                           capture_output=True, text=True, timeout=120)
    except FileNotFoundError:
        sys.exit("[grpo] docker not found. Install docker and add 'monica' to the "
                 "docker group.")
    except subprocess.TimeoutExpired:
        sys.exit("[grpo] docker timed out starting the image.")
    if r.returncode != 0:
        sys.exit(f"[grpo] docker can't run {DOCKER_IMAGE}. Run `docker pull "
                 f"{DOCKER_IMAGE}` and check group/daemon.\n{r.stderr.strip()}")
    print(f"[grpo] docker reward sandbox OK ({DOCKER_IMAGE})")


def build_dataset() -> Dataset:
    prompts = [
        f"### Code:\n{BAD_CODE}\n\n### Question:\n{q}\n\n### Answer:\n"
        for q in PROMPT_VARIANTS
    ]
    return Dataset.from_dict({"prompt": prompts})


def reward_fn(prompts, completions, **kwargs):
    rewards = []
    for completion in completions:
        text = completion if isinstance(completion, str) else completion[-1]["content"]
        r = reward_code_answer(text, backend="docker")
        if r is None:
            print("[grpo][warn] reward sandbox returned None; using -1.0 for this sample")
            r = -1.0
        rewards.append(float(r))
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

    mlflow_up = os.environ.get("MLFLOW_TRACKING_URI") is not None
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
        save_steps=50,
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
        processing_class=tokenizer,
    )
    trainer.train()

    out = str(ARTIFACTS_DIR / "grpo_adapter")
    trainer.save_model(out)
    tokenizer.save_pretrained(out)
    print(f"[grpo] saved GRPO-tuned adapter to {out}")


if __name__ == "__main__":
    main()