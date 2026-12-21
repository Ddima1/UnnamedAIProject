"""Load and configure the base causal language model and LoRA adapters.

The module selects CUDA-aware 4-bit QLoRA settings when a GPU is available,
and falls back to standard CPU or float32 configuration otherwise.

Training mode (default) attaches a fresh LoRA adapter. If the ADAPTER_PATH
environment variable points at a saved checkpoint, the module instead loads
that trained adapter for inference.
"""

import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel, LoraConfig, get_peft_model

BASE = "Qwen/Qwen2.5-Coder-7B-Instruct"

ADAPTER_PATH = os.environ.get("ADAPTER_PATH")
INFERENCE = ADAPTER_PATH is not None

use_cuda = torch.cuda.is_available()
device = "cuda" if use_cuda else "cpu"
print(f"Using {device} device" + (f" | inference adapter: {ADAPTER_PATH}" if INFERENCE else ""))

tokenizer = AutoTokenizer.from_pretrained(BASE)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

if use_cuda:
    has_ampere_or_newer = torch.cuda.get_device_capability()[0] >= 8
    compute_dtype = torch.bfloat16 if has_ampere_or_newer else torch.float16
    torch.set_default_dtype(compute_dtype)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map="auto",
    )
    if not INFERENCE:
        base_model.gradient_checkpointing_enable()
        base_model.enable_input_require_grads()
        base_model.config.use_cache = False
    else:
        base_model.config.use_cache = True
else:
    compute_dtype = torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE,
        torch_dtype=compute_dtype,
        device_map="cpu",
    )

    if not INFERENCE:
        base_model.enable_input_require_grads()
    else:
        base_model.config.use_cache = True

lora_config = LoraConfig(
    r=32,
    lora_alpha=64,   # 2 x r
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", # Attention projections
                    "gate_proj", "up_proj", "down_proj"],   # MLP projections
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

if INFERENCE:
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()
else:
    model = get_peft_model(base_model, lora_config)

# Strip any BFloat16 tensors (safe in both modes; only acts on pre-Ampere GPUs).
for param in model.parameters():
    if param.dtype == torch.bfloat16:
        param.data = param.data.to(compute_dtype)

for buf in model.buffers():
    if buf.dtype == torch.bfloat16:
        buf.data = buf.data.to(compute_dtype)

if not INFERENCE:
    for p in model.parameters():  #
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    model.print_trainable_parameters()