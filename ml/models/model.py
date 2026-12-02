"""Load and configure the base causal language model and LoRA adapters.

The module selects CUDA-aware 4-bit QLoRA settings when a GPU is available,
and falls back to standard CPU or float32 configuration otherwise.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

MODEL_NAME = "Qwen/Qwen2.5-Coder-3B-Instruct"

use_cuda = torch.cuda.is_available()
device = "cuda" if use_cuda else "cpu"
print(f"Using {device} device")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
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
        MODEL_NAME,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map="auto",
    )
    base_model.activation_checkpointing_enable()
    base_model.enable_input_require_grads()
    base_model.config.use_cache = False
else:
    compute_dtype = torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=compute_dtype,
        device_map="cpu",
    )
    base_model.enable_input_require_grads()

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(base_model, lora_config)

for param in model.parameters():
    if param.dtype == torch.bfloat16:
        param.data = param.data.to(compute_dtype)

for buf in model.buffers():
    if buf.dtype == torch.bfloat16:
        buf.data = buf.data.to(compute_dtype)

model.print_trainable_parameters()
