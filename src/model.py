import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using {device} device")

# --- 1. Tokenizer ---
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# --- 2. Load the base model in 4-bit (fits 7B in ~5-6GB VRAM) ---
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
)

# --- 3. Prep for k-bit training + attach LoRA adapters ---
base_model = prepare_model_for_kbit_training(base_model)

lora_config = LoraConfig(
    r=16,                      # rank of the adapter matrices — higher = more capacity, more VRAM
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # which layers get adapters
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()  # sanity check: should show a tiny % of total params as trainable