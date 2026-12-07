import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE    = "Qwen/Qwen2.5-Coder-3B-Instruct"
ADAPTER = "/home/monica/UnnamedAIProject/checkpoints/checkpoint-34104"  
OUT     = "/home/monica/UnnamedAIProject/merged-camilla"

tokenizer = AutoTokenizer.from_pretrained(BASE)

# full-precision base (fp16), NOT 4-bit, so the adapter can be folded in
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map="auto")

model = PeftModel.from_pretrained(base, ADAPTER)   # attaches module
model = model.merge_and_unload()

model.save_pretrained(OUT, safe_serialization=True)
tokenizer.save_pretrained(OUT)
print("Merged model saved to", OUT)