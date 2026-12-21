import sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE    = "Qwen/Qwen2.5-Coder-7B-Instruct"
PROJECT_ROOT  = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"   #
ADAPTER_CANDIDATES = [ARTIFACTS_DIR / "grpo_adapter", ARTIFACTS_DIR / "final_adapter"]
ADAPTER = next((str(p) for p in ADAPTER_CANDIDATES if p.exists()), None)
if ADAPTER is None:
    sys.exit("[merge] no adapter found; looked for: " + ", ".join(str(p) for p in ADAPTER_CANDIDATES))
OUT     = str(ARTIFACTS_DIR / "merged-camilla")
print("[merge] using adapter", ADAPTER)

tokenizer = AutoTokenizer.from_pretrained(BASE)

# full-precision base (fp16), NOT 4-bit, so the adapter can be folded in
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map="auto")

model = PeftModel.from_pretrained(base, ADAPTER)   # attaches module
model = model.merge_and_unload()

model.save_pretrained(OUT, safe_serialization=True)
tokenizer.save_pretrained(OUT)
print("Merged model saved to", OUT)