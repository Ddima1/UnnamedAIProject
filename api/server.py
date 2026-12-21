from fastapi import FastAPI
from pathlib import Path
from llama_cpp import Llama

ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"   
MODEL_PATH = ARTIFACTS_DIR / "camilla-q4.gguf"

app = FastAPI()
llm = Llama(model_path=str(MODEL_PATH), n_ctx=4096, n_threads=8)

@app.post("/ask")
def ask(payload: dict):
    language = payload['language']
    prompt = f"### Code:\n{payload['code']}\n\n### Question:\n{payload['question']}\n\n### Answer:\n"
    out = llm(prompt, max_tokens=256, temperature=0.0, stop=["### "])
    return {"answer": out["choices"][0]["text"]}