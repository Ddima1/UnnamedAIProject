import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "merged-camilla"

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=dtype, device_map=device)
model.eval()

def ask(code, question="What is wrong with this code and why", max_new_tokens=256):
    prompt = f"### Code:\n{code}\n\n### Question:\n{question}\n\n### Answer:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,              # greedy: take the most-confident token, no random drift
            repetition_penalty=1.3,       # penalize tokens it already used
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0], skip_special_tokens=True).split("### Answer:\n")[-1]

def get_code():
    choice = input("Load code from [f]ile or [p]aste it? ").strip().lower()

    if choice.startswith("f"):
        path = input("Path to the file: ").strip().strip('"')  # strip() + strip('"') cleans Windows "Copy as path" quotes
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()

    # paste mode
    print("Paste your code, then type 'EOF' on its own line and press Enter:")
    lines = []
    while True:
        line = input()
        if line.strip() == "EOF":
            break
        lines.append(line)
    return "\n".join(lines)

TEST_MODE = True # Tests the model against a leetcode problem if True, else prompts user. Default: False

if __name__ == "__main__":
    if TEST_MODE :
        print(ask("def multiply(a, b)\n"
                  "    return a + b",
                  "I have to make a function that returns the product of two values (a and b). This is a wrong answer. What is "
                  "wrong and why? Respond in English."))
    else:
        print("Camilla-1.0\n"   
              "This model is designed to assist in programming and code.\n"
              "press Ctrl+C to quit.\n")
        while True:
            try:
                code = get_code()
                question = input("\nYour question (leave blank for the default): ").strip()
                if not question:
                    question = "What is wrong with this code and why?"

                print("\nThinking...\n")
                print(ask(code, question))
                print("\n" + "-" * 50 + "\n")
            except KeyboardInterrupt:
                print("\nGoodbye.")
                break
            except FileNotFoundError:
                print("That file doesn't exist — try again.\n")