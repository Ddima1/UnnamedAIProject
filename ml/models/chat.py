import os
os.environ["ADAPTER_PATH"] = r"C:\Users\vince\checkpoint-11368"

import torch
from model import model, tokenizer # runs model.py in inference mode

device = "cuda" if torch.cuda.is_available() else "cpu"

def ask(code, question="What is wrong with this code and why", max_new_tokens=256):
    prompt = f"### Code:\n{code}\n\n### Question:\n{question}\n\n### Answer:\n"
    input = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **input,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.pad_token_id,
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

TEST_MODE = False # Tests the model against a leetcode problem if True, else prompts user. Default: False

if __name__ == "__main__":
    if TEST_MODE :
        print(ask("def multiply(a, b)\n"
                  "    return a + b",
                  "I have to make a function that returns the product of two values (a and b). This is a wrong answer. What is "
                  "wrong and why?"))
    else:
        print("Camilla-0.1\n"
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