from pathlib import Path
from llama_cpp import Llama

MODEL_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "camilla-q4.gguf"

llm = Llama(model_path=str(MODEL_PATH), n_ctx=4096, n_threads=8, verbose=False)

def ask(code, question="What is wrong with this code and why?", max_tokens=256):
    prompt = f"### Code:\n{code}\n\n### Question:\n{question}\n\n### Answer:\n"
    out = llm(prompt, max_tokens=max_tokens, temperature=0.0,
              repeat_penalty=1.3, stop=["### "])
    return out["choices"][0]["text"].strip()

def get_code():
    choice = input("Load code from [f]ile or [p]aste it? ").strip().lower()
    if choice.startswith("f"):
        path = input("Path to the file: ").strip().strip('"')
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()
    print("Paste your code, then type 'EOF' on its own line and press Enter:")
    lines = []
    while True:
        line = input()
        if line.strip() == "EOF":
            break
        lines.append(line)
    return "\n".join(lines)

TEST_MODE = False  # quick self-test if True; interactive prompt if False

if __name__ == "__main__":
    if TEST_MODE:
        print(ask(
            "def multiply(a, b)\n"
                    "return a + b",
                  "I have to make a function that returns the product of two values (a and b). "
                  "This is a wrong answer. What is wrong and why? Respond in English."))
    else:
        print("Camilla-1.0\nAssists with programming and code.\nPress Ctrl+C to quit.\n")
        while True:
            try:
                code = get_code()
                question = input("\nYour question (leave blank for the default): ").strip() \
                           or "What is wrong with this code and why?"
                print("\nThinking...\n")
                print(ask(code, question))
                print("\n" + "-" * 50 + "\n")
            except KeyboardInterrupt:
                print("\nGoodbye.")
                break
            except FileNotFoundError:
                print("That file doesn't exist — try again.\n")