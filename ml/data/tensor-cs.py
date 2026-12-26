"""Build a combined multi-language code-debugging instruction dataset.

The module loads source datasets from Hugging Face (StackOverflow Python, a C
Q&A set, and a 33-language syntax-error correction set), filters low-quality
examples, normalizes records into code/question/explanation fields,
deduplicates the combined data, and writes it as a Parquet file.
"""

import hashlib
import html
import random
import re
import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = DATA_DIR / "debug_explain_pairs_combined.parquet"

# Each row's question is one of the PROMPT_VARIANTS phrasings that GRPO and the SFT probe ask with,
# instead of the same sentence on every row, so the model learns to follow the question rather than
# ignore it. Seeded, and rows are built in dataset order, so a rebuild gives the same questions.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from debug_samples import get_prompt  # noqa: E402  (stdlib-only module)
QUESTION_RNG = random.Random(42)

print("Loading Python dataset")
py_ds = load_dataset("koutch/stackoverflow_python", split="train")
py_df = py_ds.to_pandas()
print(f"  Raw Python rows: {len(py_df)}")

py_df = py_df[(py_df["question_score"] >= 5) & (py_df["answer_score"] >= 5)]
print(f"  After quality filter: {len(py_df)}")


def strip_html(text):
    """Convert HTML to plain text: fence code blocks, keep line breaks, decode all entities.

    Args:
        text: Candidate text value.

    Returns:
        A stripped text string, or an empty string for non-string input.
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<pre[^>]*>\s*(?:<code[^>]*>)?(.*?)(?:</code>\s*)?</pre>",
                  lambda m: "\n```\n" + re.sub(r"<[^>]+>", "", m.group(1)).strip("\n") + "\n```\n",
                  text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"</?code[^>]*>", "`", text, flags=re.IGNORECASE)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</(?:p|div|li|h[1-6]|blockquote|tr)>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<li[^>]*>", "- ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)  # drop remaining tags like <p>, <a>, <strong>
    text = html.unescape(text)
    text = re.sub(r"\n{3,}", "\n\n", text)   # 🟢 at most one blank line in a row
    return text.strip()


py_rows = []
for _, row in py_df.iterrows():
    code = f"{strip_html(row['title'])}\n\n{strip_html(row['question_body'])}"
    py_rows.append({
        "code": code,
        "question": get_prompt(QUESTION_RNG),
        "explanation": strip_html(row["answer_body"]),
        "language": "python",
    })
py_out = pd.DataFrame(py_rows)
print(f"  Prepared: {len(py_out)} Python rows")

print("Loading C dataset")
c_ds = load_dataset("Mxode/StackOverflow-QA-C-Language-40k", split="train")
c_df = c_ds.to_pandas()
print(f"  Raw C rows: {len(c_df)}")

c_rows = []
for _, row in c_df.iterrows():
    c_rows.append({
        "code": row["question"],
        "question": get_prompt(QUESTION_RNG),
        "explanation": row["answer"],
        "language": "c",
    })
c_out = pd.DataFrame(c_rows)
print(f"  Prepared: {len(c_out)} C rows")

print("Loading multi-language syntax dataset")
syntax_ds = load_dataset("Gugu8/Code-Syntax-Expanded", split="train")
syntax_df = syntax_ds.to_pandas()
print(f"  Raw syntax rows: {len(syntax_df)}")

syntax_df = syntax_df[syntax_df["wrong_code"] != syntax_df["correct_code"]]

SYNTAX_SAMPLE = 60000  #  all ~5M would be untrainable on current hardware
if len(syntax_df) > SYNTAX_SAMPLE:
    syntax_df = syntax_df.sample(n=SYNTAX_SAMPLE, random_state=42)

syntax_rows = []
for _, row in syntax_df.iterrows():
    explanation = f"{row['explanation']}\n\nCorrected code:\n{row['correct_code']}"
    syntax_rows.append({
        "code": row["wrong_code"],
        "question": get_prompt(QUESTION_RNG),
        "explanation": explanation,
        "language": str(row["language"]).lower(),
    })
syntax_out = pd.DataFrame(syntax_rows)
print(f"  Prepared: {len(syntax_out)} syntax rows")

combined = pd.concat([py_out, c_out, syntax_out], ignore_index=True)


def trim_blank_edges(text):
    """Drop leading blank lines and trailing whitespace, keeping the first line's indentation.

    The C rows start with a newline; in an answer it merges with the prompt's final ":\n" into one
    ":\n\n" token, so those rows never contained the ":\n" token every real prompt ends with (and
    the prompt/answer boundary in train.py's label mask was off by one token). Only blank lines are
    removed at the start, because a syntax row's leading indentation can be the bug itself.
    """
    return re.sub(r"\A(?:[ \t]*\r?\n)+", "", str(text)).rstrip()


combined["code"] = combined["code"].map(trim_blank_edges)
combined["explanation"] = combined["explanation"].map(trim_blank_edges)

def row_hash(code, explanation):
    """Return a digest of a row's code and explanation with whitespace runs collapsed."""
    norm = " ".join(str(code).split()) + "\0" + " ".join(str(explanation).split())   # \0 keeps the two fields apart
    return hashlib.blake2b(norm.encode("utf-8"), digest_size=16).digest()   # 16-byte key

seen = set()
keep = []
for code, explanation in zip(combined["code"], combined["explanation"]):
    if not str(code).strip() or not str(explanation).strip():
        keep.append(False)
        continue
    h = row_hash(code, explanation)
    keep.append(h not in seen)
    seen.add(h)
before = len(combined)
combined = combined[keep]
print(f"Dropped {before - len(combined)} empty or duplicate rows (whitespace-insensitive)")

combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle so languages interleave

combined.to_parquet(OUTPUT_PATH)

print("\n== Final dataset ==")
print(combined["language"].value_counts())
print(f"Total rows: {len(combined)}")
print(f"Saved to {OUTPUT_PATH}")