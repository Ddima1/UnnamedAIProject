"""Prepare engineering and mathematics datasets for instruction fine-tuning.

This script downloads two Hugging Face datasets, converts their questions and
answers into tabular records, removes HTML markup from text fields, and writes
a single combined, deduplicated, shuffled dataset to a Parquet file.

Datasets:
    Engineering: ``bshada/engineering.stackexchange.com``
    Mathematics: ``prhegde/preference-data-math-stack-exchange``

Output file:
    ``data/engineering_math_combined.parquet``

The script uses the training split for both source datasets.
"""

import html
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = DATA_DIR / "engineering_math_combined.parquet"

print("Loading Engineering dataset")
eng_ds = load_dataset("bshada/engineering.stackexchange.com", split="train")
eng_df = eng_ds.to_pandas()
print(f"  Raw Engineering rows: {len(eng_df)}")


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
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


eng_rows = []
for _, row in eng_df.iterrows():
    question = f"{strip_html(row['Title'])}"
    eng_rows.append({
        "question": question,
        "answer": strip_html(row['Answer']),
    })
eng_out = pd.DataFrame(eng_rows)
print(f"  Prepared: {len(eng_out)} Engineering rows")

print("Loading Math dataset")
math_ds = load_dataset("prhegde/preference-data-math-stack-exchange", split="train")
math_df = math_ds.to_pandas()
print(f"  Raw Math rows: {len(math_df)}")

math_rows = []
for _, row in math_df.iterrows():
    question = f"{strip_html(row['question'])}"
    math_rows.append({
        "question": question,
        "answer": strip_html(row["chosen"]),
    })
math_out = pd.DataFrame(math_rows)
print(f"  Prepared: {len(math_out)} Math rows")

# Note to future self: train QLoRa on LaTeX math expressions as well.

print(f"Total engineering rows: {len(eng_out)}")
print(f"Total math rows: {len(math_out)}")

combined = pd.concat([eng_out, math_out], ignore_index=True)

before = len(combined)
combined = combined.drop_duplicates(subset=["question", "answer"])
print(f"Dropped {before - len(combined)} exact duplicate rows")

combined = combined[
    (combined["question"].str.strip() != "") & (combined["answer"].str.strip() != "")
    ]

combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

combined.to_parquet(OUTPUT_PATH)

print("\n== Final dataset ==")
print(f"Total rows: {len(combined)}")
print(f"Saved to {OUTPUT_PATH}")