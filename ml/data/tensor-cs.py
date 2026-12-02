"""Build a combined Python and C code-debugging instruction dataset.

The module loads source datasets from Hugging Face, filters low-quality Python
examples, normalizes records into code/question/explanation fields,
deduplicates the combined data, and writes it as a Parquet file.
"""

import re
from pathlib import Path  # 🟢 Added so the output path can be resolved to a fixed project-relative location instead of the current working directory.

import pandas as pd
from datasets import load_dataset

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = DATA_DIR / "debug_explain_pairs_combined.parquet"

print("Loading Python dataset")
py_ds = load_dataset("koutch/stackoverflow_python", split="train")
py_df = py_ds.to_pandas()
print(f"  Raw Python rows: {len(py_df)}")

py_df = py_df[(py_df["question_score"] >= 5) & (py_df["answer_score"] >= 5)]
print(f"  After quality filter: {len(py_df)}")


def strip_html(text):
    """Remove HTML markup and decode common character entities.

    Args:
        text: Candidate text value.

    Returns:
        A stripped text string, or an empty string for non-string input.
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", "", text)  # drop tags like <p>, <code>, <pre>
    text = text.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    return text.strip()


py_rows = []
for _, row in py_df.iterrows():
    code = f"{strip_html(row['title'])}\n\n{strip_html(row['question_body'])}"
    py_rows.append({
        "code": code,
        "question": "What is wrong with this code and why?",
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
        "question": "What is wrong with this code and why?",
        "explanation": row["answer"],
        "language": "c",
    })
c_out = pd.DataFrame(c_rows)
print(f"  Prepared: {len(c_out)} C rows")

combined = pd.concat([py_out, c_out], ignore_index=True)

before = len(combined)
combined = combined.drop_duplicates(subset=["code", "explanation"])
print(f"Dropped {before - len(combined)} exact duplicate rows")

combined = combined[
    (combined["code"].str.strip() != "") & (combined["explanation"].str.strip() != "")
    ]

combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle so languages interleave

combined.to_parquet(OUTPUT_PATH)

print("\n== Final dataset ==")
print(combined["language"].value_counts())
print(f"Total rows: {len(combined)}")
print(f"Saved to {OUTPUT_PATH}")