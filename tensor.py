from datasets import load_dataset
import pandas as pd

# Pulls the dataset from HuggingFace Hub (downloads + caches locally)
ds = load_dataset("Omarrran/50K_stackoverflow_qna_dataset_by_hnm", split="train")

df = ds.to_pandas()

# See what languages you actually have before committing to a split
print(df['tags'].str.split('|').explode().value_counts().head(30))

rows = []
for _, row in df.iterrows():
    code = f"{row['question_title']}\n\n{row['question_body']}"
    rows.append({
        "code": code,
        "question": "What is wrong with this code and why?",
        "explanation": row['answer_body'],
    })

out = pd.DataFrame(rows)
out.to_parquet("debug_explain_pairs.parquet")
print(f"Saved {len(out)} rows")