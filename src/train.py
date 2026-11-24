import pandas as pd
from sklearn.model_selection import train_test_split
from trl import SFTConfig, SFTTrainer

from model import model, tokenizer
from CodeDataset import CodeDebugDataset

# --- 1. Split your data into train/test ---
df = pd.read_parquet("debug_explain_pairs.parquet")
train_df, test_df = train_test_split(df, test_size=0.1, random_state=42)
train_df.to_parquet("train_split.parquet")
test_df.to_parquet("test_split.parquet")

train_dataset = CodeDebugDataset("train_split.parquet", tokenizer)
test_dataset = CodeDebugDataset("test_split.parquet", tokenizer)

# --- 2. Training config ---
training_args = SFTConfig(
    output_dir="./checkpoints",
    num_train_epochs=3,                 # start lower than 25 — LLM fine-tunes overfit fast
    per_device_train_batch_size=1,       # 8GB VRAM is tight; raise only if it fits
    gradient_accumulation_steps=8,       # simulates a bigger batch without more VRAM
    learning_rate=2e-4,                  # LoRA typically uses a higher LR than full fine-tuning
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    bf16=True,                           # falls back fine if unsupported; try fp16=True instead if it errors
    report_to="none",
)

# --- 3. Trainer ---
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    processing_class=tokenizer,
)

trainer.train()

# --- 4. Save only the small LoRA adapter ---
model.save_pretrained("./final_adapter")
tokenizer.save_pretrained("./final_adapter")
print("Saved LoRA adapter to ./final_adapter")
