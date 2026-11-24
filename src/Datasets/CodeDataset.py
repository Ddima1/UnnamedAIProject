import pandas as pd
from torch.utils.data import Dataset

from transformers import AutoTokenizer


class CodeDebugDataset(Dataset):
    def __init__(self, data_file, tokenizer, max_length=2048):
        # columns: 'code', 'question', 'explanation'
        self.data = pd.read_parquet(data_file)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        prompt = (
            "### Code:\n"
            f"{row['code']}\n\n"
            "### Question:\n"
            f"{row['question']}\n\n"
            "### Answer:\n"
        )
        completion = f"{row['explanation']}"
        full_text = prompt + completion + self.tokenizer.eos_token

        encoded = self.tokenizer(
            full_text, truncation=True, max_length=self.max_length,
            padding="max_length", return_tensors="pt",
        )
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)

        prompt_len = len(self.tokenizer(prompt, truncation=True, max_length=self.max_length)["input_ids"])
        labels = input_ids.clone()
        labels[:prompt_len] = -100

        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
