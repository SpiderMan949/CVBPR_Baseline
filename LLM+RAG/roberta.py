import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import (
    RobertaTokenizerFast,
    RobertaForSequenceClassification,
    AdamW,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm
from evaluate import compute_metrics, print_metrics
from config import (
    ROBERTA_MODEL_NAME, ROBERTA_LR, ROBERTA_WEIGHT_DECAY,
    ROBERTA_EPOCHS, ROBERTA_BATCH_SIZE, ROBERTA_MAX_LEN,
    ROBERTA_OUTPUT_DIR
)


class BugReportDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=ROBERTA_MAX_LEN):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def train_roberta(train_df, col_text="text", col_label="label"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[RoBERTa] Device: {device}")

    tokenizer = RobertaTokenizerFast.from_pretrained(ROBERTA_MODEL_NAME)
    model = RobertaForSequenceClassification.from_pretrained(
        ROBERTA_MODEL_NAME, num_labels=2
    ).to(device)

    dataset = BugReportDataset(train_df[col_text], train_df[col_label], tokenizer)
    loader = DataLoader(dataset, batch_size=ROBERTA_BATCH_SIZE, shuffle=True)

    optimizer = AdamW(
        model.parameters(),
        lr=ROBERTA_LR,
        weight_decay=ROBERTA_WEIGHT_DECAY
    )
    total_steps = len(loader) * ROBERTA_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )

    model.train()
    for epoch in range(ROBERTA_EPOCHS):
        total_loss = 0
        for batch in tqdm(loader, desc=f"Epoch {epoch + 1}/{ROBERTA_EPOCHS}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()
        avg_loss = total_loss / len(loader)
        print(f"  Epoch {epoch + 1} avg loss: {avg_loss:.4f}")

    os.makedirs(ROBERTA_OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(ROBERTA_OUTPUT_DIR)
    tokenizer.save_pretrained(ROBERTA_OUTPUT_DIR)
    print(f"[RoBERTa] Model saved to {ROBERTA_OUTPUT_DIR}")
    return model, tokenizer


def evaluate_roberta(test_df, model=None, tokenizer=None,
                     col_text="text", col_label="label") -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model is None or tokenizer is None:
        tokenizer = RobertaTokenizerFast.from_pretrained(ROBERTA_OUTPUT_DIR)
        model = RobertaForSequenceClassification.from_pretrained(
            ROBERTA_OUTPUT_DIR
        ).to(device)

    dataset = BugReportDataset(test_df[col_text], test_df[col_label], tokenizer)
    loader = DataLoader(dataset, batch_size=ROBERTA_BATCH_SIZE)

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating RoBERTa"):
            labels_batch = batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels_batch.numpy())

    metrics = compute_metrics(all_labels, all_preds)
    print_metrics("RoBERTa (fine-tuned)", metrics)
    return metrics


if __name__ == "__main__":
    from data_loader import get_data

    train_df, test_df, _ = get_data()

    model, tokenizer = train_roberta(train_df)
    evaluate_roberta(test_df, model, tokenizer)
