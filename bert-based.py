# ===========================================
# BERT / RoBERTa baseline for 3 text classification tasks
# (title + abstract) -> (industry / application_area / method)
# ===========================================

import os
import re
import numpy as np
import pandas as pd
from dataclasses import dataclass

import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    set_seed,
)

# -------------------------
# 1) Config
# -------------------------
CSV_PATH = "updated_papers_final_datset.csv"
OUT_DIR = "./bert_baselines"
SEED = 42
TEST_SIZE = 0.2
MAX_LEN = 256

# Choose one:
# MODEL_NAME = "bert-base-uncased"
MODEL_NAME = "bert-base-cased"

TARGETS = ["industry", "application_area", "method"]

os.makedirs(OUT_DIR, exist_ok=True)
set_seed(SEED)

# -------------------------
# 2) Helpers
# -------------------------
def normalize_label(x: str) -> str:
    if pd.isna(x):
        return x
    x = str(x).strip().lower()
    x = re.sub(r"\s+", " ", x)
    x = x.replace("multi-method", "multimethod")
    x = x.replace("agent-based", "agent based")
    x = x.replace("discrete-event", "discrete event")
    x = x.replace("system-dynamics", "system dynamics")
    return x

def build_text(df: pd.DataFrame) -> pd.Series:
    title = df["title"].fillna("").astype(str)
    abstract = df["abstract"].fillna("").astype(str)
    return (title + " [SEP] " + abstract).str.replace(r"\s+", " ", regex=True).str.strip()

@dataclass
class SimpleDataset(torch.utils.data.Dataset):
    encodings: dict
    labels: np.ndarray

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]))
        return item

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, preds),
        "micro_precision": precision_score(
            labels, preds, average="micro", zero_division=0
        ),
        "micro_recall": recall_score(
            labels, preds, average="micro", zero_division=0
        ),
        "micro_f1": f1_score(
            labels, preds, average="micro", zero_division=0
        ),
    }

from collections import Counter
from sklearn.preprocessing import LabelEncoder

def collapse_rare_classes_list(y_list, min_count=2, other_label="__other__"):
    counts = Counter(y_list)
    return [lbl if counts[lbl] >= min_count else other_label for lbl in y_list]

def train_one_task(df: pd.DataFrame, target: str):
    d = df.dropna(subset=["text", target]).copy()
    d = d[d[target].astype(str).str.strip() != ""].copy()

    texts = d["text"].tolist()
    y_raw = d[target].astype(str).tolist()

    # ✅ collapse rare classes BEFORE label encoding
    y_raw = collapse_rare_classes_list(y_raw, min_count=2, other_label="__other__")

    # label encode
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    # stratified split now works
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        y,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y if len(np.unique(y)) > 1 else None,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    train_enc = tokenizer(X_train, truncation=True, max_length=MAX_LEN)
    test_enc = tokenizer(X_test, truncation=True, max_length=MAX_LEN)

    num_labels = len(le.classes_)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    train_enc = tokenizer(X_train, truncation=True, max_length=MAX_LEN)
    test_enc = tokenizer(X_test, truncation=True, max_length=MAX_LEN)

    train_ds = SimpleDataset(train_enc, y_train)
    test_ds = SimpleDataset(test_enc, y_test)

    num_labels = len(le.classes_)

    # training args
    task_out = os.path.join(OUT_DIR, f"{MODEL_NAME.replace('/', '_')}_{target}")
    args = TrainingArguments(
        output_dir=task_out,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        num_train_epochs=10,
        learning_rate=3e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        logging_steps=50,
        save_total_limit=2,
        seed=SEED,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        #eval_dataset=test_ds,
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate(test_ds)

    # Save model + tokenizer + label encoder
    trainer.save_model(task_out)
    tokenizer.save_pretrained(task_out)

    # persist label mapping
    mapping_path = os.path.join(task_out, "label_mapping.csv")
    pd.DataFrame({"label_id": range(num_labels), "label_name": le.classes_}).to_csv(mapping_path, index=False)

    print("\n" + "="*80)
    print(f"Task: {target}")
    print(f"Saved to: {task_out}")
    print("Best eval metrics:", metrics)
    print(f"Label mapping saved: {mapping_path}")

# -------------------------
# 3) Load data
# -------------------------
df = pd.read_csv(CSV_PATH, sep=";", encoding="utf-8", engine="python")

for tgt in TARGETS:
    df[tgt] = df[tgt].apply(normalize_label)

for c in TARGETS:
    print(f"\n=== Unique values in `{c}` ===")
    print(sorted(df[c].dropna().unique()))

df["text"] = build_text(df)

print("Rows:", len(df))
print("Columns:", list(df.columns))

# -------------------------
# 4) Train all 3 tasks
# -------------------------
for tgt in TARGETS:
    train_one_task(df, tgt)

print("\nDone. Models in:", OUT_DIR)
