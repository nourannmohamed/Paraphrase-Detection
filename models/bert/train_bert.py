"""Fine-tune bert-base-uncased on the cleaned PAWS splits.

Reads the cleaned sentence pairs written by preprocessing/clean_dataset.py
(dataset/processed/*.csv). The regex-tokenized files used by the GRU are not used,
because BERT needs its own WordPiece tokenizer and vocabulary.

Each example is fed to BERT as one pair: [CLS] sentence1 [SEP] sentence2 [SEP],
with token type ids marking the two sentences and an attention mask hiding padding.
Labels: 0 = not paraphrase, 1 = paraphrase.
"""

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "dataset" / "processed"
OUTPUT_DIR = Path(__file__).resolve().parent
MODEL_DIR = OUTPUT_DIR / "best_model"            # best checkpoint + tokenizer (not in git)
RESULTS_PATH = OUTPUT_DIR / "bert_results.csv"
METRICS_PATH = OUTPUT_DIR / "bert_test_metrics.json"

MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 16
EPOCHS = 4           # upper limit; early stopping can end training sooner
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1   # linear warmup over the first 10% of steps, then linear decay to 0
MAX_GRAD_NORM = 1.0  # gradient clipping
MAX_LENGTH = 128     # max tokens per pair; batches are padded only to their longest pair
PATIENCE = 1         # early stopping: stop after 1 epoch without validation improvement
LOG_EVERY = 500      # print training loss every N steps
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42  # fixed seed so runs can be repeated and compared


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split(split, tokenizer):
    """Read a cleaned CSV and tokenize every row as a sentence pair (no padding yet)."""
    data = pd.read_csv(DATA_DIR / f"{split}.csv")
    encodings = tokenizer(
        data["sentence1"].tolist(),
        data["sentence2"].tolist(),
        truncation=True,
        max_length=MAX_LENGTH,
    )
    labels = data["label"].astype(int).tolist()
    # One dict per example: input_ids, token_type_ids, attention_mask, labels.
    return [
        {key: encodings[key][i] for key in encodings} | {"labels": labels[i]}
        for i in range(len(labels))
    ]


def compute_metrics(labels, predictions):
    """Accuracy, precision, recall, F1 (positive class = paraphrase) and confusion matrix."""
    labels, predictions = np.array(labels), np.array(predictions)
    tn = int(((predictions == 0) & (labels == 0)).sum())
    fp = int(((predictions == 1) & (labels == 0)).sum())
    fn = int(((predictions == 0) & (labels == 1)).sum())
    tp = int(((predictions == 1) & (labels == 1)).sum())
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {
        "accuracy": (tp + tn) / len(labels),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        # rows = actual label, columns = predicted label: [[TN, FP], [FN, TP]]
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def evaluate(model, loader, loss_fn):
    """Return the average loss and all metrics on a data loader."""
    model.eval()
    total_loss, all_labels, all_predictions = 0.0, [], []
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(DEVICE) for key, value in batch.items()}
            labels = batch.pop("labels")
            logits = model(**batch).logits
            total_loss += loss_fn(logits, labels).item() * len(labels)
            all_labels.extend(labels.tolist())
            all_predictions.extend(logits.argmax(dim=1).tolist())

    metrics = compute_metrics(all_labels, all_predictions)
    metrics["loss"] = total_loss / len(all_labels)
    return metrics


def main():
    set_seed(SEED)
    print(f"Using device: {DEVICE}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    collator = DataCollatorWithPadding(tokenizer)  # pads each batch + builds attention masks

    train_loader = DataLoader(load_split("train", tokenizer), batch_size=BATCH_SIZE,
                              shuffle=True, collate_fn=collator)
    val_loader = DataLoader(load_split("validation", tokenizer), batch_size=BATCH_SIZE * 2,
                            collate_fn=collator)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()

    # Standard BERT fine-tuning: no weight decay on biases and LayerNorm weights.
    no_decay = ["bias", "LayerNorm.weight"]
    parameter_groups = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": WEIGHT_DECAY},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(parameter_groups, lr=LEARNING_RATE)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(WARMUP_RATIO * total_steps), num_training_steps=total_steps
    )

    results = []  # one row per epoch, plus a final test row
    best_val_accuracy, best_epoch = 0.0, 0
    start_time = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = {key: value.to(DEVICE) for key, value in batch.items()}
            labels = batch.pop("labels")

            optimizer.zero_grad()
            loss = loss_fn(model(**batch).logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(labels)

            if step % LOG_EVERY == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)}: loss={loss.item():.4f}")

        train_loss = total_loss / len(train_loader.dataset)
        val = evaluate(model, val_loader, loss_fn)
        print(
            f"Epoch {epoch}: train loss={train_loss:.4f}, val loss={val['loss']:.4f}, "
            f"val acc={val['accuracy']:.4f}, val P={val['precision']:.4f}, "
            f"val R={val['recall']:.4f}, val F1={val['f1']:.4f}"
        )
        results.append({"split": "validation", "epoch": epoch, "train_loss": train_loss,
                        "loss": val["loss"], "accuracy": val["accuracy"],
                        "precision": val["precision"], "recall": val["recall"], "f1": val["f1"]})

        # Keep the model that does best on the validation set.
        if val["accuracy"] > best_val_accuracy:
            best_val_accuracy, best_epoch = val["accuracy"], epoch
            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)
            print(f"  saved best model to {MODEL_DIR}")
        elif epoch - best_epoch >= PATIENCE:
            # Early stopping: validation accuracy has not improved for PATIENCE epochs.
            print(f"Early stopping: no improvement since epoch {best_epoch}")
            break

    training_seconds = time.perf_counter() - start_time

    # The test set is used only once, after training, on the best checkpoint.
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE)
    test_loader = DataLoader(load_split("test", tokenizer), batch_size=BATCH_SIZE * 2,
                             collate_fn=collator)
    test = evaluate(model, test_loader, loss_fn)
    print(
        f"Test: loss={test['loss']:.4f}, acc={test['accuracy']:.4f}, P={test['precision']:.4f}, "
        f"R={test['recall']:.4f}, F1={test['f1']:.4f}"
    )
    print(f"Test confusion matrix [[TN, FP], [FN, TP]]: {test['confusion_matrix']}")

    # The test row uses the best model, so its epoch is the best validation epoch.
    results.append({"split": "test", "epoch": best_epoch, "train_loss": None,
                    "loss": test["loss"], "accuracy": test["accuracy"],
                    "precision": test["precision"], "recall": test["recall"], "f1": test["f1"]})
    pd.DataFrame(results).round(4).to_csv(RESULTS_PATH, index=False)

    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "model": MODEL_NAME,
                "best_epoch": best_epoch,
                "best_validation_accuracy": best_val_accuracy,
                "test": test,
                "test_examples": len(test_loader.dataset),
                "training_seconds": round(training_seconds, 1),
                "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
                "hyperparameters": {
                    "batch_size": BATCH_SIZE,
                    "epochs_max": EPOCHS,
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "warmup_ratio": WARMUP_RATIO,
                    "max_grad_norm": MAX_GRAD_NORM,
                    "max_length": MAX_LENGTH,
                    "patience": PATIENCE,
                    "seed": SEED,
                },
            },
            file,
            indent=2,
        )
    print(f"Results saved to {RESULTS_PATH} and {METRICS_PATH}")


if __name__ == "__main__":
    main()
