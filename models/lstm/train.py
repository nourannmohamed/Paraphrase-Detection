"""Train and evaluate the LSTM paraphrase model on the tokenized PAWS splits.

Needs glove.6B.300d.txt in models/lstm/assets/ (https://nlp.stanford.edu/projects/glove/).
Run from the project root:  python models/lstm/train.py
"""

import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from embeddings import load_glove_matrix
from model import LSTMParaphraseModel


LSTM_DIR = Path(__file__).resolve().parent
TOKENIZED_DIR = LSTM_DIR.parents[1] / "dataset" / "processed" / "tokenized"
GLOVE_PATH = LSTM_DIR / "assets" / "glove.6B.300d.txt"
MODEL_PATH = LSTM_DIR / "lstm_model.pt"
RESULTS_PATH = LSTM_DIR / "lstm_results.csv"

BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 1e-3
PATIENCE = 2              # early stopping: stop after 2 epochs without validation improvement
FREEZE_EMBEDDINGS = True  # keep GloVe vectors fixed; set False to fine-tune them
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42


def load_split(split):
    """Read a tokenized CSV and return it as a TensorDataset."""
    data = pd.read_csv(TOKENIZED_DIR / f"{split}.csv")
    s1 = torch.tensor([list(map(int, ids.split())) for ids in data["sentence1_ids"]])
    s2 = torch.tensor([list(map(int, ids.split())) for ids in data["sentence2_ids"]])
    labels = torch.tensor(data["label"].values, dtype=torch.float)
    return TensorDataset(s1, s2, labels)


def evaluate(model, loader, loss_fn):
    """Return loss, accuracy and F1 score on a data loader."""
    model.eval()
    total_loss, tp, fp, fn, correct, count = 0.0, 0, 0, 0, 0, 0
    with torch.no_grad():
        for s1, s2, labels in loader:
            s1, s2, labels = s1.to(DEVICE), s2.to(DEVICE), labels.to(DEVICE)
            logits = model(s1, s2)
            total_loss += loss_fn(logits, labels).item() * len(labels)

            predictions = (torch.sigmoid(logits) >= 0.5).float()
            correct += (predictions == labels).sum().item()
            tp += ((predictions == 1) & (labels == 1)).sum().item()
            fp += ((predictions == 1) & (labels == 0)).sum().item()
            fn += ((predictions == 0) & (labels == 1)).sum().item()
            count += len(labels)

    f1 = 2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0
    return total_loss / count, correct / count, f1


def main():
    torch.manual_seed(SEED)
    print(f"Using device: {DEVICE}")

    with (TOKENIZED_DIR / "vocabulary.json").open(encoding="utf-8") as file:
        vocabulary = json.load(file)
    embedding_matrix = load_glove_matrix(vocabulary, GLOVE_PATH, pad_id=vocabulary["PAD"])

    train_loader = DataLoader(load_split("train"), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(load_split("validation"), batch_size=BATCH_SIZE)
    test_loader = DataLoader(load_split("test"), batch_size=BATCH_SIZE)

    model = LSTMParaphraseModel(embedding_matrix, pad_id=vocabulary["PAD"],
                                freeze_embeddings=FREEZE_EMBEDDINGS).to(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    results = []  # one row per epoch, plus a final test row
    best_val_accuracy, best_epoch = 0.0, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for s1, s2, labels in train_loader:
            s1, s2, labels = s1.to(DEVICE), s2.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            loss = loss_fn(model(s1, s2), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # keeps LSTM gradients stable
            optimizer.step()
            total_loss += loss.item() * len(labels)

        train_loss = total_loss / len(train_loader.dataset)
        val_loss, val_accuracy, val_f1 = evaluate(model, val_loader, loss_fn)
        print(
            f"Epoch {epoch}: train loss={train_loss:.4f}, val loss={val_loss:.4f}, "
            f"val acc={val_accuracy:.4f}, val F1={val_f1:.4f}"
        )
        results.append({"split": "validation", "epoch": epoch, "train_loss": train_loss,
                        "loss": val_loss, "accuracy": val_accuracy, "f1": val_f1})

        # Keep the model that does best on the validation set.
        if val_accuracy > best_val_accuracy:
            best_val_accuracy, best_epoch = val_accuracy, epoch
            torch.save(model.state_dict(), MODEL_PATH)
        elif epoch - best_epoch >= PATIENCE:
            print(f"Early stopping: no improvement since epoch {best_epoch}")
            break

    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    test_loss, test_accuracy, test_f1 = evaluate(model, test_loader, loss_fn)
    print(f"Test: loss={test_loss:.4f}, acc={test_accuracy:.4f}, F1={test_f1:.4f}")

    # The test row uses the best model, so its epoch is the best validation epoch.
    results.append({"split": "test", "epoch": best_epoch, "train_loss": None,
                    "loss": test_loss, "accuracy": test_accuracy, "f1": test_f1})
    pd.DataFrame(results).round(4).to_csv(RESULTS_PATH, index=False)
    print(f"Results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
