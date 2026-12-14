"""Evaluate the saved LSTM model (lstm_model.pt) on the test split, without training.

Run from the project root:  python models/lstm/test.py
"""

import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import LSTMParaphraseModel
from train import BATCH_SIZE, DEVICE, MODEL_PATH, TOKENIZED_DIR, evaluate, load_split


def main():
    print(f"Using device: {DEVICE}")
    with (TOKENIZED_DIR / "vocabulary.json").open(encoding="utf-8") as file:
        vocabulary = json.load(file)

    # The saved weights already include the GloVe embeddings, so a placeholder matrix
    # of the right shape is enough here; load_state_dict overwrites it.
    model = LSTMParaphraseModel(torch.zeros(len(vocabulary), 300), pad_id=vocabulary["PAD"]).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))

    test_loader = DataLoader(load_split("test"), batch_size=BATCH_SIZE)
    test_loss, test_accuracy, test_f1 = evaluate(model, test_loader, nn.BCEWithLogitsLoss())
    print(f"Test: loss={test_loss:.4f}, acc={test_accuracy:.4f}, F1={test_f1:.4f}")


if __name__ == "__main__":
    main()
