"""Data loading for the shared, pre-tokenized PAWS dataset."""

import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from . import config


def _read_ids(value):
    """Read one space-separated padded ID sequence from a CSV cell."""
    return [int(token) for token in str(value).split()]


def _load_metadata():
    with config.METADATA_PATH.open(encoding="utf-8") as file:
        metadata = json.load(file)
    with config.VOCABULARY_PATH.open(encoding="utf-8") as file:
        vocabulary = json.load(file)
    return metadata, vocabulary


class ParaphraseDataset(Dataset):
    """Tensor dataset containing aligned sentence pairs and labels."""

    def __init__(self, csv_path: Path):
        data = pd.read_csv(csv_path)
        required_columns = ["sentence1_ids", "sentence2_ids", "label"]
        missing = [column for column in required_columns if column not in data.columns]
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {missing}")

        sentence1 = torch.tensor(data["sentence1_ids"].map(_read_ids).tolist(), dtype=torch.long)
        sentence2 = torch.tensor(data["sentence2_ids"].map(_read_ids).tolist(), dtype=torch.long)
        labels = torch.tensor(data["label"].astype(int).to_numpy(), dtype=torch.long)

        if sentence1.shape != sentence2.shape:
            raise ValueError("Sentence pair tensors must have the same shape")
        if not torch.all((labels == 0) | (labels == 1)):
            raise ValueError("Labels must be binary: 0 or 1")

        self.sentence1 = sentence1
        self.sentence2 = sentence2
        self.labels = labels
        self.lengths1 = (sentence1 != config.PAD_ID).sum(dim=1).clamp(min=1)
        self.lengths2 = (sentence2 != config.PAD_ID).sum(dim=1).clamp(min=1)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "sentence1": self.sentence1[index],
            "sentence2": self.sentence2[index],
            "length1": self.lengths1[index],
            "length2": self.lengths2[index],
            "label": self.labels[index],
        }


def load_datasets():
    """Load all official splits without rebuilding or changing the vocabulary."""
    metadata, vocabulary = _load_metadata()
    datasets = {
        "train": ParaphraseDataset(config.TRAIN_DATA_PATH),
        "validation": ParaphraseDataset(config.VALIDATION_DATA_PATH),
        "test": ParaphraseDataset(config.TEST_DATA_PATH),
    }
    return datasets, metadata, vocabulary


def create_dataloader(dataset, shuffle):
    return DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=shuffle,
        num_workers=config.NUM_WORKERS,
    )
