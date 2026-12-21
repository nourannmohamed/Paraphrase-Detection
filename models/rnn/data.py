"""Build RNN input from the complete official PAWS CSV splits.

The vocabulary and sequence-length cutoff are fitted on PAWS train only. The
test split is loaded only by the final evaluation command.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "dataset" / "raw"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)
REQUIRED_COLUMNS = ("sentence1", "sentence2", "label")


def tokenize(sentence: str) -> list[str]:
    return TOKEN_PATTERN.findall(sentence)


def read_raw_split(split: str) -> tuple[list[list[str]], list[list[str]], np.ndarray]:
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown PAWS split: {split}")
    path = RAW_DATA_DIR / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing official PAWS CSV: {path}")
    frame = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    if frame[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError(f"{path} contains missing text or labels; official rows are kept intact")

    sentence1 = frame["sentence1"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    sentence2 = frame["sentence2"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    if (sentence1.eq("") | sentence2.eq("")).any():
        raise ValueError(f"{path} contains an empty sentence")
    labels = pd.to_numeric(frame["label"], errors="raise").to_numpy(dtype=np.int64)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError(f"{path} contains labels outside {{0, 1}}")
    return (
        [tokenize(text) for text in sentence1.tolist()],
        [tokenize(text) for text in sentence2.tolist()],
        labels,
    )


def fit_vocabulary(
    sentence1: list[list[str]], sentence2: list[list[str]]
) -> tuple[dict[str, int], int]:
    counts: Counter[str] = Counter()
    lengths: list[int] = []
    for sequence in (*sentence1, *sentence2):
        counts.update(sequence)
        lengths.append(len(sequence))
    if not counts:
        raise ValueError("Cannot fit a vocabulary on empty training data")

    vocabulary = {"PAD": 0, "UNK": 1}
    for token, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        vocabulary[token] = len(vocabulary)
    max_length = max(1, int(pd.Series(lengths).quantile(0.95, interpolation="higher")))
    return vocabulary, max_length


def save_vocabulary(vocabulary: dict[str, int], max_length: int) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with (ARTIFACTS_DIR / "vocabulary.json").open("w", encoding="utf-8") as file:
        json.dump(vocabulary, file, ensure_ascii=False)
    metadata = {
        "pad_token": "PAD",
        "unk_token": "UNK",
        "pad_id": vocabulary["PAD"],
        "unk_id": vocabulary["UNK"],
        "max_sequence_length": max_length,
        "tokenizer": "regex: words and punctuation",
        "vocabulary_source": "official PAWS train split only",
        "length_cutoff_source": "95th percentile of official PAWS train sentence lengths",
    }
    with (ARTIFACTS_DIR / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)


def load_vocabulary() -> tuple[dict[str, int], dict[str, Any]]:
    with (ARTIFACTS_DIR / "vocabulary.json").open(encoding="utf-8") as file:
        vocabulary = json.load(file)
    with (ARTIFACTS_DIR / "metadata.json").open(encoding="utf-8") as file:
        metadata = json.load(file)
    return vocabulary, metadata


def _encode_sequences(
    sequences: list[list[str]], vocabulary: dict[str, int], max_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    pad_id, unknown_id = vocabulary["PAD"], vocabulary["UNK"]
    encoded: list[list[int]] = []
    lengths: list[int] = []
    for sequence in sequences:
        clipped = sequence[:max_length]
        if not clipped:
            raise ValueError("Encountered an empty token sequence")
        lengths.append(len(clipped))
        ids = [vocabulary.get(token, unknown_id) for token in clipped]
        ids.extend([pad_id] * (max_length - len(ids)))
        encoded.append(ids)
    return torch.tensor(encoded, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


class PairDataset(Dataset):
    def __init__(
        self,
        sentence1: list[list[str]],
        sentence2: list[list[str]],
        labels: np.ndarray,
        vocabulary: dict[str, int],
        max_length: int,
    ) -> None:
        if len(sentence1) != len(sentence2) or len(sentence1) != len(labels):
            raise ValueError("Sentence pairs and labels must have matching row counts")
        self.sentence1, self.length1 = _encode_sequences(sentence1, vocabulary, max_length)
        self.sentence2, self.length2 = _encode_sequences(sentence2, vocabulary, max_length)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return self.labels.numel()

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "sentence1": self.sentence1[index],
            "length1": self.length1[index],
            "sentence2": self.sentence2[index],
            "length2": self.length2[index],
            "label": self.labels[index],
        }


def load_train_validation() -> tuple[PairDataset, PairDataset, dict[str, int], dict[str, Any]]:
    train1, train2, train_labels = read_raw_split("train")
    validation1, validation2, validation_labels = read_raw_split("validation")
    vocabulary, max_length = fit_vocabulary(train1, train2)
    save_vocabulary(vocabulary, max_length)
    metadata = json.loads((ARTIFACTS_DIR / "metadata.json").read_text(encoding="utf-8"))
    return (
        PairDataset(train1, train2, train_labels, vocabulary, max_length),
        PairDataset(validation1, validation2, validation_labels, vocabulary, max_length),
        vocabulary,
        metadata,
    )


def load_test() -> tuple[PairDataset, dict[str, int], dict[str, Any]]:
    vocabulary, metadata = load_vocabulary()
    sentence1, sentence2, labels = read_raw_split("test")
    dataset = PairDataset(
        sentence1,
        sentence2,
        labels,
        vocabulary,
        int(metadata["max_sequence_length"]),
    )
    return dataset, vocabulary, metadata
