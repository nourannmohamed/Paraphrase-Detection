"""PAWS loading, validation and exploratory data-analysis helpers."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional

import pandas as pd

from .logging_utils import get_logger

logger = get_logger("data")

REQUIRED_COLUMNS = ["sentence1", "sentence2", "label"]
SPLITS = ("train", "validation", "test")


def validate_split(data: pd.DataFrame, split: str = "unknown") -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"{split} is missing columns: {missing}")
    result = data.copy()
    result["sentence1"] = result["sentence1"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    result["sentence2"] = result["sentence2"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    result["label"] = pd.to_numeric(result["label"], errors="raise").astype(int)
    if not result["label"].isin([0, 1]).all():
        raise ValueError(f"{split} contains labels outside {{0, 1}}")
    if (result[["sentence1", "sentence2"]] == "").any(axis=None):
        raise ValueError(f"{split} contains an empty sentence")
    return result


def load_local_splits(directory: str | Path) -> Dict[str, pd.DataFrame]:
    directory = Path(directory)
    logger.info("Loading local dataset splits from %s", directory)
    splits = {}
    for split in SPLITS:
        path = directory / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        splits[split] = validate_split(pd.read_csv(path), split)
        logger.info("Loaded %s split: %d rows", split, len(splits[split]))
    return splits


def load_paws(config: str = "labeled_final") -> Dict[str, pd.DataFrame]:
    """Load the official PAWS splits without changing their boundaries."""
    from datasets import load_dataset

    logger.info("Downloading/loading PAWS from Hugging Face: config=%s", config)
    dataset = load_dataset("google-research-datasets/paws", config)
    splits = {split: validate_split(dataset[split].to_pandas(), split) for split in SPLITS}
    logger.info("PAWS loaded: train=%d, validation=%d, test=%d", *(len(splits[name]) for name in SPLITS))
    return splits


def load_paws_or_local(local_directory: str | Path = "dataset/raw") -> Dict[str, pd.DataFrame]:
    """Prefer local official CSVs when present; otherwise download PAWS."""
    directory = Path(local_directory)
    if all((directory / f"{split}.csv").exists() for split in SPLITS):
        local = load_local_splits(directory)
        # Header-only placeholders are common in starter repositories. Do not
        # mistake them for a usable PAWS download; try the official loader.
        if all(len(data) > 0 for data in local.values()):
            logger.info("Using non-empty local dataset splits")
            return local
        logger.warning("Local dataset files are present but one or more splits are empty; trying official PAWS loader")
    return load_paws()


def canonical_pair(row: pd.Series) -> tuple[str, str]:
    pair = (row["sentence1"], row["sentence2"])
    return min(pair), max(pair)


def exploratory_summary(splits: Mapping[str, pd.DataFrame]) -> dict:
    """Return EDA values without plotting or modifying any split."""
    summary = {"splits": {}, "cross_split_duplicates": [], "high_overlap_examples": []}
    seen: dict[tuple[str, str], list[tuple[str, int]]] = {}
    for split, data in splits.items():
        lengths1 = data["sentence1"].str.split().str.len()
        lengths2 = data["sentence2"].str.split().str.len()
        overlap = data.apply(word_overlap, axis=1)
        summary["splits"][split] = {
            "rows": int(len(data)),
            "columns": list(data.columns),
            "missing_values": data[REQUIRED_COLUMNS].isna().sum().to_dict(),
            "duplicate_pairs": int(data.duplicated(["sentence1", "sentence2"]).sum()),
            "class_distribution": data["label"].value_counts().sort_index().to_dict(),
            "sentence_length": {
                "sentence1_mean": float(lengths1.mean()),
                "sentence2_mean": float(lengths2.mean()),
                "sentence1_max": int(lengths1.max()),
                "sentence2_max": int(lengths2.max()),
            },
            "word_overlap": {
                "mean": float(overlap.mean()),
                "by_label": overlap.groupby(data["label"]).mean().to_dict(),
            },
            "examples": data.head(3)[REQUIRED_COLUMNS].to_dict("records"),
        }
        for index, row in data.iterrows():
            seen.setdefault(canonical_pair(row), []).append((split, int(index)))
        high = data.loc[overlap.ge(0.8)].sort_values("label").head(10)
        summary["high_overlap_examples"].extend(
            [{**record, "split": split, "word_overlap": float(overlap.loc[index])} for index, record in high[REQUIRED_COLUMNS].to_dict("index").items()]
        )
    summary["cross_split_duplicates"] = [
        {"pair": pair, "locations": locations}
        for pair, locations in seen.items()
        if len({split for split, _ in locations}) > 1
    ]
    return summary


def word_overlap(row: pd.Series) -> float:
    left = set(str(row["sentence1"]).lower().split())
    right = set(str(row["sentence2"]).lower().split())
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def stratified_subset(data: pd.DataFrame, size: int, seed: int = 42) -> pd.DataFrame:
    """Create a reproducible stratified subset for quick debugging."""
    if size >= len(data):
        return data.copy()
    from sklearn.model_selection import train_test_split

    subset, _ = train_test_split(data, train_size=size, random_state=seed, stratify=data["label"])
    return subset.reset_index(drop=True)
