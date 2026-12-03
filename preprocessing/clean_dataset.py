"""Clean the official PAWS train, validation, and test splits."""

import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
REQUIRED_COLUMNS = ["sentence1", "sentence2", "label"]


for split in ["train", "validation", "test"]:
    input_path = RAW_DIR / f"{split}.csv"
    output_path = PROCESSED_DIR / f"{split}.csv"

    data = pd.read_csv(input_path)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(f"{input_path} is missing columns: {missing_columns}")

    # Keep only the shared columns required by every model.
    data = data[REQUIRED_COLUMNS].copy()

    # Remove missing values before converting the text columns to strings.
    data = data.dropna(subset=REQUIRED_COLUMNS)
    data["sentence1"] = data["sentence1"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    data["sentence2"] = data["sentence2"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()

    # Empty sentences are not useful training examples.
    data = data[(data["sentence1"] != "") & (data["sentence2"] != "")]

    # Convert labels and reject anything outside the binary PAWS labels.
    data["label"] = pd.to_numeric(data["label"], errors="raise").astype(int)
    if not data["label"].isin([0, 1]).all():
        raise ValueError(f"{input_path} contains labels other than 0 and 1")

    # Keep the first occurrence and preserve the original row order.
    data = data.drop_duplicates(subset=["sentence1", "sentence2"], keep="first")
    data.to_csv(output_path, index=False)

    print(f"{split}: saved {len(data):,} cleaned rows to {output_path}")
