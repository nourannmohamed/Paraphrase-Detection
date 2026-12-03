"""Tokenize the cleaned PAWS splits using a training-only vocabulary."""

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
TOKENIZED_DIR = PROCESSED_DIR / "tokenized"
TOKENIZED_DIR.mkdir(exist_ok=True)

# This keeps punctuation as tokens and preserves the original word order.
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


def tokenize(sentence):
    return TOKEN_PATTERN.findall(sentence)


splits = {}
for split in ["train", "validation", "test"]:
    data = pd.read_csv(PROCESSED_DIR / f"{split}.csv")
    data["sentence1_tokens"] = data["sentence1"].map(tokenize)
    data["sentence2_tokens"] = data["sentence2"].map(tokenize)
    splits[split] = data

# Build the vocabulary from training sentences only.
word_counts = Counter()
for data in [splits["train"]]:
    for tokens in data["sentence1_tokens"]:
        word_counts.update(tokens)
    for tokens in data["sentence2_tokens"]:
        word_counts.update(tokens)

vocabulary = {"PAD": 0, "UNK": 1}
for word, _ in sorted(word_counts.items(), key=lambda item: (-item[1], item[0])):
    vocabulary[word] = len(vocabulary)

with (TOKENIZED_DIR / "vocabulary.json").open("w", encoding="utf-8") as file:
    json.dump(vocabulary, file, ensure_ascii=False, indent=2)


def sentence_ids(tokens):
    return [vocabulary.get(token, vocabulary["UNK"]) for token in tokens]


all_training_lengths = []
for column in ["sentence1_tokens", "sentence2_tokens"]:
    all_training_lengths.extend(len(tokens) for tokens in splits["train"][column])

# Keep 95% of training sequences whole and pad/truncate the rest consistently.
maximum_length = max(1, int(pd.Series(all_training_lengths).quantile(0.95, interpolation="higher")))
print(f"Vocabulary size: {len(vocabulary):,}")
print(f"Maximum sequence length (95th percentile of training data): {maximum_length}")

for split, data in splits.items():
    unknown_count = 0
    output = pd.DataFrame()
    output["sentence1_tokens"] = data["sentence1_tokens"].map(lambda tokens: " ".join(tokens))
    output["sentence2_tokens"] = data["sentence2_tokens"].map(lambda tokens: " ".join(tokens))

    for sentence_number in [1, 2]:
        token_column = f"sentence{sentence_number}_tokens"
        id_column = f"sentence{sentence_number}_ids"
        ids = []
        for tokens in data[token_column]:
            unknown_count += sum(token not in vocabulary for token in tokens)
            sequence = sentence_ids(tokens)[:maximum_length]
            sequence += [vocabulary["PAD"]] * (maximum_length - len(sequence))
            ids.append(" ".join(map(str, sequence)))
        output[id_column] = ids

    output["label"] = data["label"].astype(int).to_numpy()
    output.to_csv(TOKENIZED_DIR / f"{split}.csv", index=False)

    lengths = [len(tokens) for tokens in data["sentence1_tokens"]]
    lengths += [len(tokens) for tokens in data["sentence2_tokens"]]
    print(
        f"{split}: {len(data):,} rows, min length={min(lengths)}, "
        f"mean length={sum(lengths) / len(lengths):.2f}, max length={max(lengths)}, "
        f"unknown tokens={unknown_count:,}"
    )

with (TOKENIZED_DIR / "metadata.json").open("w", encoding="utf-8") as file:
    json.dump(
        {
            "pad_token": "PAD",
            "unk_token": "UNK",
            "pad_id": vocabulary["PAD"],
            "unk_id": vocabulary["UNK"],
            "max_sequence_length": maximum_length,
            "tokenizer": "regex: words and punctuation",
            "vocabulary_source": "training split only",
        },
        file,
        indent=2,
    )

print(f"Tokenized files and vocabulary saved in {TOKENIZED_DIR}")
