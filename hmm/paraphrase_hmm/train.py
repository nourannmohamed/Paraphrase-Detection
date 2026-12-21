"""Sequence caching, model training and staged validation search."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Iterable, Optional

import numpy as np

from .config import DEFAULT_PATHS, DEFAULT_SEEDS, FeatureConfig, HMMConfig
from .data_loader import SPLITS, load_paws_or_local, stratified_subset
from .features.encoder import ObservationEncoder
from .hmm_classifier import HMMParaphraseClassifier
from .logging_utils import configure_logging, get_logger

logger = get_logger("train")


def sequence_cache_key(data, feature_config: FeatureConfig, enabled_ids: Optional[set[int]] = None, resource_tag: str | None = None) -> str:
    payload = json.dumps({"rows": data[["sentence1", "sentence2"]].astype(str).values.tolist(), "feature_config": feature_config.__dict__, "enabled_ids": sorted(enabled_ids) if enabled_ids is not None else None, "resource_tag": resource_tag}, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:20]


def extract_sequences(data, encoder: ObservationEncoder, cache_dir: str | Path | None = None, enabled_ids: Optional[set[int]] = None, progress: bool = True) -> list[list[int]]:
    started = perf_counter()
    logger.info("Extracting observations for %d sentence pairs", len(data))
    cache_path = None
    if cache_dir is not None:
        resource_tag = f"{getattr(encoder.parser, 'model_name', 'unknown')}|vectors={getattr(encoder.parser, 'nlp', None) is not None and getattr(encoder.parser, 'model_name', '') == 'en_core_web_md'}|wordnet=v3-roles"
        if getattr(encoder, "sequence_mode", "flat") in {
            "pair_events", "pair_alignment", "pair_attention"
        }:
            resource_tag += f"|encoder={encoder.cache_fingerprint}"
        cache_path = Path(cache_dir) / f"sequences_{sequence_cache_key(data, encoder.config, enabled_ids, resource_tag)}.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_path.exists():
            sequences = json.loads(cache_path.read_text(encoding="utf-8"))
            encoder.last_extraction_seconds = perf_counter() - started
            logger.info("Sequence cache hit: %s (%d sequences, %.2fs)", cache_path, len(sequences), encoder.last_extraction_seconds)
            return sequences
        logger.info("Sequence cache miss: %s", cache_path)
    encoded = encoder.encode_many(zip(data["sentence1"], data["sentence2"]), enabled_ids=enabled_ids, progress=progress)
    sequences = [item.observation_ids for item in encoded]
    if cache_path is not None:
        cache_path.write_text(json.dumps(sequences), encoding="utf-8")
    encoder.last_extraction_seconds = perf_counter() - started
    logger.info("Observation extraction complete: %d sequences, mean length=%.2f, duration=%.2fs", len(sequences), sum(map(len, sequences)) / max(len(sequences), 1), encoder.last_extraction_seconds)
    return sequences


def train_from_sequences(
    sequences: list[list[int]],
    labels: Iterable[int],
    config: HMMConfig | None = None,
    encoder: ObservationEncoder | None = None,
) -> HMMParaphraseClassifier:
    return HMMParaphraseClassifier(config or HMMConfig(), encoder=encoder).fit(sequences, labels)


def validation_macro_f1(model, sequences, labels) -> float:
    from sklearn.metrics import f1_score

    predictions = [model.predict_sequence(sequence)["prediction"] for sequence in sequences]
    return float(f1_score(labels, predictions, average="macro", zero_division=0))


def staged_hyperparameter_search(train_data, validation_data, encoder: ObservationEncoder | None = None, hidden_states=(2, 3, 5, 8, 10, 15), seeds=DEFAULT_SEEDS, cache_dir=DEFAULT_PATHS.cache, top_k: int = 3) -> list[dict]:
    """Search on validation only: all states with seed 42, then finalists across seeds."""
    encoder = encoder or ObservationEncoder()
    hidden_states = list(hidden_states)
    seeds = list(seeds)
    logger.info("Starting staged hyperparameter search: states=%s seeds=%s top_k=%d", hidden_states, seeds, top_k)
    train_sequences = extract_sequences(train_data, encoder, cache_dir)
    validation_sequences = extract_sequences(validation_data, encoder, cache_dir)
    results = []
    first_pass = []
    for n_states in hidden_states:
        logger.info("Search stage 1: training n_states=%d seed=%d", n_states, seeds[0])
        model = train_from_sequences(train_sequences, train_data["label"].tolist(), HMMConfig(n_states=n_states, seed=seeds[0]))
        score = validation_macro_f1(model, validation_sequences, validation_data["label"].tolist())
        logger.info("Search result: n_states=%d seed=%d validation_macro_f1=%.4f", n_states, seeds[0], score)
        first_pass.append((score, n_states, seeds[0]))
        results.append({"n_states": n_states, "seed": seeds[0], "validation_macro_f1": score, "stage": 1})
    for _, n_states, _ in sorted(first_pass, reverse=True)[:top_k]:
        for seed in seeds[1:]:
            logger.info("Search stage 2: training n_states=%d seed=%d", n_states, seed)
            model = train_from_sequences(train_sequences, train_data["label"].tolist(), HMMConfig(n_states=n_states, seed=seed))
            score = validation_macro_f1(model, validation_sequences, validation_data["label"].tolist())
            logger.info("Search result: n_states=%d seed=%d validation_macro_f1=%.4f", n_states, seed, score)
            results.append({"n_states": n_states, "seed": seed, "validation_macro_f1": score, "stage": 2})
    return results


def select_stable_configuration(results: list[dict]) -> dict:
    if not results:
        raise ValueError("No search results")
    grouped = {}
    for row in results:
        grouped.setdefault(row["n_states"], []).append(row["validation_macro_f1"])
    return max(({"n_states": state, "mean_validation_macro_f1": float(np.mean(scores)), "std_validation_macro_f1": float(np.std(scores))} for state, scores in grouped.items()), key=lambda row: (row["mean_validation_macro_f1"], -row["std_validation_macro_f1"]))


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Use a small reproducible stratified subset")
    parser.add_argument("--states", type=int, default=5)
    parser.add_argument("--log-file", default="logs/train.log", help="Write progress logs to this file")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()
    configure_logging(args.log_file, args.log_level)
    logger.info("Training run started: quick=%s states=%d", args.quick, args.states)
    splits = load_paws_or_local()
    if args.quick:
        splits = {name: stratified_subset(data, min(500, len(data))) for name, data in splits.items()}
    encoder = ObservationEncoder()
    train_sequences = extract_sequences(splits["train"], encoder, DEFAULT_PATHS.cache)
    model = train_from_sequences(train_sequences, splits["train"]["label"].tolist(), HMMConfig(n_states=args.states))
    model.save(DEFAULT_PATHS.models / "hmm_v4.pkl")
    logger.info("Saved model to %s", DEFAULT_PATHS.models / "hmm_v4.pkl")
    print(f"saved model to {DEFAULT_PATHS.models / 'hmm_v4.pkl'}")


if __name__ == "__main__":
    main()
