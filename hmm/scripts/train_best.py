"""Train the selected pair-alignment HMM on official PAWS train only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from datasets import load_dataset

from paraphrase_hmm.config import DEFAULT_PATHS, HMMConfig
from paraphrase_hmm.data_loader import validate_split
from paraphrase_hmm.evaluate import evaluate_classifier, select_classification_threshold
from paraphrase_hmm.features.encoder import ObservationEncoder
from paraphrase_hmm.logging_utils import configure_logging, get_logger
from paraphrase_hmm.train import extract_sequences, train_from_sequences

logger = get_logger("best_pair_alignment_train")
MODEL_PATH = DEFAULT_PATHS.models / "v6_pair_alignment_hmm_candidate.pkl"
REPORT_PATH = DEFAULT_PATHS.results / "v6_pair_alignment_validation.json"


def load_official_split(split: str) -> pd.DataFrame:
    data = load_dataset("google-research-datasets/paws", "labeled_final", split=split)
    return validate_split(data.to_pandas(), split)


def main() -> None:
    configure_logging(DEFAULT_PATHS.root / "logs" / "best_pair_alignment_train.log", "INFO")
    logger.info("Loading official PAWS train and validation; the test split stays unopened")
    train = load_official_split("train")
    validation = load_official_split("validation")
    train_labels = train["label"].to_numpy(dtype=int)
    validation_labels = validation["label"].to_numpy(dtype=int)
    logger.info(
        "Loaded rows: train=%d labels=%s validation=%d",
        len(train),
        {str(label): int((train_labels == label).sum()) for label in (0, 1)},
        len(validation),
    )

    encoder = ObservationEncoder(sequence_mode="pair_alignment")
    encoder.event_max_symbols = 1024
    logger.info("Fitting event vocabulary on PAWS training pairs only")
    vocabulary_summary = encoder.fit_event_vocabulary(
        zip(train["sentence1"], train["sentence2"]),
        min_frequency=2,
        max_symbols=encoder.event_max_symbols,
        batch_size=256,
    )
    train_sequences = encoder.pop_fitted_training_sequences()
    validation_sequences = extract_sequences(
        validation, encoder, DEFAULT_PATHS.cache, progress=True
    )

    config = HMMConfig(
        n_states=5,
        n_iter=100,
        tol=1e-3,
        seed=42,
        class_prior_mode="equal",
        smoothing=1.0,
        classification_threshold=0.0,
        discriminative_epochs=0,
        discriminative_batch_size=256,
        discriminative_learning_rate=0.01,
        discriminative_regularization=0.01,
        discriminative_class_balance=False,
    )
    model = train_from_sequences(train_sequences, train_labels.tolist(), config, encoder)
    history = model.fine_tune_discriminatively(
        train_sequences, train_labels.tolist(), epochs=3
    )
    threshold = select_classification_threshold(
        model, validation_sequences, validation_labels, objective="macro_f1"
    )
    metrics, _ = evaluate_classifier(
        model,
        validation_sequences,
        validation_labels,
        classification_threshold=threshold["threshold"],
    )
    model.classification_threshold = float(threshold["threshold"])
    parser_cache = getattr(model.encoder.parser, "_cache", None)
    if parser_cache is not None:
        parser_cache.clear()
    model.save(MODEL_PATH)

    report = {
        "experiment": "Richer pair-alignment categorical HMM",
        "datasets": {
            "train": "google-research-datasets/paws/labeled_final/train",
            "validation": "google-research-datasets/paws/labeled_final/validation",
        },
        "test_split_loaded_or_used": False,
        "label_meanings": {"0": "Not Paraphrase", "1": "Paraphrase"},
        "training_rows": int(len(train)),
        "training_label_counts": {
            "0": int((train_labels == 0).sum()),
            "1": int((train_labels == 1).sum()),
        },
        "validation_rows": int(len(validation)),
        "encoder": {
            "sequence_mode": encoder.sequence_mode,
            "vocabulary_fit_on": "training pairs only",
            "vocabulary_summary": vocabulary_summary,
            "max_symbols": encoder.event_max_symbols,
        },
        "hmm_config": {
            "n_states": config.n_states,
            "n_iter": config.n_iter,
            "seed": config.seed,
            "discriminative_epochs": 3,
            "class_balanced_loss": config.discriminative_class_balance,
        },
        "pair_alignment": {
            "model": "models/v6_pair_alignment_hmm_candidate.pkl",
            "threshold_selection": threshold,
            "validation_metrics": metrics,
            "training_history": history,
        },
        "test_set_touched": False,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    logger.info(
        "Validation results: accuracy=%.4f macro_f1=%.4f threshold=%.8f",
        metrics["accuracy"],
        metrics["macro_f1"],
        threshold["threshold"],
    )
    logger.info("Saved model=%s report=%s", MODEL_PATH, REPORT_PATH)


if __name__ == "__main__":
    main()
