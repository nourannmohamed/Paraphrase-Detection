"""Train and compare a soft-attention event HMM on official PAWS splits.

The official test split is not loaded. Vocabulary fitting and threshold
selection use training pairs and validation labels, respectively.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from paraphrase_hmm.config import DEFAULT_PATHS, HMMConfig
from paraphrase_hmm.data_loader import validate_split
from paraphrase_hmm.evaluate import evaluate_classifier, select_classification_threshold
from paraphrase_hmm.features.encoder import ObservationEncoder
from paraphrase_hmm.hmm_classifier import HMMParaphraseClassifier
from paraphrase_hmm.logging_utils import configure_logging, get_logger
from paraphrase_hmm.train import extract_sequences, train_from_sequences

logger = get_logger("pair_attention_experiment")

BASELINE_PATH = DEFAULT_PATHS.models / "v6_pair_alignment_hmm_candidate.pkl"
BASELINE_REPORT = DEFAULT_PATHS.results / "v6_pair_alignment_validation.json"
MODEL_PATH = DEFAULT_PATHS.models / "v7_pair_attention_hmm_candidate.pkl"
REPORT_PATH = DEFAULT_PATHS.results / "v7_pair_attention_validation.json"


def load_paws_split(split: str):
    from datasets import load_dataset

    dataset = load_dataset("google-research-datasets/paws", "labeled_final", split=split)
    return validate_split(dataset.to_pandas(), split)


def class_counts(labels: np.ndarray) -> dict[str, int]:
    counts = np.bincount(labels.astype(int), minlength=2)
    return {"0": int(counts[0]), "1": int(counts[1])}


def summarize(metrics: dict) -> dict:
    return {
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "minimum_class_f1": min(
            row["f1-score"] for row in metrics["per_class_metrics"].values()
        ),
        "per_class_metrics": metrics["per_class_metrics"],
        "confusion_matrix": metrics["confusion_matrix"],
        "roc_auc": metrics["roc_auc"],
    }


def main() -> None:
    configure_logging("logs/v7_pair_attention.log", "INFO")
    if not BASELINE_PATH.exists():
        raise FileNotFoundError(f"v6 pair-alignment HMM not found: {BASELINE_PATH}")
    if not BASELINE_REPORT.exists():
        raise FileNotFoundError(f"v6 validation report not found: {BASELINE_REPORT}")

    logger.info(
        "Loading official PAWS train and validation splits; test split remains unopened"
    )
    train = load_paws_split("train")
    validation = load_paws_split("validation")
    train_labels = train["label"].to_numpy(dtype=int)
    validation_labels = validation["label"].to_numpy(dtype=int)
    logger.info(
        "Loaded PAWS rows: train=%d labels=%s validation=%d labels=%s",
        len(train),
        class_counts(train_labels),
        len(validation),
        class_counts(validation_labels),
    )

    logger.info("Loading v6 pair-alignment HMM for the validation comparison")
    baseline = HMMParaphraseClassifier.load(BASELINE_PATH)
    baseline_sequences = extract_sequences(
        validation, baseline.encoder, DEFAULT_PATHS.cache, progress=True
    )
    baseline_threshold = float(baseline.classification_threshold)
    baseline_metrics, _ = evaluate_classifier(
        baseline,
        baseline_sequences,
        validation_labels,
        classification_threshold=baseline_threshold,
    )
    logger.info(
        "v6 validation: threshold=%.6f accuracy=%.4f macro_f1=%.4f min_class_f1=%.4f",
        baseline_threshold,
        baseline_metrics["accuracy"],
        baseline_metrics["macro_f1"],
        summarize(baseline_metrics)["minimum_class_f1"],
    )

    encoder = ObservationEncoder(sequence_mode="pair_attention")
    encoder.event_max_symbols = 1024
    logger.info(
        "Fitting attention event vocabulary on PAWS train only; temperature=0.15, max_symbols=%d",
        encoder.event_max_symbols,
    )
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
    logger.info(
        "Training attention HMM from scratch: train=%d sequences=%d symbols=%d states=%d",
        len(train),
        len(train_sequences),
        encoder.n_symbols,
        config.n_states,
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
    baseline_summary = summarize(baseline_metrics)
    attention_summary = summarize(metrics)
    improved = (
        attention_summary["macro_f1"] > baseline_summary["macro_f1"]
        and attention_summary["minimum_class_f1"] >= baseline_summary["minimum_class_f1"]
    )
    model.classification_threshold = float(threshold["threshold"])
    parser_cache = getattr(model.encoder.parser, "_cache", None)
    if parser_cache is not None:
        parser_cache.clear()
    model.save(MODEL_PATH)

    report = {
        "experiment": "Soft cross-sentence attention events with categorical class HMMs",
        "attention_is_learned": False,
        "attention_description": (
            "Deterministic bidirectional softmax over train-independent token similarities; "
            "attention summaries are bucketed into categorical events consumed by the HMM."
        ),
        "attention_temperature": 0.15,
        "datasets": {
            "train": "google-research-datasets/paws/labeled_final/train",
            "validation": "google-research-datasets/paws/labeled_final/validation",
            "test_loaded_or_used": False,
        },
        "label_meanings": {"0": "Not Paraphrase", "1": "Paraphrase"},
        "training_rows": len(train),
        "training_label_counts": class_counts(train_labels),
        "validation_rows": len(validation),
        "encoder": {
            "sequence_mode": encoder.sequence_mode,
            "vocabulary_fit_on": "training sentence pairs only",
            "vocabulary_summary": vocabulary_summary,
            "max_symbols": encoder.event_max_symbols,
            "attention_events": [
                "per-alignment peak attention strength",
                "per-alignment normalized attention entropy",
                "mutual best-match indicator",
                "attention mass on same-POS tokens",
                "expected relative-position shift",
                "attention-weighted token similarity",
                "pair-level mean entropy and mutual-best rate",
            ],
            "retained_pair_alignment_events": True,
        },
        "hmm_config": {
            "n_states": config.n_states,
            "n_iter": config.n_iter,
            "seed": config.seed,
            "discriminative_epochs": 3,
            "class_balanced_loss": config.discriminative_class_balance,
        },
        "baseline_v6": {
            "model": str(BASELINE_PATH),
            "threshold": baseline_threshold,
            "validation_metrics": baseline_metrics,
        },
        "pair_attention": {
            "model": str(MODEL_PATH),
            "threshold_selection": threshold,
            "validation_metrics": metrics,
            "training_history": history,
        },
        "improved_macro_f1_without_lower_minimum_class_f1": improved,
        "test_set_touched": False,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    logger.info(
        "Attention HMM validation: accuracy=%.4f macro_f1=%.4f class_f1=%s; v6-improved=%s",
        metrics["accuracy"],
        metrics["macro_f1"],
        {key: value["f1-score"] for key, value in metrics["per_class_metrics"].items()},
        improved,
    )
    logger.info("Saved candidate model=%s report=%s", MODEL_PATH, REPORT_PATH)
    print(
        json.dumps(
            {
                "v6_pair_alignment": baseline_summary,
                "v7_pair_attention": attention_summary,
                "threshold": threshold,
                "improved_macro_f1_without_lower_minimum_class_f1": improved,
                "test_set_touched": False,
                "model": str(MODEL_PATH),
                "report": str(REPORT_PATH),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
