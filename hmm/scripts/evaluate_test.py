"""Evaluate the saved pair-alignment HMM once on the official PAWS test split."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from datasets import load_dataset

from paraphrase_hmm.config import DEFAULT_PATHS
from paraphrase_hmm.data_loader import validate_split
from paraphrase_hmm.evaluate import evaluate_classifier
from paraphrase_hmm.hmm_classifier import HMMParaphraseClassifier
from paraphrase_hmm.logging_utils import configure_logging, get_logger
from paraphrase_hmm.train import extract_sequences

logger = get_logger("best_pair_alignment_test")
MODEL_PATH = DEFAULT_PATHS.models / "v6_pair_alignment_hmm_candidate.pkl"
VALIDATION_REPORT = DEFAULT_PATHS.results / "v6_pair_alignment_validation.json"
RESULT_PATH = DEFAULT_PATHS.results / "v6_pair_alignment_test.json"


def main() -> None:
    configure_logging(DEFAULT_PATHS.root / "logs" / "best_pair_alignment_test.log", "INFO")
    if not MODEL_PATH.exists() or not VALIDATION_REPORT.exists():
        raise FileNotFoundError("Run scripts/train_best.py before test evaluation")

    report = json.loads(VALIDATION_REPORT.read_text(encoding="utf-8"))
    threshold = float(report["pair_alignment"]["threshold_selection"]["threshold"])
    model = HMMParaphraseClassifier.load(MODEL_PATH)
    if model.encoder.sequence_mode != "pair_alignment":
        raise ValueError(f"Expected pair_alignment model, got {model.encoder.sequence_mode!r}")

    logger.info(
        "Loading official PAWS test split; using the fixed validation threshold %.12f",
        threshold,
    )
    dataset = load_dataset(
        "google-research-datasets/paws", "labeled_final", split="test"
    )
    test = validate_split(dataset.to_pandas(), "test")
    labels = test["label"].to_numpy(dtype=int)
    sequences = extract_sequences(test, model.encoder, DEFAULT_PATHS.cache, progress=True)
    metrics, _ = evaluate_classifier(
        model, sequences, labels, classification_threshold=threshold
    )
    result = {
        "experiment": "Final PAWS test evaluation of pair-alignment HMM",
        "test_dataset": "google-research-datasets/paws/labeled_final/test",
        "test_rows": int(len(test)),
        "label_meanings": {"0": "Not Paraphrase", "1": "Paraphrase"},
        "classification_threshold": threshold,
        "threshold_source": "PAWS validation; fixed before test evaluation",
        "test_used_for_training_tuning_or_selection": False,
        "metrics": metrics,
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    logger.info(
        "Test results: accuracy=%.4f macro_f1=%.4f confusion_matrix=%s",
        metrics["accuracy"],
        metrics["macro_f1"],
        metrics["confusion_matrix"],
    )
    logger.info("Saved test report to %s", RESULT_PATH)


if __name__ == "__main__":
    main()
