"""Evaluate the saved attention HMM once on official PAWS test data.

Uses the threshold selected on PAWS validation without retuning on test.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paraphrase_hmm.config import DEFAULT_PATHS
from paraphrase_hmm.data_loader import validate_split
from paraphrase_hmm.evaluate import evaluate_classifier
from paraphrase_hmm.hmm_classifier import HMMParaphraseClassifier
from paraphrase_hmm.logging_utils import configure_logging, get_logger
from paraphrase_hmm.train import extract_sequences


def load_paws_split(config: str, split: str):
    from datasets import load_dataset

    dataset = load_dataset("google-research-datasets/paws", config, split=split)
    return validate_split(dataset.to_pandas(), split)

logger = get_logger("pair_attention_test_evaluation")

MODEL_PATH = DEFAULT_PATHS.models / "v7_pair_attention_hmm_candidate.pkl"
VALIDATION_REPORT = DEFAULT_PATHS.results / "v7_pair_attention_validation.json"
RESULT_PATH = DEFAULT_PATHS.results / "v7_pair_attention_test.json"


def main() -> None:
    configure_logging("logs/v7_pair_attention_test.log", "INFO")
    if not MODEL_PATH.exists() or not VALIDATION_REPORT.exists():
        raise FileNotFoundError("The validated v7 attention HMM candidate is required")

    report = json.loads(VALIDATION_REPORT.read_text(encoding="utf-8"))
    threshold = float(
        report["pair_attention"]["threshold_selection"]["threshold"]
    )
    model = HMMParaphraseClassifier.load(MODEL_PATH)
    if model.encoder.sequence_mode != "pair_attention":
        raise ValueError(
            f"Expected pair_attention model, got {model.encoder.sequence_mode!r}"
        )
    if not math.isclose(float(model.classification_threshold), threshold, abs_tol=1e-12):
        raise ValueError(
            "Checkpoint threshold differs from the validation-selected report threshold"
        )

    logger.info(
        "Loading official PAWS test split for final evaluation; fixed validation threshold=%.12f (no test tuning)",
        threshold,
    )
    test = load_paws_split("labeled_final", "test")
    labels = test["label"].to_numpy(dtype=int)
    sequences = extract_sequences(
        test, model.encoder, DEFAULT_PATHS.cache, progress=True
    )
    metrics, _ = evaluate_classifier(
        model,
        sequences,
        labels,
        classification_threshold=threshold,
    )

    result = {
        "experiment": "Final PAWS test evaluation of pair-attention HMM",
        "model": str(MODEL_PATH),
        "test_dataset": "google-research-datasets/paws/labeled_final/test",
        "test_rows": int(len(test)),
        "label_meanings": {"0": "Not Paraphrase", "1": "Paraphrase"},
        "classification_threshold": threshold,
        "threshold_source": "PAWS validation; fixed before test evaluation",
        "test_used_for_training_tuning_or_selection": False,
        "metrics": metrics,
    }
    RESULT_PATH.write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    logger.info(
        "Official test results: accuracy=%.4f macro_f1=%.4f class_f1=%s confusion_matrix=%s",
        metrics["accuracy"],
        metrics["macro_f1"],
        {key: value["f1-score"] for key, value in metrics["per_class_metrics"].items()},
        metrics["confusion_matrix"],
    )
    print(
        json.dumps(
            {
                "test_rows": len(test),
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "per_class": metrics["per_class_metrics"],
                "confusion_matrix": metrics["confusion_matrix"],
                "roc_auc": metrics["roc_auc"],
                "threshold": threshold,
                "threshold_source": "validation",
                "test_used_for_tuning": False,
                "result": str(RESULT_PATH),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
