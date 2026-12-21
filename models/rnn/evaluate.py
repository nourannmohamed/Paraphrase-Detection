"""Evaluate the validation-selected RNN checkpoint on official PAWS test."""

from __future__ import annotations

import json
import logging
import time
import argparse

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import load_test
from .metrics import classification_metrics
from .rnn_model import RNNClassifier
from .train import MODEL_DIR, RESULTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="bidirectional64_cross_attention")
    args = parser.parse_args()
    run_results_dir = RESULTS_DIR / args.run_name
    checkpoint_path = MODEL_DIR / "checkpoints" / args.run_name / "best_model.pt"
    run_results_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(run_results_dir / "test_evaluation.log", encoding="utf-8"),
        ],
        force=True,
    )
    logger = logging.getLogger("paws_rnn_test")
    if not checkpoint_path.exists():
        raise FileNotFoundError("Train the model first with: py -m models.rnn.train")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    threshold_info = checkpoint.get("validation_threshold")
    if not threshold_info:
        raise ValueError("Checkpoint has no validation-selected threshold")
    threshold = float(threshold_info["threshold"])
    dataset, vocabulary, metadata = load_test()
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)
    model = RNNClassifier(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    logger.info(
        "Evaluating %d official PAWS test pairs; fixed validation threshold=%.8f",
        len(dataset),
        threshold,
    )
    all_scores, all_labels = [], []
    started = time.perf_counter()
    with torch.inference_mode():
        for batch in tqdm(loader, desc="PAWS test", unit="batch"):
            logits = model(
                batch["sentence1"],
                batch["length1"],
                batch["sentence2"],
                batch["length2"],
            )
            all_scores.extend((logits[:, 1] - logits[:, 0]).tolist())
            all_labels.extend(batch["label"].tolist())
    elapsed = time.perf_counter() - started
    metrics = classification_metrics(all_scores, all_labels, threshold)
    result = {
        "experiment": "Shared-encoder RNN on official PAWS split",
        "test_dataset": "PAWS official test CSV; full split, no deduplication",
        "test_rows": len(dataset),
        "label_meanings": {"0": "Not Paraphrase", "1": "Paraphrase"},
        "best_validation_epoch": checkpoint["epoch"],
        "validation_threshold": threshold,
        "threshold_source": "validation macro-F1; fixed before test evaluation",
        "test_used_for_training_or_selection": False,
        "metrics": metrics,
        "inference_seconds": elapsed,
        "mean_inference_seconds_per_pair": elapsed / max(len(dataset), 1),
        "vocabulary_size": len(vocabulary),
        "max_sequence_length": metadata["max_sequence_length"],
        "checkpoint": str(checkpoint_path.relative_to(MODEL_DIR.parents[1])),
    }
    result_path = run_results_dir / "test_metrics.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    logger.info(
        "Test result: accuracy=%.4f macro_f1=%.4f per_class_f1=%s confusion_matrix=%s",
        metrics["accuracy"],
        metrics["macro_f1"],
        {name: values["f1-score"] for name, values in metrics["per_class"].items()},
        metrics["confusion_matrix"],
    )
    logger.info("Saved metrics to %s", result_path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
