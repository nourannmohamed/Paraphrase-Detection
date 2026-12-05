"""Evaluate the best LSTM checkpoint on the held-out test split."""

import json
import time
import argparse

import matplotlib.pyplot as plt
import torch

from . import config
from .data_loader import create_dataloader, load_datasets
from .model import SiameseLSTM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="improved")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    datasets, metadata, vocabulary = load_datasets()
    checkpoint_path = (
        config.checkpoint_directory(args.experiment) / "best_model.pt"
        if args.checkpoint is None
        else config.PROJECT_ROOT / args.checkpoint
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_config = dict(checkpoint["config"])
    model_config.pop("max_sequence_length", None)
    model = SiameseLSTM(vocabulary_size=len(vocabulary), **model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    loader = create_dataloader(datasets["test"], shuffle=False)
    confusion = torch.zeros((2, 2), dtype=torch.long)
    total_correct = 0
    total_items = 0
    start = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            logits = model(
                batch["sentence1"], batch["length1"], batch["sentence2"], batch["length2"]
            )
            predictions = logits.argmax(dim=1)
            labels = batch["label"]
            total_correct += (predictions == labels).sum().item()
            total_items += labels.size(0)
            for actual, predicted in zip(labels, predictions):
                confusion[actual.item(), predicted.item()] += 1
    inference_seconds = time.perf_counter() - start

    true_negative, false_positive = confusion[0].tolist()
    false_negative, true_positive = confusion[1].tolist()
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    results = {
        "experiment": args.experiment,
        "accuracy": total_correct / total_items,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": confusion.tolist(),
        "inference_seconds": inference_seconds,
        "test_examples": total_items,
        "best_epoch": checkpoint.get("epoch"),
        "best_validation_loss": checkpoint.get("validation_loss"),
        "hyperparameters": model_config,
    }
    experiment_dir = config.experiment_directory(args.experiment)
    plots_dir = config.plots_directory(args.experiment)
    experiment_dir.mkdir(parents=True, exist_ok=True)
    with (experiment_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    plots_dir.mkdir(parents=True, exist_ok=True)
    history_path = experiment_dir / "training_history.json"
    if history_path.exists():
        with history_path.open(encoding="utf-8") as file:
            experiment_history = json.load(file)
        # The preserved baseline history uses the original flat format.
        history = experiment_history.get("history", experiment_history)
        epochs = range(1, len(history["train_loss"]) + 1)
        plt.figure()
        plt.plot(epochs, history["train_loss"], label="Training loss")
        plt.plot(epochs, history["validation_loss"], label="Validation loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(plots_dir / "loss.png")
        plt.close()

        plt.figure()
        plt.plot(epochs, history["validation_accuracy"], label="Validation accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.tight_layout()
        plt.savefig(plots_dir / "validation_accuracy.png")
        plt.close()

    plt.figure()
    plt.imshow(confusion.numpy(), cmap="Blues")
    plt.title("Test confusion matrix")
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.xticks([0, 1])
    plt.yticks([0, 1])
    for row in range(2):
        for column in range(2):
            plt.text(column, row, confusion[row, column].item(), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(plots_dir / "test_confusion_matrix.png")
    plt.close()

    baseline_metrics_path = config.BASELINE_DIR / "metrics.json"
    if baseline_metrics_path.exists() and args.experiment == "improved":
        with baseline_metrics_path.open(encoding="utf-8") as file:
            baseline = json.load(file)
        comparison = {
            "baseline": baseline,
            "improved": results,
        }
        with (experiment_dir / "comparison.json").open("w", encoding="utf-8") as file:
            json.dump(comparison, file, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
