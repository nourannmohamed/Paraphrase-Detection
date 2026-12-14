"""Metrics, plots and error-analysis utilities."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .logging_utils import get_logger

logger = get_logger("evaluate")


def evaluate_classifier(model, sequences: Iterable[Iterable[int]], labels: Iterable[int], classification_threshold: float | None = None) -> tuple[dict, list[dict]]:
    labels = np.asarray(list(labels), dtype=int)
    started = perf_counter()
    rows = [model.predict_sequence(sequence, classification_threshold=classification_threshold) for sequence in sequences]
    inference_seconds = perf_counter() - started
    predictions = np.asarray([row["prediction"] for row in rows])
    scores = np.asarray([row["score_difference"] for row in rows])
    report = classification_report(labels, predictions, output_dict=True, zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "roc_auc": float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else float("nan"),
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
        "classification_report": report,
        "per_class_metrics": {
            "Not Paraphrase (0)": report["0"],
            "Paraphrase (1)": report["1"],
        },
        "inference_time_seconds": float(inference_seconds),
        "mean_inference_time_seconds": float(inference_seconds / max(len(labels), 1)),
    }
    logger.info("Evaluation complete: n=%d accuracy=%.4f macro_f1=%.4f roc_auc=%s inference=%.2fs", len(labels), metrics["accuracy"], metrics["macro_f1"], metrics["roc_auc"], metrics["inference_time_seconds"])
    return metrics, rows


def select_classification_threshold(model, sequences: Iterable[Iterable[int]], labels: Iterable[int], objective: str = "macro_f1") -> dict:
    """Select a score-difference threshold on validation data only."""
    labels = np.asarray(list(labels), dtype=int)
    rows = [model.predict_sequence(sequence, classification_threshold=0.0) for sequence in sequences]
    scores = np.asarray([row["score_difference"] for row in rows], dtype=float)
    if objective not in {"macro_f1", "balanced_accuracy", "f1"}:
        raise ValueError("objective must be macro_f1, balanced_accuracy or f1")
    candidates = np.unique(np.concatenate(([scores.min() - 1e-9], scores, [scores.max() + 1e-9])))
    best = None
    for threshold in candidates:
        predictions = (scores > threshold).astype(int)
        if objective == "macro_f1":
            value = f1_score(labels, predictions, average="macro", zero_division=0)
        elif objective == "balanced_accuracy":
            value = balanced_accuracy_score(labels, predictions)
        else:
            value = f1_score(labels, predictions, zero_division=0)
        candidate = {"threshold": float(threshold), "objective": objective, "validation_score": float(value), "positive_predictions": int(predictions.sum()), "validation_examples": int(len(labels))}
        if best is None or (candidate["validation_score"], -abs(candidate["threshold"])) > (best["validation_score"], -abs(best["threshold"])):
            best = candidate
    logger.info("Selected validation classification threshold: %.6f (%s=%.4f, positive_predictions=%d/%d)", best["threshold"], objective, best["validation_score"], best["positive_predictions"], best["validation_examples"])
    return best


def save_metrics(metrics: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")


def save_results_table(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def plot_confusion_matrix(metrics: dict, path: str | Path):
    import matplotlib.pyplot as plt
    import seaborn as sns

    matrix = np.asarray(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set(xlabel="Predicted", ylabel="Gold", title="Confusion matrix")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_class_metrics(metrics: dict, path: str | Path):
    """Plot precision, recall and F1 for each binary class."""
    import matplotlib.pyplot as plt

    per_class = metrics.get("per_class_metrics") or {
        "Not Paraphrase (0)": metrics["classification_report"]["0"],
        "Paraphrase (1)": metrics["classification_report"]["1"],
    }
    classes = list(per_class)
    measures = ["precision", "recall", "f1-score"]
    values = np.asarray([[per_class[class_name][measure] for measure in measures] for class_name in classes])
    x = np.arange(len(classes))
    width = 0.24
    fig, ax = plt.subplots(figsize=(7, 4))
    for index, measure in enumerate(measures):
        ax.bar(x + (index - 1) * width, values[:, index], width, label=measure)
    ax.set_xticks(x, classes)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Per-class precision, recall and F1")
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(labels: Iterable[int], scores: Iterable[float], path: str | Path):
    import matplotlib.pyplot as plt

    fpr, tpr, _ = roc_curve(labels, scores)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"AUC={roc_auc_score(labels, scores):.3f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Likelihood-ratio ROC", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def error_analysis(data: pd.DataFrame, sequences: Iterable[Iterable[int]], prediction_rows: list[dict], limit: int = 25) -> pd.DataFrame:
    table = data[["sentence1", "sentence2", "label"]].reset_index(drop=True).copy()
    table["prediction"] = [row["prediction"] for row in prediction_rows]
    table["score_difference"] = [row["score_difference"] for row in prediction_rows]
    table["observations"] = [row.get("observations", list(sequence)) for row, sequence in zip(prediction_rows, sequences)]
    mistakes = table[table["prediction"] != table["label"]]
    return mistakes.head(limit)


def plot_training_convergence(model, path: str | Path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, hmm in (("positive", model.positive_hmm), ("negative", model.negative_hmm)):
        history = getattr(getattr(hmm, "monitor_", None), "history", [])
        values = list(history.values()) if hasattr(history, "values") else list(history)
        if values:
            ax.plot(range(1, len(values) + 1), values, marker="o", label=name)
    ax.set(xlabel="Baum-Welch iteration", ylabel="log likelihood", title="Training convergence")
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_validation_state_search(results: Iterable[dict], path: str | Path):
    import matplotlib.pyplot as plt

    table = pd.DataFrame(list(results))
    fig, ax = plt.subplots(figsize=(6, 4))
    for seed, group in table.groupby("seed"):
        ax.plot(group["n_states"], group["validation_macro_f1"], marker="o", label=f"seed {seed}")
    ax.set(xlabel="Hidden states", ylabel="Validation macro F1", title="Validation performance by state count")
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_observation_frequencies(sequences: Iterable[Iterable[int]], labels: Iterable[int], names: dict[int, str], path: str | Path):
    import matplotlib.pyplot as plt

    labels = np.asarray(list(labels))
    rows = []
    for class_value in (0, 1):
        counts = np.zeros(len(names), dtype=float)
        for sequence in [sequence for sequence, label in zip(sequences, labels) if label == class_value]:
            counts += np.bincount(list(sequence), minlength=len(names))
        rows.append(counts)
    fig, ax = plt.subplots(figsize=(12, 4))
    width = 0.42
    x = np.arange(len(names))
    ax.bar(x - width / 2, rows[0], width, label="negative")
    ax.bar(x + width / 2, rows[1], width, label="positive")
    ax.set_xticks(x, [names[index] for index in x], rotation=80, ha="right")
    ax.set_title("Observation frequency by class")
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_hmm_heatmaps(model, path_prefix: str | Path):
    import matplotlib.pyplot as plt
    import seaborn as sns

    prefix = Path(path_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for class_name, hmm in (("positive", model.positive_hmm), ("negative", model.negative_hmm)):
        for matrix_name, matrix in (("emission", hmm.emissionprob_), ("transition", hmm.transmat_)):
            fig, ax = plt.subplots(figsize=(10 if matrix_name == "emission" else 5, 4))
            sns.heatmap(matrix, cmap="viridis", ax=ax)
            ax.set_title(f"{class_name} HMM {matrix_name} probabilities")
            fig.tight_layout()
            fig.savefig(prefix.parent / f"{prefix.name}_{class_name}_{matrix_name}.png", dpi=150)
            plt.close(fig)


def plot_likelihood_distributions(labels: Iterable[int], prediction_rows: Iterable[dict], path: str | Path):
    import matplotlib.pyplot as plt

    labels = np.asarray(list(labels))
    scores = np.asarray([row["score_difference"] for row in prediction_rows])
    fig, ax = plt.subplots(figsize=(6, 4))
    for class_value, name in ((0, "negative"), (1, "positive")):
        ax.hist(scores[labels == class_value], alpha=0.55, bins=30, label=name)
    ax.set(xlabel="Positive minus negative score", ylabel="Examples", title="Class-specific likelihood-ratio distributions")
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
