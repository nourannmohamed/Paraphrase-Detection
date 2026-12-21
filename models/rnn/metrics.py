"""Validation threshold selection and binary classification metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def select_macro_f1_threshold(scores, labels) -> dict:
    """Choose a score threshold on validation data using macro-F1."""
    scores = np.asarray(scores, dtype=float).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if scores.size != labels.size or not scores.size:
        raise ValueError("scores and labels must have the same nonzero length")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be binary")

    candidates = np.unique(
        np.concatenate(([scores.min() - 1e-9], scores, [scores.max() + 1e-9]))
    )
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    sorted_positive = labels[order]
    cumulative_positive = np.concatenate(([0], np.cumsum(sorted_positive)))
    split_points = np.searchsorted(sorted_scores, candidates, side="right")
    true_positive = int(labels.sum()) - cumulative_positive[split_points]
    predicted_positive = len(labels) - split_points
    false_positive = predicted_positive - true_positive
    false_negative = int(labels.sum()) - true_positive
    true_negative = len(labels) - int(labels.sum()) - false_positive

    f1_positive = 2 * true_positive / np.maximum(
        2 * true_positive + false_positive + false_negative, 1
    )
    f1_negative = 2 * true_negative / np.maximum(
        2 * true_negative + false_positive + false_negative, 1
    )
    macro_f1 = (f1_positive + f1_negative) / 2
    best = int(np.lexsort((np.abs(candidates), -macro_f1))[0])
    predictions = (scores > candidates[best]).astype(np.int64)
    return {
        "threshold": float(candidates[best]),
        "objective": "macro_f1",
        "validation_macro_f1": float(macro_f1[best]),
        "validation_accuracy": float(accuracy_score(labels, predictions)),
        "validation_examples": int(len(labels)),
        "positive_predictions": int(predictions.sum()),
    }


def classification_metrics(scores, labels, threshold: float) -> dict:
    scores = np.asarray(scores, dtype=float).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if scores.size != labels.size or not scores.size:
        raise ValueError("scores and labels must have the same nonzero length")
    predictions = (scores > threshold).astype(np.int64)
    report = classification_report(
        labels, predictions, labels=[0, 1], output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "per_class": {
            "Not Paraphrase (0)": report["0"],
            "Paraphrase (1)": report["1"],
        },
    }
