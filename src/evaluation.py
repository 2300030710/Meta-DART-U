"""Final, one-time test-set evaluation utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score


def evaluate_classification(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    """Calculate final metrics from untouched test labels and probabilities."""
    prediction = np.argmax(probability, axis=1)
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision_weighted": float(precision_score(y_true, prediction, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, prediction, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, prediction, average="weighted", zero_division=0)),
        "log_loss": float(log_loss(y_true, probability, labels=np.arange(probability.shape[1]))),
    }
