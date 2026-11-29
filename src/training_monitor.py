"""Validation/training state measurement for Adaptive DART."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss


@dataclass(frozen=True)
class TrainingState:
    boosting_round: int
    rate_drop: float
    validation_loss: float
    validation_accuracy: float
    validation_f1: float
    training_loss: float
    training_accuracy: float
    generalization_gap: float
    delta_validation_loss: float
    delta_validation_accuracy: float
    delta_validation_f1: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_normalized_feature_vector(
        self,
        max_boosting_rounds: int = 60,
        context_dim: int = 7,
        max_loss: float = 5.0,
    ) -> np.ndarray:
        if max_boosting_rounds <= 0 or max_loss <= 0:
            raise ValueError("max_boosting_rounds and max_loss must be positive")
        if context_dim not in (7, 10):
            raise ValueError("context_dim must be 7 or 10")

        def unit(v: float) -> float:
            return float(np.clip(v, 0.0, 1.0))

        def loss_norm(v: float) -> float:
            return float(np.clip(v, 0.0, max_loss) / max_loss)

        def signed(v: float) -> float:
            return float(np.clip(v, -1.0, 1.0))

        progress = unit(self.boosting_round / max_boosting_rounds)
        gap_nonnegative = float(np.clip(self.generalization_gap, 0.0, 1.0))

        if context_dim == 7:
            values = [
                unit(self.rate_drop),
                loss_norm(self.validation_loss),
                unit(self.validation_accuracy),
                gap_nonnegative,
                signed(self.delta_validation_loss),
                signed(self.delta_validation_accuracy),
                progress,
            ]
        else:
            values = [
                unit(self.rate_drop),
                loss_norm(self.validation_loss),
                unit(self.validation_accuracy),
                unit(self.validation_f1),
                loss_norm(self.training_loss),
                signed(self.generalization_gap),
                signed(self.delta_validation_loss),
                signed(self.delta_validation_accuracy),
                signed(self.delta_validation_f1),
                progress,
            ]
        return np.asarray(values, dtype=np.float32)

    def to_feature_vector(
        self,
        max_boosting_rounds: int = 60,
        context_dim: int = 7,
        max_loss: float = 5.0,
    ) -> list[float]:
        return self.to_normalized_feature_vector(
            max_boosting_rounds=max_boosting_rounds,
            context_dim=context_dim,
            max_loss=max_loss,
        ).astype(float).tolist()


class TrainingStateMonitor:
    """Compute cheap state metrics; keeps only the immediately previous state."""

    def __init__(self, average: str = "weighted"):
        self.average = average
        self._previous: Optional[TrainingState] = None

    @staticmethod
    def _prepare_probabilities(probability: np.ndarray) -> np.ndarray:
        p = np.asarray(probability, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] < 2:
            raise ValueError("Probability array must be 2-D with at least two classes")
        if not np.all(np.isfinite(p)) or np.any(p < 0):
            raise ValueError("Probabilities must be finite and non-negative")
        sums = p.sum(axis=1, keepdims=True)
        if np.any(sums <= 0):
            raise ValueError("Probability rows must have positive sum")
        return p / sums

    def measure(
        self,
        boosting_round: int,
        rate_drop: float,
        y_train: np.ndarray,
        train_probability: np.ndarray,
        y_validation: np.ndarray,
        validation_probability: np.ndarray,
    ) -> TrainingState:
        y_train = np.asarray(y_train).ravel()
        y_validation = np.asarray(y_validation).ravel()
        train_probability = self._prepare_probabilities(train_probability)
        validation_probability = self._prepare_probabilities(validation_probability)

        if len(y_train) != len(train_probability) or len(y_validation) != len(validation_probability):
            raise ValueError("Labels and probabilities have inconsistent lengths")
        if train_probability.shape[1] != validation_probability.shape[1]:
            raise ValueError("Training and validation probabilities must have the same class count")
        if len(y_train) == 0 or len(y_validation) == 0:
            raise ValueError("Training and validation sets cannot be empty")
        if boosting_round < 0 or not np.isfinite(rate_drop):
            raise ValueError("boosting_round and rate_drop must be valid")

        train_pred = np.argmax(train_probability, axis=1)
        val_pred = np.argmax(validation_probability, axis=1)
        labels = np.arange(validation_probability.shape[1])

        val_loss = float(log_loss(y_validation, validation_probability, labels=labels))
        train_loss = float(log_loss(y_train, train_probability, labels=labels))
        val_acc = float(accuracy_score(y_validation, val_pred))
        train_acc = float(accuracy_score(y_train, train_pred))
        val_f1 = float(f1_score(y_validation, val_pred, average=self.average, zero_division=0))
        gap = train_acc - val_acc

        if self._previous is None:
            dloss = dacc = df1 = 0.0
        else:
            dloss = val_loss - self._previous.validation_loss
            dacc = val_acc - self._previous.validation_accuracy
            df1 = val_f1 - self._previous.validation_f1

        current = TrainingState(
            boosting_round=int(boosting_round),
            rate_drop=float(rate_drop),
            validation_loss=val_loss,
            validation_accuracy=val_acc,
            validation_f1=val_f1,
            training_loss=train_loss,
            training_accuracy=train_acc,
            generalization_gap=float(gap),
            delta_validation_loss=float(dloss),
            delta_validation_accuracy=float(dacc),
            delta_validation_f1=float(df1),
        )
        self._previous = current
        return current

    def reset(self) -> None:
        self._previous = None

    @property
    def previous_state(self) -> Optional[TrainingState]:
        return self._previous
