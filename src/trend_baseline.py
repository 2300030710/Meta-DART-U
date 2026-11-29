"""Robust, online trend baseline for heuristic Adaptive DART credit assignment.

The baseline is intentionally observational.  It estimates how much validation
loss normally improves during the current boosting phase and asks whether the
current interval did better or worse than that expectation.  It is not a
counterfactual causal estimator.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class TrendEstimate:
    expected_improvement: float
    residual: float
    confidence: float
    history_count: int
    stable_history_count: int


class RobustTrendBaseline:
    """Small-memory robust baseline based on recent validation improvements."""

    def __init__(
        self,
        history_size: int = 6,
        min_history: int = 2,
        min_confidence: float = 0.50,
    ) -> None:
        if history_size < 1:
            raise ValueError("history_size must be positive")
        if min_history < 1 or min_history > history_size:
            raise ValueError("min_history must be in [1, history_size]")
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0,1]")

        self.history_size = int(history_size)
        self.min_history = int(min_history)
        self.min_confidence = float(min_confidence)
        self._all = deque(maxlen=self.history_size)
        self._stable = deque(maxlen=self.history_size)

    @property
    def history_count(self) -> int:
        return len(self._all)

    @property
    def stable_history_count(self) -> int:
        return len(self._stable)

    def estimate(self, raw_improvement: float, previous_improvement: float = 0.0) -> TrendEstimate:
        """Estimate expected improvement before recording the current interval."""
        if len(self._stable) >= self.min_history:
            source = list(self._stable)
        elif len(self._all) >= self.min_history:
            # Stable observations are preferred once they are numerous enough;
            # otherwise use the full recent trajectory so sparse stability does
            # not repeatedly reset confidence.
            source = list(self._all)
        elif self._all:
            source = list(self._all)
        else:
            source = []

        if len(source) >= self.min_history:
            expected = float(median(source))
            confidence = min(1.0, len(source) / float(self.min_history))
        elif self._all:
            # We have partial information but deliberately do not allow it to
            # produce full credit.  This prevents early boosting gains from
            # becoming false evidence for the first selected rate.
            expected = float(median(self._all))
            confidence = 0.0
        else:
            # First observation: use the immediate previous delta only as a
            # diagnostic fallback, but confidence remains zero.
            expected = max(0.0, float(previous_improvement))
            confidence = 0.0

        residual = float(raw_improvement - expected)
        effective_confidence = confidence if confidence >= self.min_confidence else 0.0
        return TrendEstimate(
            expected_improvement=expected,
            residual=residual,
            confidence=effective_confidence,
            history_count=len(self._all),
            stable_history_count=len(self._stable),
        )

    def observe(self, improvement: float, stable: bool) -> None:
        """Record an interval after its reward/evidence has been computed."""
        value = max(0.0, float(improvement))
        self._all.append(value)
        if stable:
            self._stable.append(value)

    def reset(self) -> None:
        self._all.clear()
        self._stable.clear()
