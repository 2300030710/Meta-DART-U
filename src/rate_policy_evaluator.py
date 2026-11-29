"""
Lightweight online evaluator for Adaptive DART rate_drop policies.

Purpose
-------
Estimate the empirical quality of individual rate_drop levels during a
single training run.

This module is intentionally separate from:

    reward.py
        Answers:
            "How much credit should the completed action receive?"

    evaluation.py
        Answers:
            "How well did the final model perform on the untouched test set?"

    rate_policy_evaluator.py
        Answers:
            "How well has this rate_drop level behaved during this run?"

Important design choice
-----------------------
A positive reward after INCREASE does NOT automatically mean that
INCREASE is good.

The evaluator therefore stores evidence by the actual rate_drop level:

    0.00 -> estimate
    0.05 -> estimate
    0.10 -> estimate
    ...

It compares neighboring rate levels only.

No:
- test-set access
- counterfactual model training
- additional XGBoost runs
- large history
- neural-network gradient computation
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Optional

import math

from .training_monitor import TrainingState
from .trend_baseline import RobustTrendBaseline


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass(frozen=True)
class RatePolicyEvaluatorConfig:
    """
    Configuration for lightweight online rate evaluation.

    The score is intentionally bounded and interpretable.
    """

    # ------------------------------------------------------------------------
    # Relative importance of online quality signals
    # ------------------------------------------------------------------------

    validation_improvement_weight: float = 0.40
    classification_gain_weight: float = 0.20
    generalization_weight: float = 0.20
    stability_weight: float = 0.20

    trend_history_size: int = 6
    trend_min_history: int = 2
    trend_min_confidence: float = 0.50

    # ------------------------------------------------------------------------
    # Normalization scales
    # ------------------------------------------------------------------------

    loss_scale: float = 1.0
    classification_scale: float = 0.10
    gap_scale: float = 0.10

    # ------------------------------------------------------------------------
    # Stability thresholds
    # ------------------------------------------------------------------------

    stability_loss_threshold: float = 0.01
    stability_accuracy_threshold: float = 0.01
    stability_f1_threshold: float = 0.01

    # ------------------------------------------------------------------------
    # Running-estimate behavior
    # ------------------------------------------------------------------------

    # EWMA update:
    #
    #     new = alpha * observation
    #            + (1-alpha) * previous
    #
    # Higher alpha => faster adaptation.
    ewma_alpha: float = 0.40

    # Smallest difference between neighboring rate estimates that is
    # considered practically meaningful.
    neighbor_margin: float = 0.02

    # Minimum observations before an estimate is considered reliable enough
    # for direct comparison.
    min_observations: int = 2

    # ------------------------------------------------------------------------
    # Uncertainty bonus
    # ------------------------------------------------------------------------

    # Small uncertainty bonus encouraging unseen/under-observed rates to be
    # tested, without turning the evaluator into a global optimizer.
    exploration_bonus: float = 0.02

    # Confidence-aware comparison. Sparse observations are shrunk toward the
    # global online mean so a single lucky interval cannot dominate a rate.
    confidence_prior: float = 2.0
    confidence_floor: float = 0.35

    # Extra margin used when the current rate is already producing a healthy
    # interval. This creates hysteresis and prevents rate-chattering.
    strong_current_score: float = 0.04
    strong_current_margin: float = 0.025

    def __post_init__(self) -> None:
        weights = (
            self.validation_improvement_weight,
            self.classification_gain_weight,
            self.generalization_weight,
            self.stability_weight,
        )

        if any(weight < 0.0 for weight in weights):
            raise ValueError(
                "Evaluator weights must be non-negative"
            )

        if sum(weights) <= 0.0:
            raise ValueError(
                "At least one evaluator weight must be positive"
            )

        for name, value in (
            ("loss_scale", self.loss_scale),
            ("classification_scale", self.classification_scale),
            ("gap_scale", self.gap_scale),
        ):
            if value <= 0.0:
                raise ValueError(
                    f"{name} must be positive"
                )

        if self.trend_history_size < 1:
            raise ValueError("trend_history_size must be positive")
        if self.trend_min_history < 1 or self.trend_min_history > self.trend_history_size:
            raise ValueError("trend_min_history must be in [1, trend_history_size]")
        if not 0.0 <= self.trend_min_confidence <= 1.0:
            raise ValueError("trend_min_confidence must be in [0,1]")

        if self.stability_loss_threshold < 0.0:
            raise ValueError(
                "stability_loss_threshold must be non-negative"
            )

        if self.stability_accuracy_threshold < 0.0:
            raise ValueError(
                "stability_accuracy_threshold must be non-negative"
            )

        if self.stability_f1_threshold < 0.0:
            raise ValueError(
                "stability_f1_threshold must be non-negative"
            )

        if not 0.0 < self.ewma_alpha <= 1.0:
            raise ValueError(
                "ewma_alpha must be in (0, 1]"
            )

        if self.neighbor_margin < 0.0:
            raise ValueError(
                "neighbor_margin must be non-negative"
            )

        if self.min_observations < 1:
            raise ValueError(
                "min_observations must be >= 1"
            )

        if self.exploration_bonus < 0.0:
            raise ValueError(
                "exploration_bonus must be non-negative"
            )
        if self.confidence_prior <= 0.0:
            raise ValueError("confidence_prior must be positive")
        if not 0.0 < self.confidence_floor <= 1.0:
            raise ValueError("confidence_floor must be in (0, 1]")
        if self.strong_current_score < 0.0 or self.strong_current_margin < 0.0:
            raise ValueError("strong-current thresholds must be non-negative")


# ============================================================================
# PER-RATE ESTIMATE
# ============================================================================

@dataclass
class RatePolicyEstimate:
    """
    Running empirical estimate for one rate_drop level.

    Only compact statistics are stored.
    """

    rate_drop: float
    count: int = 0

    mean_score: float = 0.0
    mean_validation_improvement: float = 0.0
    mean_classification_gain: float = 0.0
    mean_generalization_effect: float = 0.0
    mean_stability: float = 0.0

    last_score: float = 0.0

    def update(
        self,
        score: float,
        validation_improvement: float,
        classification_gain: float,
        generalization_effect: float,
        stability: float,
        alpha: float,
    ) -> None:
        """
        Update the estimate using an EWMA after the first observation.
        """

        self.count += 1

        if self.count == 1:
            self.mean_score = float(score)
            self.mean_validation_improvement = float(
                validation_improvement
            )
            self.mean_classification_gain = float(
                classification_gain
            )
            self.mean_generalization_effect = float(
                generalization_effect
            )
            self.mean_stability = float(
                stability
            )
        else:
            self.mean_score = (
                alpha * float(score)
                + (1.0 - alpha) * self.mean_score
            )

            self.mean_validation_improvement = (
                alpha * float(validation_improvement)
                + (1.0 - alpha)
                * self.mean_validation_improvement
            )

            self.mean_classification_gain = (
                alpha * float(classification_gain)
                + (1.0 - alpha)
                * self.mean_classification_gain
            )

            self.mean_generalization_effect = (
                alpha * float(generalization_effect)
                + (1.0 - alpha)
                * self.mean_generalization_effect
            )

            self.mean_stability = (
                alpha * float(stability)
                + (1.0 - alpha)
                * self.mean_stability
            )

        self.last_score = float(score)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# ============================================================================
# EVALUATION RESULT
# ============================================================================

@dataclass(frozen=True)
class RatePolicyEvaluation:
    """One interval evaluation result."""

    rate_drop: float
    score: float

    validation_improvement: float
    classification_gain: float
    generalization_effect: float
    stability: float

    natural_improvement_baseline: float = 0.0
    trend_adjusted_improvement: float = 0.0
    trend_confidence: float = 0.0
    trend_history_count: int = 0

    observation_count: int = 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# ============================================================================
# RATE POLICY EVALUATOR
# ============================================================================

class RatePolicyEvaluator:
    """
    Lightweight online evaluator for individual DART rate_drop levels.

    The evaluator does not decide the next action.

    It only:
        1. evaluates a completed interval,
        2. stores the result against the actual rate_drop,
        3. compares nearby observed rate levels,
        4. exposes compact diagnostics.
    """

    def __init__(
        self,
        config: Optional[
            RatePolicyEvaluatorConfig
        ] = None,
    ):
        self.config = (
            config
            or RatePolicyEvaluatorConfig()
        )

        self.estimates: dict[
            float,
            RatePolicyEstimate,
        ] = {}
        self._trend = RobustTrendBaseline(
            history_size=self.config.trend_history_size,
            min_history=self.config.trend_min_history,
            min_confidence=self.config.trend_min_confidence,
        )

    # ========================================================================
    # HELPERS
    # ========================================================================

    @staticmethod
    def _clip(
        value: float,
        lower: float,
        upper: float,
    ) -> float:
        return max(
            lower,
            min(
                upper,
                float(value),
            ),
        )

    @staticmethod
    def _tanh(
        value: float,
        scale: float,
    ) -> float:
        return float(
            math.tanh(
                float(value)
                / max(
                    1e-8,
                    float(scale),
                )
            )
        )

    @staticmethod
    def _positive_gap(
        previous_gap: float,
        current_gap: float,
    ) -> float:
        """
        Return positive evidence that generalization got better.

        Positive value:
            current gap decreased.

        Negative value:
            current gap increased.

        The result is bounded to [-1, 1].
        """

        previous = max(
            0.0,
            float(previous_gap),
        )

        current = max(
            0.0,
            float(current_gap),
        )

        improvement = previous - current

        return float(
            max(
                -1.0,
                min(
                    1.0,
                    improvement,
                ),
            )
        )

    def _rate_key(
        self,
        rate_drop: float,
    ) -> float:
        """
        Canonical floating-point key.

        Avoids keys such as 0.15000000000000002.
        """

        return float(
            round(
                float(rate_drop),
                10,
            )
        )

    # ========================================================================
    # INTERVAL SCORE
    # ========================================================================

    def evaluate_interval(
        self,
        rate_drop: float,
        previous: TrainingState,
        current: TrainingState,
    ) -> RatePolicyEvaluation:
        """
        Evaluate one completed rate_drop interval.

        This evaluation is based entirely on training/validation behavior.

        No test data is used.
        """

        # --------------------------------------------------------------------
        # 1. Trend-detrended validation-loss improvement
        # --------------------------------------------------------------------
        raw_loss_improvement = (
            previous.validation_loss
            - current.validation_loss
        )
        previous_improvement = max(0.0, -float(previous.delta_validation_loss))
        trend = self._trend.estimate(
            raw_improvement=raw_loss_improvement,
            previous_improvement=previous_improvement,
        )
        validation_improvement = (
            trend.confidence
            * self._tanh(trend.residual, self.config.loss_scale)
        )

        # --------------------------------------------------------------------
        # 2. Classification improvement
        # --------------------------------------------------------------------

        accuracy_gain = (
            current.validation_accuracy
            - previous.validation_accuracy
        )

        f1_gain = (
            current.validation_f1
            - previous.validation_f1
        )

        norm_accuracy_gain = self._tanh(
            accuracy_gain,
            self.config.classification_scale,
        )

        norm_f1_gain = self._tanh(
            f1_gain,
            self.config.classification_scale,
        )

        classification_gain = (
            0.5 * norm_accuracy_gain
            + 0.5 * norm_f1_gain
        )

        # --------------------------------------------------------------------
        # 3. Generalization behavior
        # --------------------------------------------------------------------

        generalization_effect = (
            self._positive_gap(
                previous.generalization_gap,
                current.generalization_gap,
            )
        )

        # --------------------------------------------------------------------
        # 4. Stability
        # --------------------------------------------------------------------

        stable = (
            abs(
                raw_loss_improvement
            )
            <= self.config.stability_loss_threshold
            and
            abs(
                accuracy_gain
            )
            <= self.config.stability_accuracy_threshold
            and
            abs(
                f1_gain
            )
            <= self.config.stability_f1_threshold
        )

        # A stable interval gets a positive value.
        #
        # Non-stable intervals are not automatically considered bad.
        # They simply receive 0 stability credit.
        stability = 1.0 if stable else 0.0

        # --------------------------------------------------------------------
        # 5. Weighted aggregate
        # --------------------------------------------------------------------

        weights_total = (
            self.config.validation_improvement_weight
            + self.config.classification_gain_weight
            + self.config.generalization_weight
            + self.config.stability_weight
        )

        score = (
            self.config.validation_improvement_weight
            * validation_improvement
            +
            self.config.classification_gain_weight
            * classification_gain
            +
            self.config.generalization_weight
            * generalization_effect
            +
            self.config.stability_weight
            * stability
        ) / max(
            1e-8,
            weights_total,
        )

        score = float(
            self._clip(
                score,
                -1.0,
                1.0,
            )
        )

        key = self._rate_key(
            rate_drop
        )

        existing = self.estimates.get(
            key
        )

        observation_count = (
            existing.count
            if existing is not None
            else 0
        )

        self._trend.observe(
            improvement=previous.validation_loss - current.validation_loss,
            stable=stability >= 1.0,
        )

        return RatePolicyEvaluation(
            rate_drop=key,
            score=score,
            validation_improvement=float(
                validation_improvement
            ),
            classification_gain=float(
                classification_gain
            ),
            generalization_effect=float(
                generalization_effect
            ),
            stability=float(
                stability
            ),
            natural_improvement_baseline=float(trend.expected_improvement),
            trend_adjusted_improvement=float(trend.residual),
            trend_confidence=float(trend.confidence),
            trend_history_count=int(trend.history_count),
            observation_count=observation_count,
        )

    # ========================================================================
    # UPDATE
    # ========================================================================

    def update(
        self,
        rate_drop: float,
        previous: TrainingState,
        current: TrainingState,
    ) -> RatePolicyEvaluation:
        """
        Evaluate an interval and update the corresponding rate estimate.
        """

        evaluation = self.evaluate_interval(
            rate_drop=rate_drop,
            previous=previous,
            current=current,
        )

        key = self._rate_key(
            rate_drop
        )

        estimate = self.estimates.get(
            key
        )

        if estimate is None:
            estimate = RatePolicyEstimate(
                rate_drop=key
            )

            self.estimates[
                key
            ] = estimate

        estimate.update(
            score=evaluation.score,
            validation_improvement=(
                evaluation.validation_improvement
            ),
            classification_gain=(
                evaluation.classification_gain
            ),
            generalization_effect=(
                evaluation.generalization_effect
            ),
            stability=evaluation.stability,
            alpha=self.config.ewma_alpha,
        )

        return RatePolicyEvaluation(
            rate_drop=key,
            score=evaluation.score,
            validation_improvement=(
                evaluation.validation_improvement
            ),
            classification_gain=(
                evaluation.classification_gain
            ),
            generalization_effect=(
                evaluation.generalization_effect
            ),
            stability=evaluation.stability,
            natural_improvement_baseline=evaluation.natural_improvement_baseline,
            trend_adjusted_improvement=evaluation.trend_adjusted_improvement,
            trend_confidence=evaluation.trend_confidence,
            trend_history_count=evaluation.trend_history_count,
            observation_count=estimate.count,
        )

    def get_adjusted_score(self, rate_drop: float) -> Optional[float]:
        """Return confidence-shrunk empirical score for a rate level."""
        estimate = self.get_estimate(rate_drop)
        return self._adjusted_score(estimate)

    # ========================================================================
    # ESTIMATE ACCESS
    # ========================================================================

    def get_estimate(
        self,
        rate_drop: float,
    ) -> Optional[RatePolicyEstimate]:
        """Return an estimate for one rate level."""

        return self.estimates.get(
            self._rate_key(
                rate_drop
            )
        )

    def get_score(
        self,
        rate_drop: float,
    ) -> Optional[float]:
        """Return mean empirical score for a rate level."""

        estimate = self.get_estimate(
            rate_drop
        )

        if estimate is None:
            return None

        return float(
            estimate.mean_score
        )

    def _confidence(self, count: int) -> float:
        """Confidence weight for sparse per-rate evidence."""
        n = max(0, int(count))
        return float(n / (n + self.config.confidence_prior))

    def _global_score(self) -> float:
        """Robust global baseline across all observed rate intervals."""
        values = [e.mean_score for e in self.estimates.values() if e.count > 0]
        if not values:
            return 0.0
        return float(sum(values) / len(values))

    def _adjusted_score(self, estimate: RatePolicyEstimate | None) -> float | None:
        """Shrink sparse estimates toward the current global baseline."""
        if estimate is None or estimate.count <= 0:
            return None
        prior = self._global_score()
        conf = self._confidence(estimate.count)
        return float(conf * estimate.mean_score + (1.0 - conf) * prior)

    # ========================================================================
    # NEIGHBOR COMPARISON
    # ========================================================================

    def compare_neighbors(
        self,
        current_rate: float,
        lower_rate: float | None,
        upper_rate: float | None,
    ) -> dict[str, Any]:
        """
        Compare observed neighboring rate levels.

        A neighbor is considered actionable only when it has at least
        ``min_observations`` observations and beats the current estimate by
        ``neighbor_margin``.

        Returns a diagnostic dictionary; it does not select an action.
        """

        current_estimate = self.get_estimate(
            current_rate
        )

        lower_estimate = (
            self.get_estimate(
                lower_rate
            )
            if lower_rate is not None
            else None
        )

        upper_estimate = (
            self.get_estimate(
                upper_rate
            )
            if upper_rate is not None
            else None
        )

        current_adjusted = self._adjusted_score(current_estimate)
        lower_adjusted = self._adjusted_score(lower_estimate)
        upper_adjusted = self._adjusted_score(upper_estimate)

        result: dict[str, Any] = {
            "current_rate": self._rate_key(current_rate),
            "current_score": current_adjusted,
            "current_raw_score": (None if current_estimate is None else float(current_estimate.mean_score)),
            "current_confidence": (0.0 if current_estimate is None else self._confidence(current_estimate.count)),

            "current_count": (
                0
                if current_estimate is None
                else int(
                    current_estimate.count
                )
            ),

            "lower_rate": (
                None
                if lower_rate is None
                else self._rate_key(
                    lower_rate
                )
            ),

            "lower_score": lower_adjusted,
            "lower_raw_score": (None if lower_estimate is None else float(lower_estimate.mean_score)),
            "lower_confidence": (0.0 if lower_estimate is None else self._confidence(lower_estimate.count)),

            "lower_count": (
                0
                if lower_estimate is None
                else int(
                    lower_estimate.count
                )
            ),

            "upper_rate": (
                None
                if upper_rate is None
                else self._rate_key(
                    upper_rate
                )
            ),

            "upper_score": upper_adjusted,
            "upper_raw_score": (None if upper_estimate is None else float(upper_estimate.mean_score)),
            "upper_confidence": (0.0 if upper_estimate is None else self._confidence(upper_estimate.count)),

            "upper_count": (
                0
                if upper_estimate is None
                else int(
                    upper_estimate.count
                )
            ),

            "preferred_direction": None,

            "advantage": 0.0,

            "sufficient_evidence": False,
        }

        if current_estimate is None:
            return result

        candidates: list[
            tuple[
                float,
                str,
            ]
        ] = []

        if (
            lower_estimate is not None
            and lower_estimate.count
            >= self.config.min_observations
            and current_estimate.count
            >= self.config.min_observations
        ):
            lower_advantage = (
                float(lower_adjusted) - float(current_adjusted)
            )

            if (
                lower_advantage
                >= self.config.neighbor_margin
            ):
                candidates.append(
                    (
                        lower_advantage,
                        "decrease",
                    )
                )

        if (
            upper_estimate is not None
            and upper_estimate.count
            >= self.config.min_observations
            and current_estimate.count
            >= self.config.min_observations
        ):
            upper_advantage = (
                float(upper_adjusted) - float(current_adjusted)
            )

            if (
                upper_advantage
                >= self.config.neighbor_margin
            ):
                candidates.append(
                    (
                        upper_advantage,
                        "increase",
                    )
                )

        if candidates:
            # Hysteresis: when the current rate is already healthy, a neighbor
            # must clear a larger margin. This directly prevents oscillation
            # caused by small validation fluctuations.
            if (
                current_adjusted is not None
                and current_adjusted >= self.config.strong_current_score
            ):
                candidates = [
                    item for item in candidates
                    if item[0] >= self.config.strong_current_margin
                ]

            candidates = [
                item for item in candidates
                if (
                    (lower_estimate is None or item[1] != "decrease" or
                     self._confidence(lower_estimate.count) >= self.config.confidence_floor)
                    and
                    (upper_estimate is None or item[1] != "increase" or
                     self._confidence(upper_estimate.count) >= self.config.confidence_floor)
                )
            ]

        if candidates:
            candidates.sort(
                key=lambda item: item[0],
                reverse=True,
            )

            advantage, direction = (
                candidates[0]
            )

            result[
                "preferred_direction"
            ] = direction

            result[
                "advantage"
            ] = float(
                advantage
            )

            result[
                "sufficient_evidence"
            ] = True

        return result

    # ========================================================================
    # EXPLORATION STATUS
    # ========================================================================

    def needs_neighbor_observation(
        self,
        current_rate: float,
        lower_rate: float | None,
        upper_rate: float | None,
    ) -> Optional[str]:
        """
        Return which neighboring direction still lacks evidence.

        Preference:
            lower first, then upper.

        This is intentionally only a diagnostic/probing suggestion.
        """

        current_estimate = self.get_estimate(
            current_rate
        )

        if (
            current_estimate is None
            or current_estimate.count
            < self.config.min_observations
        ):
            return None

        if lower_rate is not None:

            lower = self.get_estimate(
                lower_rate
            )

            if (
                lower is None
                or lower.count < self.config.min_observations
            ):
                return "decrease"

        if upper_rate is not None:

            upper = self.get_estimate(
                upper_rate
            )

            if (
                upper is None
                or upper.count < self.config.min_observations
            ):
                return "increase"

        return None

    # ========================================================================
    # TABLE / SERIALIZATION
    # ========================================================================

    def as_dict(
        self,
    ) -> dict[str, dict[str, Any]]:
        """Return the compact evaluator state."""

        return {
            f"{rate:.2f}": estimate.as_dict()
            for rate, estimate in sorted(
                self.estimates.items()
            )
        }

    def reset(self) -> None:
        """Clear all online rate-level evidence."""

        self.estimates.clear()