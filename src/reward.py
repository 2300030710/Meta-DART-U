"""Interpretable trend-aware multi-objective reward for Adaptive DART.

The reward is designed to answer:

    "Did this policy interval improve validation behavior beyond
     what the recent training trend would already predict?"

The implementation is intentionally lightweight.

It does NOT:
- train another model,
- access the test set,
- perform expensive counterfactual DART runs,
- maintain a large history.

The immediate previous TrainingState provides the trend baseline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .trend_baseline import RobustTrendBaseline

from .training_monitor import TrainingState


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass(frozen=True)
class RewardConfig:
    # ------------------------------------------------------------------------
    # PRIMARY OBJECTIVE
    # ------------------------------------------------------------------------

    validation_improvement_weight: float = 1.0

    # How strongly we compare current improvement against recent natural
    # training progress.
    trend_baseline_weight: float = 1.0

    # Robust temporal baseline controls.
    trend_history_size: int = 6
    trend_min_history: int = 2
    trend_min_confidence: float = 0.50

    # Minimum residual improvement required before a change receives
    # meaningful positive credit.
    meaningful_action_improvement: float = 0.005

    # ------------------------------------------------------------------------
    # CLASSIFICATION QUALITY
    # ------------------------------------------------------------------------

    classification_quality_weight: float = 0.5
    accuracy_gain_weight: float = 0.5
    f1_gain_weight: float = 0.5

    # ------------------------------------------------------------------------
    # PENALTIES
    # ------------------------------------------------------------------------

    generalization_penalty_weight: float = 0.20
    instability_penalty_weight: float = 0.10

    # Small penalty only for an unsuccessful policy change.
    policy_change_penalty_weight: float = 0.01

    # ------------------------------------------------------------------------
    # STABILITY
    # ------------------------------------------------------------------------

    stability_reward_weight: float = 0.02

    stability_loss_threshold: float = 0.01
    stability_accuracy_threshold: float = 0.01

    # ------------------------------------------------------------------------
    # POLICY-CHANGE PENALTY
    # ------------------------------------------------------------------------

    policy_change_decay_rate: float = 0.02

    # This threshold now applies to ACTION-SPECIFIC improvement,
    # rather than raw validation improvement.
    change_threshold_for_free_pass: float = 0.01

    # ------------------------------------------------------------------------
    # NORMALIZATION
    # ------------------------------------------------------------------------

    loss_scale: float = 1.0
    classification_scale: float = 0.1
    gap_scale: float = 0.1

    # ------------------------------------------------------------------------
    # SAFEGUARDS
    # ------------------------------------------------------------------------

    max_generalization_penalty: float = 1.0
    max_instability_penalty: float = 1.0

    # ========================================================================
    # VALIDATION
    # ========================================================================

    def __post_init__(self) -> None:
        values = self.__dict__

        for name, value in values.items():

            if name in {
                "loss_scale",
                "classification_scale",
                "gap_scale",
            }:

                if value <= 0:
                    raise ValueError(
                        f"{name} must be positive"
                    )

            else:

                if value < 0:
                    raise ValueError(
                        f"{name} must be non-negative"
                    )

        if (
            self.accuracy_gain_weight
            + self.f1_gain_weight
            <= 0
        ):
            raise ValueError(
                "accuracy_gain_weight + "
                "f1_gain_weight must be > 0"
            )


# ============================================================================
# REWARD FUNCTION
# ============================================================================

class RewardFunction:
    """
    Calculate one scalar reward plus a full diagnostic breakdown.

    Main principle
    --------------
    Reward validation improvement relative to the recent training trend,
    not merely absolute improvement.

    This reduces the false-credit problem where every action receives
    positive reward simply because more boosting rounds improve the model.
    """

    def __init__(
        self,
        config: Optional[RewardConfig] = None,
    ):
        self.config = config or RewardConfig()
        self._trend = RobustTrendBaseline(
            history_size=self.config.trend_history_size,
            min_history=self.config.trend_min_history,
            min_confidence=self.config.trend_min_confidence,
        )

    # ========================================================================
    # NORMALIZATION HELPERS
    # ========================================================================

    @staticmethod
    def _tanh(
        value: float,
        scale: float,
    ) -> float:
        """Smoothly normalize a signed signal."""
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
    def _positive(
        value: float,
        scale: float,
        maximum: float,
    ) -> float:
        """Normalize a non-negative signal to a bounded range."""
        return float(
            min(
                max(
                    0.0,
                    float(value)
                    / max(
                        1e-8,
                        float(scale),
                    ),
                ),
                maximum,
            )
        )

    # ========================================================================
    # TREND BASELINE
    # ========================================================================

    def _natural_improvement_baseline(
        self,
        previous: TrainingState,
        raw_improvement: float,
    ):
        """Return a robust phase-aware baseline and confidence."""
        previous_improvement = max(0.0, -float(previous.delta_validation_loss))
        return self._trend.estimate(
            raw_improvement=raw_improvement,
            previous_improvement=previous_improvement,
        )

    # ========================================================================
    # CALCULATION
    # ========================================================================

    def calculate_with_details(
        self,
        previous: TrainingState,
        current: TrainingState,
        changed: bool,
        step: int = 0,
    ) -> Tuple[
        float,
        Dict[str, float],
    ]:
        """
        Calculate trend-aware reward and detailed diagnostics.
        """

        # ====================================================================
        # 1. RAW VALIDATION-LOSS IMPROVEMENT
        # ====================================================================

        # Positive means current validation loss improved.
        raw_val = (
            previous.validation_loss
            - current.validation_loss
        )

        # ====================================================================
        # 2. RECENT NATURAL IMPROVEMENT
        # ====================================================================

        trend = self._natural_improvement_baseline(previous, raw_val)
        natural_baseline = trend.expected_improvement

        # ====================================================================
        # 3. EXCESS / ACTION-SPECIFIC IMPROVEMENT
        # ====================================================================

        # This is the most important correction.
        #
        # Example:
        #
        #   current improvement = 0.032
        #   natural baseline    = 0.030
        #
        #   action-specific gain = 0.002
        #
        # The action no longer receives credit for the entire 0.032.

        excess_improvement = (
            raw_val
            - (
                self.config.trend_baseline_weight
                * natural_baseline
            )
        )

        # ====================================================================
        # 4. DEAD-BAND FOR TINY IMPROVEMENTS
        # ====================================================================

        # Tiny residuals should not repeatedly encourage policy movement.
        if abs(
            excess_improvement
        ) < self.config.meaningful_action_improvement:

            actionable_improvement = 0.0

        else:

            actionable_improvement = (
                excess_improvement
            )

        normalized_action_improvement = (
            self._tanh(
                actionable_improvement,
                self.config.loss_scale,
            )
        )

        # Confidence is deliberately zero during the first sparse intervals.
        # This prevents early boosting progress from being interpreted as
        # evidence for whichever rate happened to be selected first.
        if changed and trend.history_count < self.config.trend_min_history:
            # Early rate changes are exploration, not evidence: do not let the
            # natural first boosting gains teach the controller that the
            # selected rate caused the improvement. KEEP intervals can still
            # establish a useful baseline.
            val_credit = 0.0
        else:
            val_credit = max(trend.confidence, 1.0 if not changed else 0.0) * normalized_action_improvement
        val_weighted = (
            self.config.validation_improvement_weight
            * val_credit
        )

        # ====================================================================
        # 5. CLASSIFICATION QUALITY
        # ====================================================================

        raw_acc = (
            current.validation_accuracy
            - previous.validation_accuracy
        )

        raw_f1 = (
            current.validation_f1
            - previous.validation_f1
        )

        norm_acc = self._tanh(
            raw_acc,
            self.config.classification_scale,
        )

        norm_f1 = self._tanh(
            raw_f1,
            self.config.classification_scale,
        )

        total_cls = (
            self.config.accuracy_gain_weight
            + self.config.f1_gain_weight
        )

        acc_rel = (
            self.config.accuracy_gain_weight
            / total_cls
        )

        f1_rel = (
            self.config.f1_gain_weight
            / total_cls
        )

        acc_weighted = (
            self.config.classification_quality_weight
            * acc_rel
            * norm_acc
        )

        f1_weighted = (
            self.config.classification_quality_weight
            * f1_rel
            * norm_f1
        )

        cls_reward = (
            acc_weighted
            + f1_weighted
        )

        # ====================================================================
        # 6. GENERALIZATION DETERIORATION
        # ====================================================================

        previous_gap = max(
            0.0,
            float(
                previous.generalization_gap
            ),
        )

        current_gap = max(
            0.0,
            float(
                current.generalization_gap
            ),
        )

        gap_raw = max(
            0.0,
            current_gap
            - previous_gap,
        )

        gap_norm = self._positive(
            gap_raw,
            self.config.gap_scale,
            self.config.max_generalization_penalty,
        )

        gap_penalty = (
            self.config.generalization_penalty_weight
            * gap_norm
        )

        # ====================================================================
        # 7. VALIDATION INSTABILITY
        # ====================================================================

        # Positive delta means validation loss deteriorated.
        instability_raw = max(
            0.0,
            float(
                current.delta_validation_loss
            ),
        )

        instability_norm = self._positive(
            instability_raw,
            self.config.loss_scale,
            self.config.max_instability_penalty,
        )

        instability_penalty = (
            self.config.instability_penalty_weight
            * instability_norm
        )

        # ====================================================================
        # 8. STABILITY
        # ====================================================================

        stable = (
            abs(raw_val)
            <= self.config.stability_loss_threshold
            and
            abs(raw_acc)
            <= self.config.stability_accuracy_threshold
            and
            abs(raw_f1)
            <= self.config.stability_accuracy_threshold
        )

        # KEEP receives a small bonus when the system is stable.
        stability_reward = (
            self.config.stability_reward_weight
            if (
                not changed
                and stable
            )
            else 0.0
        )

        # ====================================================================
        # 9. POLICY-CHANGE PENALTY
        # ====================================================================

        change_penalty_raw = 0.0

        if changed:

            # A change is considered useful only when its
            # action-specific improvement is meaningful.
            if (
                excess_improvement
                < self.config.change_threshold_for_free_pass
            ):

                change_penalty_raw = math.exp(
                    -self.config.policy_change_decay_rate
                    * max(
                        0,
                        int(step),
                    )
                )

        change_penalty = (
            self.config.policy_change_penalty_weight
            * change_penalty_raw
        )

        # ====================================================================
        # 10. FINAL REWARD
        # ====================================================================

        final = float(
            val_weighted
            + cls_reward
            + stability_reward
            - gap_penalty
            - instability_penalty
            - change_penalty
        )

        # ====================================================================
        # 11. DETAILED LOGGING
        # ====================================================================

        details: Dict[str, float] = {

            # ---------------------------------------------------------------
            # Validation-loss trend
            # ---------------------------------------------------------------

            "val_improvement_raw":
                float(raw_val),

            "natural_improvement_baseline":
                float(natural_baseline),

            "trend_adjusted_improvement":
                float(excess_improvement),

            "trend_expected_improvement":
                float(natural_baseline),

            "trend_confidence":
                float(trend.confidence),

            "trend_history_count":
                float(trend.history_count),

            "trend_stable_history_count":
                float(trend.stable_history_count),

            "actionable_improvement":
                float(actionable_improvement),

            "val_improvement_normalized":
                float(
                    normalized_action_improvement
                ),

            "val_improvement_weighted":
                float(val_weighted),

            # ---------------------------------------------------------------
            # Accuracy
            # ---------------------------------------------------------------

            "accuracy_gain_raw":
                float(raw_acc),

            "accuracy_gain_normalized":
                float(norm_acc),

            "accuracy_gain_weighted":
                float(acc_weighted),

            # ---------------------------------------------------------------
            # F1
            # ---------------------------------------------------------------

            "f1_gain_raw":
                float(raw_f1),

            "f1_gain_normalized":
                float(norm_f1),

            "f1_gain_weighted":
                float(f1_weighted),

            # ---------------------------------------------------------------
            # Classification
            # ---------------------------------------------------------------

            "classification_signal":
                float(
                    acc_rel * norm_acc
                    + f1_rel * norm_f1
                ),

            "classification_quality_reward":
                float(cls_reward),

            # ---------------------------------------------------------------
            # Generalization
            # ---------------------------------------------------------------

            "previous_generalization_gap":
                float(previous_gap),

            "current_generalization_gap":
                float(current_gap),

            "gen_deterioration_raw":
                float(gap_raw),

            "gen_deterioration_normalized":
                float(gap_norm),

            "gen_penalty_weighted":
                float(gap_penalty),

            # ---------------------------------------------------------------
            # Instability
            # ---------------------------------------------------------------

            "instability_raw":
                float(instability_raw),

            "instability_normalized":
                float(instability_norm),

            "instability_weighted":
                float(instability_penalty),

            # ---------------------------------------------------------------
            # Stability
            # ---------------------------------------------------------------

            "is_stable":
                float(stable),

            "stability_reward":
                float(stability_reward),

            # ---------------------------------------------------------------
            # Policy change
            # ---------------------------------------------------------------

            "policy_changed":
                float(bool(changed)),

            "policy_change_penalty_raw":
                float(change_penalty_raw),

            "policy_change_penalty_weighted":
                float(change_penalty),

            # ---------------------------------------------------------------
            # Final
            # ---------------------------------------------------------------

            "final_reward":
                float(final),
        }

        # Record the current interval only after its reward has been computed.
        self._trend.observe(
            improvement=raw_val,
            stable=stable,
        )

        return (
            final,
            details,
        )

    # ========================================================================
    # SIMPLE API
    # ========================================================================

    def calculate(
        self,
        previous: TrainingState,
        current: TrainingState,
        changed: bool,
        step: int = 0,
    ) -> float:
        """Return only the scalar reward."""

        return self.calculate_with_details(
            previous,
            current,
            changed,
            step,
        )[0]