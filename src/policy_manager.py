"""Causal Adaptive DART policy manager with local rate-policy value tracking.

Architecture
------------
TrainingState
    ↓
ContextualBandit
    ↓
Candidate action
    ↓
Policy stability controls
    ↓
Adjacent rate-drop value tracker
    ↓
Bounded rate_drop change
    ↓
Non-overlapping evaluation window
    ↓
Trend-aware reward
    ↓
Bandit + local value update

Why the local value tracker exists
----------------------------------
The contextual bandit learns an action in context, but the current problem
is one-dimensional policy identification:

    rate_drop = 0.00, 0.05, 0.10, ... 0.30

A raw directional reward signal cannot reliably tell us whether a positive
reward means "increase dropout". This manager therefore records the observed
reward at the ACTUAL rate_drop level used during an interval.

Only neighboring rate levels are compared. This keeps exploration local,
cheap, interpretable, and appropriate for the small DART action space.

The tracker is a lightweight policy-memory component inside a single run.
It does not train another model and does not access the test set.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import math

from .contextual_bandit import (
    DECREASE,
    INCREASE,
    KEEP,
    ContextualBandit,
)
from .rate_policy_evaluator import RatePolicyEvaluator, RatePolicyEvaluatorConfig
from .reward import RewardFunction
from .training_monitor import TrainingState


RATE_DROP_TOLERANCE = 1e-9


# ============================================================================
# ACTIVE EVALUATION WINDOW
# ============================================================================

@dataclass
class ActiveEvaluationWindow:
    """Holds one action and its non-overlapping evaluation window."""

    context: list[float]
    action: int
    changed: bool
    initial_state: TrainingState

    # Actual rate_drop used during the interval being evaluated.
    new_rate_drop: float

    states_observed: list[TrainingState]
    window_size: int


# ============================================================================
# POLICY DECISION
# ============================================================================

@dataclass(frozen=True)
class PolicyDecision:
    """Result returned by PolicyManager.decide()."""

    context: list[float]

    action: int

    old_rate_drop: float

    new_rate_drop: float

    # Reward becoming available for the PREVIOUS action.
    reward: float | None

    state: TrainingState

    reward_action: int | None = None

    reward_context: list[float] | None = None

    reward_details: dict[str, float] | None = field(
        default=None
    )

    window_active: bool = False

    window_progress: int = 0

    window_required: int = 0

    new_action_selected: bool = False

    # Stability diagnostics.
    transition_penalty: float = 0.0

    forced_keep: bool = False

    hold_active: bool = False

    # Local value-tracker diagnostics.
    value_override: bool = False

    value_probe: bool = False

    trend_guard: bool = False

    low_risk_guard: bool = False
    anchor_guard: bool = False
    anchor_escape_evidence_count: int = 0

    current_rate_value: float = 0.0

    current_rate_count: int = 0

    lower_rate_value: float | None = None

    lower_rate_count: int = 0

    upper_rate_value: float | None = None

    upper_rate_count: int = 0

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["state"] = self.state.as_dict()
        return result


# ============================================================================
# POLICY MANAGER
# ============================================================================

class PolicyManager:
    """
    Coordinate contextual action selection, policy stability, and local
    rate-drop value tracking.

    Stability controls
    ------------------
    min_hold_steps:
        Number of completed adaptation decisions after an actual rate change
        before another change is normally allowed.

    weak_reward_threshold:
        Small rewards are insufficient evidence for an immediate policy move.

    strong_reward_threshold:
        Strong recent evidence can override normal hold restrictions.

    transition_penalty_weight:
        Diagnostic penalty for policy movement.

    reversal_penalty_weight:
        Additional diagnostic penalty for immediate direction reversal.

    Local value controls
    --------------------
    min_value_observations:
        Number of observations required before a rate level is considered
        sufficiently observed for direct comparison.

    min_value_advantage:
        Neighbor must outperform the current rate by at least this amount
        before the local tracker overrides the bandit.

    probe_unseen_neighbors:
        When the current rate is sufficiently established, allow exploration
        of an unobserved adjacent rate.

    rate_policy_evaluator:
        Separate lightweight validation-stage evaluator for observed rate levels.
    """

    def __init__(
        self,
        bandit: ContextualBandit,
        reward_function: RewardFunction,
        step_size: float = 0.05,
        min_rate_drop: float = 0.00,
        max_rate_drop: float = 0.30,
        max_rounds: int = 60,
        window_size: int = 1,
        context_dim: int = 7,
        max_loss: float = 5.0,
        min_hold_steps: int = 2,
        weak_reward_threshold: float = 0.01,
        strong_reward_threshold: float = 0.03,
        transition_penalty_weight: float = 0.01,
        reversal_penalty_weight: float = 0.04,
        min_value_observations: int = 2,
        min_value_advantage: float = 0.01,
        probe_unseen_neighbors: bool = True,
        conservative_trend_guard: bool = True,
        negative_reward_to_change: float = 0.005,
        dataset_risk_score: float = 0.5,
        dataset_confidence: float = 1.0,
        confidence_floor: float = 0.35,
        low_confidence_hold: bool = True,
        low_risk_threshold: float = 0.34,
        low_risk_change_margin: float = 0.07,
        low_risk_probe_budget: int = 1,
        evaluator_config: RatePolicyEvaluatorConfig | None = None,
        balanced_probing: bool = False,
        exploration_decisions: int = 6,
        probe_expansion_threshold: float = 0.03,
        anchor_rate_drop: float | None = None,
        anchor_protection_enabled: bool = True,
        small_dataset_anchor_protection: bool = True,
        small_dataset_anchor_until: int = 150,
        anchor_escape_reward_threshold: float = 0.04,
        anchor_escape_consecutive_windows: int = 2,
    ): 
        # ====================================================================
        # VALIDATION
        # ====================================================================

        if not (
            0.0
            <= min_rate_drop
            <= max_rate_drop
            <= 1.0
        ):
            raise ValueError(
                "Require 0 <= min_rate_drop <= max_rate_drop <= 1"
            )

        if (
            step_size <= 0
            or max_rounds <= 0
            or window_size <= 0
        ):
            raise ValueError(
                "step_size, max_rounds and window_size "
                "must be positive"
            )

        if context_dim not in (7, 10):
            raise ValueError(
                "context_dim must be 7 or 10"
            )

        bandit_dim = getattr(
            bandit,
            "context_size",
            None,
        )

        if (
            bandit_dim is not None
            and int(bandit_dim) != context_dim
        ):
            raise ValueError(
                "Context dimension mismatch: "
                f"PolicyManager={context_dim}, "
                f"ContextualBandit={bandit_dim}"
            )

        if max_loss <= 0:
            raise ValueError(
                "max_loss must be positive"
            )

        if min_hold_steps < 0:
            raise ValueError(
                "min_hold_steps must be non-negative"
            )

        if weak_reward_threshold < 0:
            raise ValueError(
                "weak_reward_threshold must be non-negative"
            )

        if strong_reward_threshold < 0:
            raise ValueError(
                "strong_reward_threshold must be non-negative"
            )

        if (
            strong_reward_threshold
            < weak_reward_threshold
        ):
            raise ValueError(
                "strong_reward_threshold must be >= "
                "weak_reward_threshold"
            )

        if transition_penalty_weight < 0:
            raise ValueError(
                "transition_penalty_weight must be non-negative"
            )

        if reversal_penalty_weight < 0:
            raise ValueError(
                "reversal_penalty_weight must be non-negative"
            )

        if min_value_observations < 1:
            raise ValueError(
                "min_value_observations must be >= 1"
            )

        if min_value_advantage < 0:
            raise ValueError(
                "min_value_advantage must be non-negative"
            )

        # ====================================================================
        # STORE CONFIGURATION
        # ====================================================================

        self.bandit = bandit

        self.reward_function = reward_function

        self.step_size = float(
            step_size
        )

        self.min_rate_drop = float(
            min_rate_drop
        )

        self.max_rate_drop = float(
            max_rate_drop
        )

        self.max_rounds = int(
            max_rounds
        )

        self.window_size = int(
            window_size
        )

        self.context_dim = int(
            context_dim
        )

        self.max_loss = float(
            max_loss
        )

        # Stability controls.
        self.min_hold_steps = int(
            min_hold_steps
        )

        self.weak_reward_threshold = float(
            weak_reward_threshold
        )

        self.strong_reward_threshold = float(
            strong_reward_threshold
        )

        self.transition_penalty_weight = float(
            transition_penalty_weight
        )

        self.reversal_penalty_weight = float(
            reversal_penalty_weight
        )

        # Local policy evaluator. It stores evidence by actual rate_drop
        # rather than interpreting action rewards as globally directional.
        self.min_value_observations = int(
            min_value_observations
        )

        self.min_value_advantage = float(
            min_value_advantage
        )

        self.probe_unseen_neighbors = bool(
            probe_unseen_neighbors
        )
        self.conservative_trend_guard = bool(conservative_trend_guard)
        self.negative_reward_to_change = float(negative_reward_to_change)
        if self.negative_reward_to_change < 0:
            raise ValueError("negative_reward_to_change must be non-negative")
        if not 0.0 <= dataset_risk_score <= 1.0:
            raise ValueError("dataset_risk_score must be in [0,1]")
        if not 0.0 <= dataset_confidence <= 1.0:
            raise ValueError("dataset_confidence must be in [0,1]")
        if not 0.0 < confidence_floor <= 1.0:
            raise ValueError("confidence_floor must be in (0,1]")
        if not 0.0 <= low_risk_threshold <= 1.0:
            raise ValueError("low_risk_threshold must be in [0,1]")
        if low_risk_change_margin < 0.0:
            raise ValueError("low_risk_change_margin must be non-negative")
        if low_risk_probe_budget < 0:
            raise ValueError("low_risk_probe_budget must be non-negative")

        self.dataset_risk_score = float(dataset_risk_score)
        self.dataset_confidence = float(dataset_confidence)
        self.confidence_floor = float(confidence_floor)
        self.low_confidence_hold = bool(low_confidence_hold)
        self.low_risk_threshold = float(low_risk_threshold)
        self.low_risk_change_margin = float(low_risk_change_margin)
        self.low_risk_probe_budget = int(low_risk_probe_budget)
        self.low_risk_probes_used = 0

        self.rate_policy_evaluator = RatePolicyEvaluator(evaluator_config)

        if exploration_decisions < 0:
            raise ValueError("exploration_decisions must be non-negative")
        if probe_expansion_threshold < 0:
            raise ValueError("probe_expansion_threshold must be non-negative")
        if anchor_rate_drop is not None and not min_rate_drop <= anchor_rate_drop <= max_rate_drop:
            raise ValueError("anchor_rate_drop must lie within rate-drop bounds")
        if small_dataset_anchor_until < 0:
            raise ValueError("small_dataset_anchor_until must be non-negative")
        if anchor_escape_reward_threshold < 0:
            raise ValueError("anchor_escape_reward_threshold must be non-negative")
        if anchor_escape_consecutive_windows < 1:
            raise ValueError("anchor_escape_consecutive_windows must be >= 1")
        self.balanced_probing = bool(balanced_probing)
        self.exploration_decisions = int(exploration_decisions)
        self.probe_expansion_threshold = float(probe_expansion_threshold)

        # Dataset-derived anchor protection.  The initial policy is a prior,
        # not an oracle, but on small/low-evidence datasets we should not
        # abandon a conservative anchor after a single noisy window.  This
        # protects the exact failure mode seen on Wine without disabling
        # exploration on larger/higher-evidence datasets.
        self.anchor_rate_drop = float(min_rate_drop if anchor_rate_drop is None else anchor_rate_drop)
        self.anchor_protection_enabled = bool(anchor_protection_enabled)
        self.small_dataset_anchor_protection = bool(small_dataset_anchor_protection)
        self.small_dataset_anchor_until = int(small_dataset_anchor_until)
        self.anchor_escape_reward_threshold = float(anchor_escape_reward_threshold)
        self.anchor_escape_consecutive_windows = int(anchor_escape_consecutive_windows)
        self.anchor_escape_evidence_count = 0
        self.anchor_escape_attempts = 0
        self.small_dataset = False

        # ====================================================================
        # STATE
        # ====================================================================

        self.change_count = 0

        self.reward_update_count = 0

        self.active_window: Optional[
            ActiveEvaluationWindow
        ] = None

        # Last completed action.
        self.last_action: int | None = None

        # Reward received for the last completed action.
        self.last_reward: float | None = None

        # Number of adaptation decisions since the latest rate change.
        self.hold_steps_remaining = 0

        # Previous action that actually changed rate_drop.
        self.last_changed_action: int | None = None

        # Direction-reversal counter.
        self.reversal_count = 0

        # KEEP suppressions.
        self.forced_keep_count = 0

        # Most recent transition penalty.
        self.last_transition_penalty = 0.0

        # Diagnostics.
        self.last_value_override = False

        self.last_value_probe = False

        # Structured local-probing state.  The sequence walks one grid step at
        # a time around the dataset-derived starting rate, so the controller
        # cannot spend its entire early budget drifting in only one direction.
        self.decision_count = 0
        self.probe_anchor_rate: float | None = None
        self.probe_targets: list[float] = []
        self.probe_target_index = 0
        self.last_probe_direction: int | None = None
        self.probe_successes = 0

    # ========================================================================
    # RATE QUANTIZATION
    # ========================================================================

    def _rate_key(
        self,
        value: float,
    ) -> float:
        """
        Convert a floating rate_drop into a stable discrete key.

        Avoids accumulation of binary floating-point noise such as:

            0.15000000000000002
        """

        value = np_clip(
            value,
            self.min_rate_drop,
            self.max_rate_drop,
        )

        return float(
            round(
                value,
                10,
            )
        )

    def _rate_levels(self) -> list[float]:
        """Return the discrete rate-drop grid supported by this manager."""

        span = (
            self.max_rate_drop
            - self.min_rate_drop
        )

        steps = int(
            round(
                span
                / self.step_size
            )
        )

        levels = []

        for index in range(
            steps + 1
        ):
            value = (
                self.min_rate_drop
                + index
                * self.step_size
            )

            if value <= (
                self.max_rate_drop
                + RATE_DROP_TOLERANCE
            ):
                levels.append(
                    self._rate_key(
                        value
                    )
                )

        # Ensure upper boundary is present.
        max_key = self._rate_key(
            self.max_rate_drop
        )

        if not levels or not math.isclose(
            levels[-1],
            max_key,
            abs_tol=RATE_DROP_TOLERANCE,
        ):
            levels.append(
                max_key
            )

        return levels

    def _neighboring_rates(
        self,
        current_rate: float,
    ) -> tuple[
        float | None,
        float | None,
    ]:
        """Return immediate lower and upper rate levels."""

        levels = self._rate_levels()

        current = self._rate_key(
            current_rate
        )

        lower = None
        upper = None

        for index, level in enumerate(
            levels
        ):
            if math.isclose(
                level,
                current,
                abs_tol=RATE_DROP_TOLERANCE,
            ):

                if index > 0:
                    lower = levels[
                        index - 1
                    ]

                if index < len(levels) - 1:
                    upper = levels[
                        index + 1
                    ]

                break

        return lower, upper

    # ========================================================================
    # LOCAL RATE-POLICY EVALUATION
    # ========================================================================

    def _update_rate_value(
        self,
        rate: float,
        previous: TrainingState,
        current: TrainingState,
    ) -> None:
        """Record validation-stage evidence for the actual rate level."""

        self.rate_policy_evaluator.update(
            rate_drop=rate,
            previous=previous,
            current=current,
        )

    def _local_value_preference(
        self,
        current_rate: float,
        valid_actions: list[int],
    ) -> tuple[int | None, bool, bool]:
        """Use the separate evaluator for neighbor comparison/probing."""

        lower_rate, upper_rate = self._neighboring_rates(current_rate)

        comparison = self.rate_policy_evaluator.compare_neighbors(
            current_rate=current_rate,
            lower_rate=lower_rate,
            upper_rate=upper_rate,
        )

        preferred = comparison.get("preferred_direction")

        if preferred == "decrease" and DECREASE in valid_actions:
            return DECREASE, True, False

        if preferred == "increase" and INCREASE in valid_actions:
            return INCREASE, True, False

        if self.probe_unseen_neighbors:
            needed = self.rate_policy_evaluator.needs_neighbor_observation(
                current_rate=current_rate,
                lower_rate=lower_rate,
                upper_rate=upper_rate,
            )

            if needed == "decrease" and DECREASE in valid_actions:
                return None, False, True

            if needed == "increase" and INCREASE in valid_actions:
                return None, False, True

        return None, False, False

    def _select_unseen_neighbor(
        self,
        current_rate: float,
        valid_actions: list[int],
        candidate_action: int,
    ) -> int | None:
        """Select an unseen adjacent rate using the evaluator state."""

        lower_rate, upper_rate = self._neighboring_rates(current_rate)

        lower_unseen = False
        upper_unseen = False

        if lower_rate is not None:
            lower_estimate = self.rate_policy_evaluator.get_estimate(
                lower_rate
            )
            lower_unseen = (
                lower_estimate is None
                or lower_estimate.count == 0
            )

        if upper_rate is not None:
            upper_estimate = self.rate_policy_evaluator.get_estimate(
                upper_rate
            )
            upper_unseen = (
                upper_estimate is None
                or upper_estimate.count == 0
            )

        # Honor the bandit's candidate when it points to an unseen neighbor.
        if candidate_action == DECREASE and DECREASE in valid_actions and lower_unseen:
            return DECREASE

        if candidate_action == INCREASE and INCREASE in valid_actions and upper_unseen:
            return INCREASE

        # Prefer the lower neighbor when it is the only unseen neighbor.
        if lower_unseen and not upper_unseen and DECREASE in valid_actions:
            return DECREASE

        if upper_unseen and not lower_unseen and INCREASE in valid_actions:
            return INCREASE

        # When both are unseen, alternate based on the most recent actual
        # change direction; otherwise start with the lower neighbor.
        if lower_unseen and upper_unseen:
            if self.last_changed_action == INCREASE and DECREASE in valid_actions:
                return DECREASE
            if self.last_changed_action == DECREASE and INCREASE in valid_actions:
                return INCREASE
            if DECREASE in valid_actions:
                return DECREASE
            if INCREASE in valid_actions:
                return INCREASE

        return None

    # ========================================================================
    # CONTEXT
    # ========================================================================

    def build_context(
        self,
        state: TrainingState,
    ) -> list[float]:
        """Build the canonical normalized context."""

        context = (
            state.to_normalized_feature_vector(
                max_boosting_rounds=self.max_rounds,
                context_dim=self.context_dim,
                max_loss=self.max_loss,
            )
            .astype(float)
            .tolist()
        )

        if len(context) != self.context_dim:
            raise ValueError(
                "TrainingState returned unexpected "
                f"context size: {len(context)}"
            )

        if self.context_dim == 7:
            bounded = (
                0,
                1,
                2,
                3,
                6,
            )
            signed = (
                4,
                5,
            )
        else:
            bounded = (
                0,
                1,
                2,
                3,
                4,
                9,
            )
            signed = (
                5,
                6,
                7,
                8,
            )

        if any(
            not 0.0 <= context[i] <= 1.0
            for i in bounded
        ):
            raise ValueError(
                "Bounded context feature outside [0, 1]: "
                f"{context}"
            )

        if any(
            not -1.0 <= context[i] <= 1.0
            for i in signed
        ):
            raise ValueError(
                "Signed context feature outside [-1, 1]: "
                f"{context}"
            )

        return context

    # ========================================================================
    # VALID ACTIONS
    # ========================================================================

    def _valid_actions(
        self,
        rate_drop: float,
    ) -> list[int]:
        """Return actions respecting current rate_drop bounds."""

        actions = [KEEP]

        if (
            rate_drop
            > self.min_rate_drop
            + RATE_DROP_TOLERANCE
        ):
            actions.append(
                DECREASE
            )

        if (
            rate_drop
            < self.max_rate_drop
            - RATE_DROP_TOLERANCE
        ):
            actions.append(
                INCREASE
            )

        return actions

    # ========================================================================
    # APPLY ACTION
    # ========================================================================

    def _apply_action(
        self,
        action: int,
        old_rate_drop: float,
    ) -> float:
        """Apply a bounded rate_drop action."""

        if action == DECREASE:
            value = (
                old_rate_drop
                - self.step_size
            )

        elif action == INCREASE:
            value = (
                old_rate_drop
                + self.step_size
            )

        elif action == KEEP:
            value = old_rate_drop

        else:
            raise ValueError(
                f"Unknown action {action}"
            )

        return float(
            np_clip(
                value,
                self.min_rate_drop,
                self.max_rate_drop,
            )
        )

    # ========================================================================
    # ACTION RELATIONSHIP
    # ========================================================================

    @staticmethod
    def _is_reversal(
        previous_action: int | None,
        current_action: int,
    ) -> bool:
        """Return True for immediate direction reversals."""

        return (
            (
                previous_action == INCREASE
                and current_action == DECREASE
            )
            or
            (
                previous_action == DECREASE
                and current_action == INCREASE
            )
        )

    # ========================================================================
    # HOLD POLICY
    # ========================================================================

    def _should_force_keep(
        self,
        proposed_action: int,
    ) -> tuple[
        bool,
        str,
    ]:
        """Decide whether the proposed change should be suppressed."""

        if proposed_action == KEEP:
            return (
                False,
                "keep",
            )

        # Strong recent evidence can override a hold.
        if (
            self.last_reward is not None
            and abs(
                self.last_reward
            )
            >= self.strong_reward_threshold
        ):
            return (
                False,
                "strong_evidence",
            )

        if self.hold_steps_remaining > 0:
            return (
                True,
                "minimum_hold",
            )

        if (
            self.last_reward is not None
            and abs(
                self.last_reward
            )
            < self.weak_reward_threshold
        ):
            return (
                True,
                "weak_evidence",
            )

        return (
            False,
            "change_allowed",
        )

    # ========================================================================
    # TRANSITION PENALTY
    # ========================================================================

    def _transition_penalty(
        self,
        previous_action: int | None,
        current_action: int,
        changed: bool,
    ) -> tuple[
        float,
        bool,
    ]:
        """Calculate lightweight policy-transition diagnostics."""

        if not changed:
            return (
                0.0,
                False,
            )

        penalty = (
            self.transition_penalty_weight
        )

        reversal = self._is_reversal(
            previous_action,
            current_action,
        )

        if reversal:
            penalty += (
                self.reversal_penalty_weight
            )

        return (
            float(penalty),
            reversal,
        )

    # ========================================================================
    # REWARD
    # ========================================================================

    def _reward_active(
        self,
    ) -> tuple[
        float,
        dict[str, float],
    ]:
        """Evaluate the active policy interval."""

        if (
            self.active_window is None
            or not self.active_window.states_observed
        ):
            raise RuntimeError(
                "No observed active window"
            )

        final = (
            self.active_window
            .states_observed[-1]
        )

        reward, details = (
            self.reward_function.calculate_with_details(
                self.active_window.initial_state,
                final,
                self.active_window.changed,
                final.boosting_round,
            )
        )

        details = dict(
            details
        )

        details[
            "active_action"
        ] = float(
            self.active_window.action
        )

        details[
            "active_rate_drop"
        ] = float(
            self.active_window.new_rate_drop
        )

        details[
            "active_window_size"
        ] = float(
            self.active_window.window_size
        )

        return (
            float(reward),
            details,
        )

    # ========================================================================
    # BANDIT CANDIDATE
    # ========================================================================

    def _select_candidate_action(
        self,
        context: list[float],
        valid_actions: list[int],
    ) -> int:
        """Ask the contextual bandit for a candidate."""

        selection = self.bandit.select_action(
            context,
            valid_actions=valid_actions,
        )

        action = int(
            selection.action
        )

        if action not in valid_actions:
            raise RuntimeError(
                "Bandit selected an invalid action: "
                f"{action}"
            )

        return action

    # ========================================================================
    # BALANCED LOCAL EXPLORATION
    # ========================================================================

    def _start_balanced_probe(self, anchor_rate: float) -> None:
        """Create a conservative local probe around the starting rate.

        Only the immediate neighbors of the dataset-derived starting rate are
        probed initially.  This avoids the previous failure mode where a
        warm-up sweep could force every dataset toward 0.30 regardless of its
        evidence.  Wider exploration is left to the normal rate-value tracker
        when a neighboring rate demonstrates a real advantage.
        """
        levels = self._rate_levels()
        anchor = self._rate_key(anchor_rate)
        try:
            anchor_idx = min(range(len(levels)), key=lambda i: abs(levels[i] - anchor))
        except ValueError:
            self.probe_targets = []
            return

        targets: list[float] = []
        if anchor_idx + 1 < len(levels):
            targets.extend([levels[anchor_idx + 1], anchor])
        if anchor_idx - 1 >= 0:
            targets.extend([levels[anchor_idx - 1], anchor])
        self.probe_anchor_rate = anchor
        self.probe_targets = targets
        self.probe_target_index = 0

    def _structured_probe_action(
        self,
        current_rate: float,
        valid_actions: list[int],
    ) -> int | None:
        """Probe each immediate neighbor once, then return to exploitation."""
        if not self.balanced_probing or self.exploration_decisions <= 0:
            return None

        if self.probe_anchor_rate is None:
            self._start_balanced_probe(current_rate)

        current = self._rate_key(current_rate)
        while self.probe_target_index < len(self.probe_targets):
            target = self.probe_targets[self.probe_target_index]
            if math.isclose(target, current, abs_tol=RATE_DROP_TOLERANCE):
                self.probe_target_index += 1
                continue
            if target > current and INCREASE in valid_actions:
                return INCREASE
            if target < current and DECREASE in valid_actions:
                return DECREASE
            self.probe_target_index += 1
        return None

    def _local_confidence(self, current_rate: float) -> float:
        """Confidence that the current rate choice is evidence-supported."""
        lower, upper = self._neighboring_rates(current_rate)
        values = []
        for rate in (lower, upper):
            if rate is None:
                continue
            est = self.rate_policy_evaluator.get_estimate(rate)
            if est is not None and est.count:
                values.append(float(est.count))
        current = self.rate_policy_evaluator.get_estimate(current_rate)
        current_n = float(current.count) if current is not None else 0.0
        evidence = min(1.0, (current_n + sum(values)) / 6.0)
        if not values or current is None:
            margin_conf = 0.25
        else:
            neighbor_scores = []
            for rate in (lower, upper):
                if rate is not None:
                    est = self.rate_policy_evaluator.get_estimate(rate)
                    if est is not None and est.count:
                        neighbor_scores.append(est.mean_score)
            spread = max(neighbor_scores + [current.mean_score]) - min(neighbor_scores + [current.mean_score])
            margin_conf = min(1.0, spread / max(self.min_value_advantage * 4.0, 1e-6))
        return float(np_clip(0.55 * self.dataset_confidence + 0.25 * evidence + 0.20 * margin_conf, 0.0, 1.0))

    def configure_anchor_protection(self, *, n_samples: int, anchor_rate_drop: float | None = None) -> None:
        """Configure dataset-aware protection around the initial policy anchor.

        The manager is constructed before the profile is passed in by the
        training runner, so the sample-count-dependent part is configured
        explicitly here.  This keeps the policy manager independent of the
        DatasetProfile class and preserves testability.
        """
        self.small_dataset = int(n_samples) <= self.small_dataset_anchor_until
        if anchor_rate_drop is not None:
            if not self.min_rate_drop <= anchor_rate_drop <= self.max_rate_drop:
                raise ValueError("anchor_rate_drop outside manager bounds")
            self.anchor_rate_drop = self._rate_key(anchor_rate_drop)

    def _anchor_escape_allowed(self, candidate_action: int, current_rate: float) -> tuple[bool, str]:
        """Decide whether the controller has enough evidence to leave its anchor."""
        if not self.anchor_protection_enabled or candidate_action == KEEP:
            return True, "not_applicable"

        prospective = self._apply_action(candidate_action, current_rate)
        moving_away = abs(prospective - self.anchor_rate_drop) > RATE_DROP_TOLERANCE
        if not moving_away:
            # Returning to the anchor is always allowed.
            return True, "return_to_anchor"

        protection_active = self.small_dataset_anchor_protection and self.small_dataset
        if not protection_active:
            return True, "protection_inactive"

        if self.anchor_escape_evidence_count >= self.anchor_escape_consecutive_windows:
            return True, "sufficient_anchor_evidence"

        return False, "small_dataset_anchor_protection"

    # ========================================================================
    # DECIDE
    # ========================================================================

    def decide(
        self,
        state: TrainingState,
    ) -> PolicyDecision:
        """
        Observe the active interval, assign its reward, then select the next
        policy action.
        """

        reward: float | None = None

        reward_action: int | None = None

        reward_context: list[float] | None = None

        reward_details: dict[str, float] | None = None

        forced_keep = False

        hold_active = False

        transition_penalty = 0.0

        value_override = False

        value_probe = False
        trend_guard = False

        # ====================================================================
        # 1. COMPLETE ACTIVE EVALUATION WINDOW
        # ====================================================================

        if self.active_window is not None:

            active = self.active_window

            active.states_observed.append(
                state
            )

            progress = len(
                active.states_observed
            )

            if progress < active.window_size:

                return PolicyDecision(
                    context=list(
                        active.context
                    ),

                    action=active.action,

                    old_rate_drop=float(
                        active.new_rate_drop
                    ),

                    new_rate_drop=float(
                        active.new_rate_drop
                    ),

                    reward=None,

                    state=state,

                    window_active=True,

                    window_progress=progress,

                    window_required=active.window_size,

                    new_action_selected=False,

                    hold_active=(
                        self.hold_steps_remaining > 0
                    ),
                )

            # ------------------------------------------------------------
            # Calculate reward for the COMPLETED rate level.
            # ------------------------------------------------------------

            reward, reward_details = (
                self._reward_active()
            )

            # ------------------------------------------------------------
            # Update the contextual bandit for the action that actually
            # produced the evaluated interval.
            # ------------------------------------------------------------

            self.bandit.update(
                active.context,
                active.action,
                reward,
            )

            self.reward_update_count += 1

            reward_action = (
                active.action
            )

            reward_context = list(
                active.context
            )

            # ------------------------------------------------------------
            # Update the LOCAL RATE VALUE.
            #
            # Crucially, reward is assigned to the actual rate level,
            # not interpreted as evidence that the direction itself is
            # universally good.
            # ------------------------------------------------------------

            self._update_rate_value(
                rate=active.new_rate_drop,
                previous=active.initial_state,
                current=active.states_observed[-1],
            )

            self.last_action = (
                active.action
            )

            self.last_reward = float(
                reward
            )

            # Count only repeated, strong evidence while the controller is
            # evaluating a non-anchor rate.  This is deliberately conservative:
            # one noisy validation window must not permanently redefine the
            # dataset prior.
            active_is_away_from_anchor = not math.isclose(
                active.new_rate_drop,
                self.anchor_rate_drop,
                abs_tol=RATE_DROP_TOLERANCE,
            )
            if active_is_away_from_anchor and reward >= self.anchor_escape_reward_threshold:
                self.anchor_escape_evidence_count += 1
            elif active_is_away_from_anchor:
                self.anchor_escape_evidence_count = 0

            # A genuinely good probe earns permission to expand one step
            # farther in the same direction.  This is evidence-driven
            # exploration: clean datasets are not swept to 0.30, while a
            # difficult dataset can progressively discover a useful higher
            # dropout region.
            if (
                self.balanced_probing
                and self.last_probe_direction in (DECREASE, INCREASE)
                and reward >= self.probe_expansion_threshold
            ):
                direction = self.last_probe_direction
                current_probe_rate = float(active.new_rate_drop)
                expanded = (
                    current_probe_rate - self.step_size
                    if direction == DECREASE
                    else current_probe_rate + self.step_size
                )
                expanded = self._rate_key(expanded)
                if (
                    self.min_rate_drop - RATE_DROP_TOLERANCE
                    <= expanded
                    <= self.max_rate_drop + RATE_DROP_TOLERANCE
                    and expanded not in self.probe_targets
                ):
                    self.probe_targets.append(expanded)
                    self.probe_successes += 1
            self.last_probe_direction = None

            # ------------------------------------------------------------
            # Reduce remaining hold.
            # ------------------------------------------------------------

            if self.hold_steps_remaining > 0:
                self.hold_steps_remaining -= 1

            self.active_window = None

        self.decision_count += 1

        # ====================================================================
        # 2. BUILD CONTEXT
        # ====================================================================

        context = self.build_context(
            state
        )

        old = float(
            np_clip(
                state.rate_drop,
                self.min_rate_drop,
                self.max_rate_drop,
            )
        )

        valid_actions = self._valid_actions(
            old
        )

        # ====================================================================
        # 3. BANDIT CANDIDATE
        # ====================================================================

        candidate_action = (
            self._select_candidate_action(
                context,
                valid_actions,
            )
        )

        # ====================================================================
        # 4. LOCAL RATE-VALUE ANALYSIS
        # ====================================================================

        (
            value_preference,
            value_override,
            should_probe,
        ) = self._local_value_preference(
            old,
            valid_actions,
        )

        # --------------------------------------------------------------------
        # If sufficiently observed neighboring values clearly outperform the
        # current rate, move toward the better neighbor.
        # --------------------------------------------------------------------

        if value_preference is not None:
            local_confidence = self._local_confidence(old)
            if local_confidence >= self.confidence_floor:
                candidate_action = value_preference
            elif self.low_confidence_hold:
                candidate_action = KEEP

        # --------------------------------------------------------------------
        # If local value tracking requests exploration of an unseen neighbor,
        # probe only one adjacent rate rather than jumping across the whole
        # search space.
        # --------------------------------------------------------------------

        elif (
            should_probe
            and self.probe_unseen_neighbors
        ):

            probe_action = (
                self._select_unseen_neighbor(
                    old,
                    valid_actions,
                    candidate_action,
                )
            )

            if probe_action is not None:
                candidate_action = (
                    probe_action
                )
                value_probe = True

        # ====================================================================
        # 5. BALANCED EXPLORATION WARM-UP
        # ====================================================================
        # The old heuristic could repeatedly choose the lower unseen neighbor.
        # On short runs this created a systematic downward bias and prevented
        # the controller from ever observing useful higher-rate regions.
        # During the first few decisions, use a deterministic one-step probe
        # path around the dataset-derived initial rate.
        if self.decision_count <= self.exploration_decisions:
            probe_action = self._structured_probe_action(old, valid_actions)
            if probe_action is not None:
                candidate_action = probe_action
                value_probe = True
                self.last_probe_direction = probe_action

        # ====================================================================
        # 5. LOW-RISK DATASET GUARD
        # ====================================================================
        # Clean/low-risk datasets often have a good no-dropout policy.  In that
        # regime exploration is only justified by strong local evidence.  This
        # prevents the controller from degrading a strong fixed baseline just
        # because the bandit warm-up happened to select INCREASE.
        low_risk_guard = False
        if self.dataset_risk_score < self.low_risk_threshold and candidate_action != KEEP:
            prospective_new_rate = self._apply_action(candidate_action, old)
            returning_to_anchor = (
                self.probe_anchor_rate is not None
                and math.isclose(
                    prospective_new_rate,
                    self.probe_anchor_rate,
                    abs_tol=RATE_DROP_TOLERANCE,
                )
            )
            # A move that returns the policy to the dataset-derived anchor
            # rate can only reduce risk relative to the current (already
            # probed-away) rate, never increase it. It is therefore always
            # permitted and never consumes probe budget. Without this
            # exemption, the outbound leg of a structured probe consumes the
            # entire budget and the inbound (return-to-anchor) leg is then
            # blocked by this same guard, permanently stranding the
            # controller away from the safe prior after exactly one probe.
            if returning_to_anchor:
                pass
            # Permit one local counterfactual-style probe on a clean dataset.
            # After that probe, require stronger evidence; this keeps the
            # adaptive policy close to a good fixed baseline.
            elif value_probe and self.low_risk_probes_used < self.low_risk_probe_budget:
                self.low_risk_probes_used += 1
            else:
                low_risk_guard = True
                candidate_action = KEEP
                value_probe = False

        # ====================================================================
        # 5. SMALL-DATASET ANCHOR GUARD
        # ====================================================================
        # Wine exposed a subtle failure mode: the initial-policy generator
        # correctly selected rate_drop=0 for a low-evidence small dataset, but
        # the later exploration layer treated the anchor as disposable because
        # the dataset risk score sat just above the low-risk threshold.  The
        # initial prior should be given stronger protection when evidence is
        # sparse.  A probe is allowed only after repeated strong evidence;
        # returning to the anchor is never blocked.
        anchor_guard = False
        anchor_guard_reason = "not_applicable"
        if candidate_action != KEEP:
            allowed, anchor_guard_reason = self._anchor_escape_allowed(candidate_action, old)
            if not allowed:
                prospective = self._apply_action(candidate_action, old)
                if math.isclose(prospective, self.anchor_rate_drop, abs_tol=RATE_DROP_TOLERANCE):
                    pass
                else:
                    candidate_action = KEEP
                    value_probe = False
                    anchor_guard = True

        # ====================================================================
        # 6. TREND GUARD / HYSTERESIS
        # ====================================================================
        # A common failure mode is treating every short-term validation gain
        # as evidence for another rate change. If the last evaluated interval
        # was already positive, keep the current rate unless local evidence
        # explicitly asks for a probe or a sufficiently strong neighbor. This
        # makes the heuristic exploit a healthy rate instead of oscillating.
        if (
            self.conservative_trend_guard
            and candidate_action != KEEP
            and self.last_reward is not None
            and self.last_reward >= -self.negative_reward_to_change
            and not value_override
            and not value_probe
        ):
            candidate_action = KEEP
            trend_guard = True

        # ====================================================================
        # 6. CONFIDENCE GATE
        # ====================================================================
        # Do not make a costly rate change merely because one heuristic or
        # one bandit estimate is noisy. Low-confidence states stay put unless
        # the controller is explicitly probing an unseen neighbor.
        local_confidence = self._local_confidence(old)
        confidence_gate = False
        if (
            self.low_confidence_hold
            and local_confidence < self.confidence_floor
            and candidate_action != KEEP
            and not value_probe
            and not value_override
            and not (
                self.last_reward is not None
                and abs(self.last_reward) >= self.strong_reward_threshold
            )
        ):
            candidate_action = KEEP
            confidence_gate = True

        # ====================================================================
        # 7. HOLD / WEAK EVIDENCE
        # ====================================================================

        force_keep, keep_reason = (
            self._should_force_keep(
                candidate_action
            )
        )

        if force_keep and not value_probe:

            action = KEEP

            forced_keep = True

            self.forced_keep_count += 1

            if (
                keep_reason
                == "minimum_hold"
            ):
                hold_active = True

        else:

            action = candidate_action

        if action not in valid_actions:

            action = KEEP

            forced_keep = True

        # ====================================================================
        # 6. APPLY ACTION
        # ====================================================================

        new = self._apply_action(
            action,
            old,
        )

        changed = (
            abs(
                new - old
            )
            > RATE_DROP_TOLERANCE
        )

        if value_probe and changed and self.probe_target_index < len(self.probe_targets):
            self.probe_target_index += 1

        # ====================================================================
        # 7. TRANSITION / REVERSAL CONTROL
        # ====================================================================

        (
            transition_penalty,
            reversal,
        ) = self._transition_penalty(
            previous_action=self.last_action,
            current_action=action,
            changed=changed,
        )

        if reversal:

            self.reversal_count += 1

        self.last_transition_penalty = (
            transition_penalty
        )

        # Unsupported immediate reversal becomes KEEP unless recent evidence
        # is genuinely strong.
        if (
            reversal
            and not value_probe
            and not (
                self.last_reward is not None
                and abs(
                    self.last_reward
                )
                >= self.strong_reward_threshold
            )
        ):

            action = KEEP

            forced_keep = True

            self.forced_keep_count += 1

            new = old

            changed = False

            transition_penalty = 0.0

        # ====================================================================
        # 8. START / RESET HOLD AFTER ACTUAL CHANGE
        # ====================================================================

        if changed:

            self.change_count += 1

            self.hold_steps_remaining = (
                self.min_hold_steps
            )

            self.last_changed_action = (
                action
            )

        # ====================================================================
        # 9. RATE VALUE DIAGNOSTICS
        # ====================================================================

        current_estimate = self.rate_policy_evaluator.get_estimate(old)

        lower_rate, upper_rate = self._neighboring_rates(old)

        lower_estimate = (
            self.rate_policy_evaluator.get_estimate(lower_rate)
            if lower_rate is not None
            else None
        )

        upper_estimate = (
            self.rate_policy_evaluator.get_estimate(upper_rate)
            if upper_rate is not None
            else None
        )

        # ====================================================================
        # 10. REWARD DETAILS
        # ====================================================================

        if reward_details is not None:

            reward_details = dict(
                reward_details
            )

            reward_details[
                "policy_transition_penalty"
            ] = float(
                transition_penalty
            )

            reward_details[
                "policy_reversal"
            ] = float(
                reversal
            )

            reward_details[
                "forced_keep"
            ] = float(
                forced_keep
            )

            reward_details[
                "hold_active"
            ] = float(
                hold_active
            )

            reward_details[
                "value_override"
            ] = float(
                value_override
            )

            reward_details[
                "value_probe"
            ] = float(
                value_probe
            )
            reward_details[
                "trend_guard"
            ] = float(
                trend_guard
            )
            reward_details[
                "low_risk_guard"
            ] = float(
                low_risk_guard
            )
            reward_details[
                "dataset_risk_score"
            ] = float(
                self.dataset_risk_score
            )
            reward_details[
                "dataset_confidence"
            ] = float(self.dataset_confidence)
            reward_details[
                "local_confidence"
            ] = float(local_confidence)
            reward_details[
                "confidence_gate"
            ] = float(confidence_gate)

            reward_details[
                "anchor_guard"
            ] = float(anchor_guard)

            reward_details[
                "anchor_guard_reason"
            ] = float({
                "not_applicable": 0,
                "return_to_anchor": 1,
                "protection_inactive": 2,
                "sufficient_anchor_evidence": 3,
                "small_dataset_anchor_protection": 4,
            }.get(anchor_guard_reason, -1))

            reward_details[
                "anchor_escape_evidence_count"
            ] = float(self.anchor_escape_evidence_count)

            reward_details[
                "current_rate_value"
            ] = float(
                current_estimate.mean_score
                if current_estimate
                is not None
                else 0.0
            )
            reward_details[
                "current_rate_adjusted_value"
            ] = float(
                self.rate_policy_evaluator.get_adjusted_score(old)
                if self.rate_policy_evaluator.get_adjusted_score(old) is not None
                else 0.0
            )

            reward_details[
                "current_rate_count"
            ] = float(
                current_estimate.count
                if current_estimate
                is not None
                else 0
            )

            reward_details[
                "lower_rate_value"
            ] = float(
                lower_estimate.mean_score
                if lower_estimate
                is not None
                else 0.0
            )
            reward_details[
                "lower_rate_adjusted_value"
            ] = float(
                self.rate_policy_evaluator.get_adjusted_score(lower_rate)
                if lower_rate is not None and self.rate_policy_evaluator.get_adjusted_score(lower_rate) is not None
                else 0.0
            )

            reward_details[
                "lower_rate_count"
            ] = float(
                lower_estimate.count
                if lower_estimate
                is not None
                else 0
            )

            reward_details[
                "upper_rate_value"
            ] = float(
                upper_estimate.mean_score
                if upper_estimate
                is not None
                else 0.0
            )
            reward_details[
                "upper_rate_adjusted_value"
            ] = float(
                self.rate_policy_evaluator.get_adjusted_score(upper_rate)
                if upper_rate is not None and self.rate_policy_evaluator.get_adjusted_score(upper_rate) is not None
                else 0.0
            )

            reward_details[
                "upper_rate_count"
            ] = float(
                upper_estimate.count
                if upper_estimate
                is not None
                else 0
            )

        # ====================================================================
        # 11. CREATE NEW EVALUATION WINDOW
        # ====================================================================

        self.active_window = (
            ActiveEvaluationWindow(
                context=list(
                    context
                ),

                action=int(
                    action
                ),

                changed=changed,

                initial_state=state,

                # This is the actual rate that will be evaluated over
                # the upcoming interval.
                new_rate_drop=float(
                    new
                ),

                states_observed=[],

                window_size=self.window_size,
            )
        )

        # ====================================================================
        # 12. RETURN
        # ====================================================================

        return PolicyDecision(
            context=list(
                context
            ),

            action=int(
                action
            ),

            old_rate_drop=float(
                old
            ),

            new_rate_drop=float(
                new
            ),

            reward=reward,

            state=state,

            reward_action=(
                reward_action
            ),

            reward_context=(
                reward_context
            ),

            reward_details=(
                reward_details
            ),

            window_active=True,

            window_progress=0,

            window_required=(
                self.window_size
            ),

            new_action_selected=True,

            transition_penalty=float(
                transition_penalty
            ),

            forced_keep=(
                forced_keep
            ),

            hold_active=(
                hold_active
            ),

            value_override=(
                value_override
            ),

            value_probe=(
                value_probe
            ),

            trend_guard=(
                trend_guard
            ),

            low_risk_guard=(
                low_risk_guard
            ),

            anchor_guard=(
                anchor_guard
            ),

            anchor_escape_evidence_count=int(
                self.anchor_escape_evidence_count
            ),

            current_rate_value=float(
                current_estimate.mean_score
                if current_estimate
                is not None
                else 0.0
            ),

            current_rate_count=int(
                current_estimate.count
                if current_estimate
                is not None
                else 0
            ),

            lower_rate_value=(
                float(
                    lower_estimate.mean_score
                )
                if lower_estimate is not None
                else None
            ),

            lower_rate_count=(
                int(
                    lower_estimate.count
                )
                if lower_estimate is not None
                else 0
            ),

            upper_rate_value=(
                float(
                    upper_estimate.mean_score
                )
                if upper_estimate is not None
                else None
            ),

            upper_rate_count=(
                int(
                    upper_estimate.count
                )
                if upper_estimate is not None
                else 0
            ),
        )

    # ========================================================================
    # FINALIZE
    # ========================================================================

    def finalize(
        self,
        final_state: TrainingState,
    ) -> tuple[
        float,
        int,
        list[float],
    ] | None:
        """
        Finalize the active policy interval.

        No new policy action is selected after the final training round.
        """

        if self.active_window is None:
            return None

        active = (
            self.active_window
        )

        if (
            not active.states_observed
            or (
                active.states_observed[
                    -1
                ].boosting_round
                != final_state.boosting_round
            )
        ):

            active.states_observed.append(
                final_state
            )

        reward, _details = (
            self._reward_active()
        )

        self.bandit.update(
            active.context,
            active.action,
            reward,
        )

        self.reward_update_count += 1

        # Assign final reward to the actual rate level used.
        self._update_rate_value(
            rate=active.new_rate_drop,
            previous=active.initial_state,
            current=active.states_observed[-1],
        )

        self.last_action = (
            active.action
        )

        self.last_reward = float(
            reward
        )

        self.active_window = None

        return (
            float(reward),
            active.action,
            list(
                active.context
            ),
        )

    # ========================================================================
    # RESET
    # ========================================================================

    def clear_pending(
        self,
    ) -> None:
        """Clear the active evaluation window."""

        self.active_window = None

    # ========================================================================
    # RATE-VALUE DIAGNOSTICS
    # ========================================================================

    def get_rate_value_table(
        self,
    ) -> dict[str, dict[str, float]]:
        """Return the compact per-rate evaluator table."""

        return self.rate_policy_evaluator.as_dict()

    # ========================================================================
    # WINDOW STATUS
    # ========================================================================

    def get_window_status(
        self,
    ) -> dict[str, Any]:
        """Return active evaluation diagnostics."""

        if self.active_window is None:

            return {
                "active": False,
                "action": None,
                "changed": False,
                "observations": 0,
                "required": self.window_size,
                "initial_round": None,
                "initial_rate_drop": None,
                "new_rate_drop": None,
                "hold_steps_remaining": (
                    self.hold_steps_remaining
                ),
                "rate_value_table": (
                    self.get_rate_value_table()
                ),
            }

        active = (
            self.active_window
        )

        return {
            "active": True,
            "action": active.action,
            "changed": active.changed,
            "observations": len(
                active.states_observed
            ),
            "required": active.window_size,
            "initial_round": (
                active.initial_state.boosting_round
            ),
            "initial_rate_drop": (
                active.initial_state.rate_drop
            ),
            "new_rate_drop": (
                active.new_rate_drop
            ),
            "hold_steps_remaining": (
                self.hold_steps_remaining
            ),
            "rate_value_table": (
                self.get_rate_value_table()
            ),
            "decision_count": int(self.decision_count),
            "exploration_decisions": int(self.exploration_decisions),
            "balanced_probing": bool(self.balanced_probing),
            "probe_anchor_rate": self.probe_anchor_rate,
            "probe_target_index": int(self.probe_target_index),
            "probe_successes": int(self.probe_successes),
            "probe_expansion_threshold": float(self.probe_expansion_threshold),
        }

    # ========================================================================
    # POLICY STATUS
    # ========================================================================

    def stability_status(
        self,
    ) -> dict[str, Any]:
        """Return complete policy diagnostics."""

        return {
            "change_count": int(
                self.change_count
            ),

            "reward_update_count": int(
                self.reward_update_count
            ),

            "last_action": (
                self.last_action
            ),

            "last_reward": (
                self.last_reward
            ),

            "last_changed_action": (
                self.last_changed_action
            ),

            "hold_steps_remaining": int(
                self.hold_steps_remaining
            ),

            "reversal_count": int(
                self.reversal_count
            ),

            "forced_keep_count": int(
                self.forced_keep_count
            ),

            "last_transition_penalty": float(
                self.last_transition_penalty
            ),

            "min_hold_steps": int(
                self.min_hold_steps
            ),

            "weak_reward_threshold": float(
                self.weak_reward_threshold
            ),

            "strong_reward_threshold": float(
                self.strong_reward_threshold
            ),

            "min_value_observations": int(
                self.min_value_observations
            ),

            "min_value_advantage": float(
                self.min_value_advantage
            ),

            "value_override": bool(
                self.last_value_override
            ),

            "value_probe": bool(
                self.last_value_probe
            ),

            "rate_value_table": (
                self.get_rate_value_table()
            ),
        }


# ============================================================================
# NUMERIC HELPER
# ============================================================================

def np_clip(
    value: float,
    lower: float,
    upper: float,
) -> float:
    """Dependency-free clipping helper."""

    return max(
        lower,
        min(
            upper,
            float(value),
        ),
    )