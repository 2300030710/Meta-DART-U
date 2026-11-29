"""Joint online policy manager for Meta-DART-U.

This module provides a parallel controller for joint adaptation of
DART rate_drop and skip_drop. It deliberately does not modify or
reuse the legacy rate-specific PolicyManager heuristics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .joint_contextual_bandit import (
    RATE_DECREASE,
    RATE_KEEP,
    RATE_INCREASE,
    SKIP_DECREASE,
    SKIP_KEEP,
    SKIP_INCREASE,
    JointContextualBandit,
)
from .reward import RewardFunction
from .training_monitor import TrainingState


RATE_DROP_TOLERANCE = 1e-8
SKIP_DROP_TOLERANCE = 1e-8


@dataclass(frozen=True)
class JointPolicyDecision:
    """Decision returned by the joint policy manager."""

    context: list[float]
    action: int
    old_rate_drop: float
    new_rate_drop: float
    old_skip_drop: float
    new_skip_drop: float
    reward: float | None
    state: TrainingState
    window_active: bool
    window_progress: int
    window_required: int
    new_action_selected: bool


@dataclass
class _ActiveEvaluationWindow:
    """State associated with the action currently being evaluated."""

    context: list[float]
    action: int
    old_rate_drop: float
    new_rate_drop: float
    old_skip_drop: float
    new_skip_drop: float
    changed: bool
    initial_state: TrainingState
    states_observed: list[TrainingState]
    window_size: int


class JointPolicyManager:
    """Coordinate-wise online controller for rate_drop and skip_drop.

    The manager uses a six-action contextual bandit. Each action changes
    at most one dropout coordinate by one grid step. The reward for an
    action is computed only after the resulting evaluation interval has
    been observed.
    """

    def __init__(
        self,
        bandit: JointContextualBandit,
        reward_function: RewardFunction,
        *,
        rate_step_size: float = 0.05,
        skip_step_size: float = 0.20,
        min_rate_drop: float = 0.0,
        max_rate_drop: float = 0.3,
        min_skip_drop: float = 0.0,
        max_skip_drop: float = 0.7,
        rate_levels: Iterable[float] | None = None,
        skip_levels: Iterable[float] | None = None,
        max_rounds: int = 60,
        window_size: int = 1,
        context_dim: int = 7,
        max_loss: float = 5.0,
    ):
        if rate_step_size <= 0:
            raise ValueError(
                "rate_step_size must be positive"
            )

        if skip_step_size <= 0:
            raise ValueError(
                "skip_step_size must be positive"
            )

        if not 0 <= min_rate_drop <= max_rate_drop <= 1:
            raise ValueError(
                "invalid rate_drop bounds"
            )

        if not 0 <= min_skip_drop <= max_skip_drop <= 1:
            raise ValueError(
                "invalid skip_drop bounds"
            )

        if max_rounds <= 0:
            raise ValueError(
                "max_rounds must be positive"
            )

        if window_size <= 0:
            raise ValueError(
                "window_size must be positive"
            )

        if context_dim != bandit.context_size:
            raise ValueError(
                "context_dim must match bandit.context_size"
            )

        self.bandit = bandit
        self.reward_function = reward_function

        self.rate_step_size = float(
            rate_step_size
        )
        self.skip_step_size = float(
            skip_step_size
        )

        self.min_rate_drop = float(
            min_rate_drop
        )
        self.max_rate_drop = float(
            max_rate_drop
        )

        self.min_skip_drop = float(
            min_skip_drop
        )
        self.max_skip_drop = float(
            max_skip_drop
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

        self.rate_levels = self._build_levels(
            self.min_rate_drop,
            self.max_rate_drop,
            self.rate_step_size,
        )

        self.skip_levels = self._build_levels(
            self.min_skip_drop,
            self.max_skip_drop,
            self.skip_step_size,
        )

        if rate_levels is not None:
            self.rate_levels = self._validate_levels(
                rate_levels,
                self.min_rate_drop,
                self.max_rate_drop,
                "rate",
            )

        if skip_levels is not None:
            self.skip_levels = self._validate_levels(
                skip_levels,
                self.min_skip_drop,
                self.max_skip_drop,
                "skip",
            )

        self.active_window: (
            _ActiveEvaluationWindow | None
        ) = None

        self.reward_update_count = 0
        self.last_action: int | None = None
        self.last_reward: float | None = None

    @staticmethod
    def _build_levels(
        minimum: float,
        maximum: float,
        step: float,
    ) -> list[float]:
        values: list[float] = []

        current = float(minimum)

        while current <= maximum + 1e-10:
            values.append(
                float(
                    np.clip(
                        current,
                        minimum,
                        maximum,
                    )
                )
            )

            current += step

        if not values:
            raise ValueError(
                "No parameter levels were generated"
            )

        if not np.isclose(
            values[-1],
            maximum,
            atol=1e-8,
        ):
            values.append(
                float(maximum)
            )

        return values

    @staticmethod
    def _validate_levels(
        levels: Iterable[float],
        minimum: float,
        maximum: float,
        name: str,
    ) -> list[float]:
        values = sorted(
            {
                round(
                    float(value),
                    10,
                )
                for value in levels
            }
        )

        if not values:
            raise ValueError(
                f"{name}_levels cannot be empty"
            )

        if values[0] < minimum - 1e-8:
            raise ValueError(
                f"{name}_levels contain values "
                "below the minimum"
            )

        if values[-1] > maximum + 1e-8:
            raise ValueError(
                f"{name}_levels contain values "
                "above the maximum"
            )

        return [
            float(value)
            for value in values
        ]

    @staticmethod
    def _nearest_level(
        value: float,
        levels: list[float],
    ) -> float:
        if not levels:
            raise ValueError(
                "levels cannot be empty"
            )

        return float(
            min(
                levels,
                key=lambda level: abs(
                    level - float(value)
                ),
            )
        )

    def normalize_parameters(
        self,
        rate_drop: float,
        skip_drop: float,
    ) -> tuple[float, float]:
        """Snap both parameters to their configured discrete grids."""

        rate = float(rate_drop)
        skip = float(skip_drop)

        if not (
            self.min_rate_drop
            - RATE_DROP_TOLERANCE
            <= rate
            <= self.max_rate_drop
            + RATE_DROP_TOLERANCE
        ):
            raise ValueError(
                f"rate_drop {rate} "
                "outside configured bounds"
            )

        if not (
            self.min_skip_drop
            - SKIP_DROP_TOLERANCE
            <= skip
            <= self.max_skip_drop
            + SKIP_DROP_TOLERANCE
        ):
            raise ValueError(
                f"skip_drop {skip} "
                "outside configured bounds"
            )

        return (
            self._nearest_level(
                rate,
                self.rate_levels,
            ),
            self._nearest_level(
                skip,
                self.skip_levels,
            ),
        )

    def valid_actions(
        self,
        rate_drop: float,
        skip_drop: float,
    ) -> list[int]:
        """Return actions that remain inside the configured grids."""

        rate, skip = self.normalize_parameters(
            rate_drop,
            skip_drop,
        )

        actions: list[int] = [
            RATE_KEEP,
            SKIP_KEEP,
        ]

        rate_index = self.rate_levels.index(
            rate
        )

        if rate_index > 0:
            actions.append(
                RATE_DECREASE
            )

        if rate_index + 1 < len(
            self.rate_levels
        ):
            actions.append(
                RATE_INCREASE
            )

        skip_index = self.skip_levels.index(
            skip
        )

        if skip_index > 0:
            actions.append(
                SKIP_DECREASE
            )

        if skip_index + 1 < len(
            self.skip_levels
        ):
            actions.append(
                SKIP_INCREASE
            )

        return actions

    def apply_action(
        self,
        action: int,
        rate_drop: float,
        skip_drop: float,
    ) -> tuple[float, float]:
        """Apply one coordinate-wise action."""

        rate, skip = self.normalize_parameters(
            rate_drop,
            skip_drop,
        )

        valid = self.valid_actions(
            rate,
            skip,
        )

        if action not in valid:
            raise ValueError(
                f"Action {action} is invalid for "
                f"rate_drop={rate}, "
                f"skip_drop={skip}"
            )

        rate_index = self.rate_levels.index(
            rate
        )

        skip_index = self.skip_levels.index(
            skip
        )

        if action == RATE_DECREASE:
            rate = self.rate_levels[
                rate_index - 1
            ]

        elif action == RATE_INCREASE:
            rate = self.rate_levels[
                rate_index + 1
            ]

        elif action == SKIP_DECREASE:
            skip = self.skip_levels[
                skip_index - 1
            ]

        elif action == SKIP_INCREASE:
            skip = self.skip_levels[
                skip_index + 1
            ]

        return (
            float(rate),
            float(skip),
        )

    def _compute_context(
        self,
        state: TrainingState,
    ) -> list[float]:
        context = state.to_feature_vector(
            max_boosting_rounds=self.max_rounds,
            context_dim=self.context_dim,
            max_loss=self.max_loss,
        )

        if len(context) != self.context_dim:
            raise RuntimeError(
                "TrainingState produced an "
                "unexpected context length: "
                f"{len(context)}"
            )

        return context

    def _reward_active(
        self,
    ) -> tuple[float, dict[str, float]]:
        """Evaluate the currently active interval."""

        if (
            self.active_window is None
            or not self.active_window.states_observed
        ):
            raise RuntimeError(
                "No observed active "
                "evaluation window"
            )

        active = self.active_window

        final = active.states_observed[-1]

        reward, details = (
            self.reward_function.calculate_with_details(
                active.initial_state,
                final,
                active.changed,
                final.boosting_round,
            )
        )

        details = dict(details)

        details[
            "active_action"
        ] = float(
            active.action
        )

        details[
            "old_rate_drop"
        ] = float(
            active.old_rate_drop
        )

        details[
            "new_rate_drop"
        ] = float(
            active.new_rate_drop
        )

        details[
            "old_skip_drop"
        ] = float(
            active.old_skip_drop
        )

        details[
            "new_skip_drop"
        ] = float(
            active.new_skip_drop
        )

        details[
            "active_window_size"
        ] = float(
            active.window_size
        )

        return (
            float(reward),
            details,
        )

    def _complete_active_window(
        self,
        state: TrainingState,
    ) -> tuple[
        float,
        int,
        list[float],
        dict[str, float],
    ] | None:
        """Observe and reward the active interval when complete."""

        if self.active_window is None:
            return None

        active = self.active_window

        active.states_observed.append(
            state
        )

        if (
            len(active.states_observed)
            < active.window_size
        ):
            return None

        reward, details = (
            self._reward_active()
        )

        # Credit the reward to the action that
        # produced this evaluated interval.
        self.bandit.update(
            active.context,
            active.action,
            reward,
        )

        self.reward_update_count += 1

        self.last_action = (
            active.action
        )

        self.last_reward = float(
            reward
        )

        result = (
            float(reward),
            int(active.action),
            list(active.context),
            details,
        )

        self.active_window = None

        return result

    def decide(
        self,
        state: TrainingState,
        current_skip_drop: float,
    ) -> JointPolicyDecision:
        """Reward the previous action and select the next joint action.

        ``TrainingState`` intentionally does not contain ``skip_drop``.
        Therefore the current skip value is supplied explicitly by the
        training loop.
        """

        completed = (
            self._complete_active_window(
                state
            )
        )

        reward: float | None = None

        if completed is not None:
            reward = float(
                completed[0]
            )

        context = self._compute_context(
            state
        )

        current_rate, current_skip = (
            self.normalize_parameters(
                state.rate_drop,
                current_skip_drop,
            )
        )

        valid = self.valid_actions(
            current_rate,
            current_skip,
        )

        selection = self.bandit.select_action(
            context,
            valid_actions=valid,
        )

        action = int(
            selection.action
        )

        new_rate, new_skip = (
            self.apply_action(
                action,
                current_rate,
                current_skip,
            )
        )

        changed = (
            not np.isclose(
                new_rate,
                current_rate,
                atol=RATE_DROP_TOLERANCE,
            )
            or not np.isclose(
                new_skip,
                current_skip,
                atol=SKIP_DROP_TOLERANCE,
            )
        )

        self.active_window = (
            _ActiveEvaluationWindow(
                context=list(context),
                action=action,
                old_rate_drop=current_rate,
                new_rate_drop=new_rate,
                old_skip_drop=current_skip,
                new_skip_drop=new_skip,
                changed=changed,
                initial_state=state,
                states_observed=[],
                window_size=self.window_size,
            )
        )

        return JointPolicyDecision(
            context=list(context),
            action=action,
            old_rate_drop=current_rate,
            new_rate_drop=new_rate,
            old_skip_drop=current_skip,
            new_skip_drop=new_skip,
            reward=reward,
            state=state,
            window_active=True,
            window_progress=0,
            window_required=self.window_size,
            new_action_selected=True,
        )

    def finalize(
        self,
        state: TrainingState,
    ) -> tuple[
        float,
        int,
        list[float],
    ] | None:
        """Reward the final active interval without selecting another action."""

        if self.active_window is None:
            return None

        completed = (
            self._complete_active_window(
                state
            )
        )

        if completed is None:
            return None

        reward, action, context, _details = (
            completed
        )

        return (
            float(reward),
            int(action),
            list(context),
        )

    def clear_pending(self) -> None:
        """Discard any pending active evaluation window."""

        self.active_window = None

    def learning_summary(
        self,
    ) -> dict[str, float | int | bool]:
        """Return controller-level learning statistics."""

        return {
            "reward_updates": int(
                self.reward_update_count
            ),
            "last_action": (
                -1
                if self.last_action is None
                else int(self.last_action)
            ),
            "last_reward": (
                0.0
                if self.last_reward is None
                else float(self.last_reward)
            ),
            "active_window": bool(
                self.active_window is not None
            ),
        }