"""Joint LinUCB contextual bandit for adaptive DART dropout policies."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


RATE_DECREASE = 0
RATE_KEEP = 1
RATE_INCREASE = 2

SKIP_DECREASE = 3
SKIP_KEEP = 4
SKIP_INCREASE = 5

_ACTIONS = (
    RATE_DECREASE,
    RATE_KEEP,
    RATE_INCREASE,
    SKIP_DECREASE,
    SKIP_KEEP,
    SKIP_INCREASE,
)


@dataclass(frozen=True)
class JointBanditDecision:
    """Decision returned by the joint contextual bandit."""

    action: int
    context: list[float]


class JointContextualBandit:
    """Six-action LinUCB learner for joint rate/skip adaptation.

    Each action has its own linear reward model.  The six actions represent
    coordinate-wise changes: decrease, keep, or increase either rate_drop
    or skip_drop.  The caller is responsible for enforcing parameter-grid
    boundaries and applying the selected action.
    """

    def __init__(
        self,
        context_size: int = 7,
        epsilon: float = 0.05,
        alpha: float = 0.75,
        ridge: float = 1.0,
        seed: int = 42,
        warmup: bool = True,
        reward_clip: float = 2.0,
        epsilon_decay: float = 0.97,
        min_epsilon: float = 0.02,
    ):
        if context_size < 1:
            raise ValueError("context_size must be positive")
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0,1]")
        if alpha < 0 or ridge <= 0 or reward_clip <= 0:
            raise ValueError(
                "alpha >= 0, ridge > 0 and reward_clip > 0 are required"
            )
        if not 0 < epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be in (0,1]")
        if not 0 <= min_epsilon <= 1:
            raise ValueError("min_epsilon must be in [0,1]")

        self.context_size = int(context_size)
        self.initial_epsilon = float(epsilon)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.min_epsilon = min(
            float(min_epsilon),
            float(epsilon),
        )
        self.alpha = float(alpha)
        self.ridge = float(ridge)
        self.warmup = bool(warmup)
        self.reward_clip = float(reward_clip)
        self.rng = np.random.default_rng(seed)

        d = self.context_size + 1

        self.A = np.array(
            [
                self.ridge * np.eye(d)
                for _ in _ACTIONS
            ],
            dtype=float,
        )

        self.b = np.zeros(
            (len(_ACTIONS), d),
            dtype=float,
        )

        self.counts = np.zeros(
            len(_ACTIONS),
            dtype=int,
        )

        self.selection_counts = np.zeros(
            len(_ACTIONS),
            dtype=int,
        )

        self.reward_sums = np.zeros(
            len(_ACTIONS),
            dtype=float,
        )

        self.reward_squared_sums = np.zeros(
            len(_ACTIONS),
            dtype=float,
        )

        self.best_reward = np.full(
            len(_ACTIONS),
            -np.inf,
        )

        self.worst_reward = np.full(
            len(_ACTIONS),
            np.inf,
        )

        self.invalid_reward_count = 0
        self.total_updates = 0

        # Deterministic one-time warm-up order after seeded shuffling.
        self._warmup_order = list(_ACTIONS)
        self.rng.shuffle(self._warmup_order)
        self._warmup_index = 0

    def select_action(
        self,
        context: list[float],
        valid_actions: Iterable[int] | None = None,
    ) -> JointBanditDecision:
        """Select a valid joint action using warm-up, epsilon exploration,
        or LinUCB exploitation.
        """

        x = self._vector(context)
        actions = self._validate_actions(valid_actions)

        if (
            self.warmup
            and self._warmup_index < len(self._warmup_order)
        ):
            remaining = [
                action
                for action in self._warmup_order[
                    self._warmup_index:
                ]
                if action in actions
            ]

            if remaining:
                action = int(remaining[0])
                self._warmup_index += 1
                self.selection_counts[action] += 1
                return JointBanditDecision(
                    action=action,
                    context=list(context),
                )

            self._warmup_index += 1
            return self.select_action(
                context,
                valid_actions,
            )

        if (
            self.epsilon > 0
            and self.rng.random() < self.epsilon
        ):
            action = int(
                self.rng.choice(actions)
            )
            self.selection_counts[action] += 1

            return JointBanditDecision(
                action=action,
                context=list(context),
            )

        scores = {}

        for action in actions:
            mean, uncertainty = (
                self._estimate_and_uncertainty(
                    action,
                    x,
                )
            )

            scores[action] = (
                mean
                + self.alpha * uncertainty
            )

        best = max(scores.values())

        ties = [
            action
            for action in actions
            if np.isclose(
                scores[action],
                best,
                rtol=1e-9,
                atol=1e-12,
            )
        ]

        action = int(
            self.rng.choice(ties)
        )

        self.selection_counts[action] += 1

        return JointBanditDecision(
            action=action,
            context=list(context),
        )

    def update(
        self,
        context: list[float],
        action: int,
        reward: float,
    ) -> None:
        """Update the model for the action that produced the reward."""

        self._validate_action(action)

        x = self._vector(context)

        if not np.isfinite(reward):
            self.invalid_reward_count += 1
            return

        r = float(
            np.clip(
                reward,
                -self.reward_clip,
                self.reward_clip,
            )
        )

        self.A[action] += np.outer(x, x)
        self.b[action] += r * x

        self.counts[action] += 1
        self.total_updates += 1

        self.reward_sums[action] += r
        self.reward_squared_sums[action] += r * r

        self.best_reward[action] = max(
            self.best_reward[action],
            r,
        )

        self.worst_reward[action] = min(
            self.worst_reward[action],
            r,
        )

        self.epsilon = max(
            self.min_epsilon,
            self.epsilon * self.epsilon_decay,
        )

    def estimated_values(
        self,
        context: list[float],
        valid_actions: Iterable[int] | None = None,
    ) -> dict[int, float]:
        """Return estimated mean reward for valid actions."""

        x = self._vector(context)
        actions = self._validate_actions(
            valid_actions
        )

        return {
            action: self._estimate_and_uncertainty(
                action,
                x,
            )[0]
            for action in actions
        }

    def ucb_values(
        self,
        context: list[float],
        valid_actions: Iterable[int] | None = None,
    ) -> dict[int, float]:
        """Return LinUCB scores for valid actions."""

        x = self._vector(context)
        actions = self._validate_actions(
            valid_actions
        )

        return {
            action: self._ucb(action, x)
            for action in actions
        }

    def action_statistics(
        self,
    ) -> dict[int, dict[str, float | int]]:
        """Return per-action selection and reward statistics."""

        result = {}

        for action in _ACTIONS:
            n = int(self.counts[action])

            if n:
                mean = (
                    self.reward_sums[action] / n
                )

                variance = max(
                    0.0,
                    self.reward_squared_sums[action] / n
                    - mean * mean,
                )

                result[action] = {
                    "selection_count": int(
                        self.selection_counts[action]
                    ),
                    "reward_count": n,
                    "mean_reward": float(mean),
                    "reward_std": float(
                        np.sqrt(variance)
                    ),
                    "best_reward": float(
                        self.best_reward[action]
                    ),
                    "worst_reward": float(
                        self.worst_reward[action]
                    ),
                }

            else:
                result[action] = {
                    "selection_count": int(
                        self.selection_counts[action]
                    ),
                    "reward_count": 0,
                    "mean_reward": 0.0,
                    "reward_std": 0.0,
                    "best_reward": 0.0,
                    "worst_reward": 0.0,
                }

        return result

    def learning_summary(
        self,
    ) -> dict[str, float | int]:
        """Return aggregate learning statistics."""

        return {
            "total_updates": int(
                self.total_updates
            ),
            "epsilon": float(
                self.epsilon
            ),
            "initial_epsilon": float(
                self.initial_epsilon
            ),
            "min_epsilon": float(
                self.min_epsilon
            ),
            "invalid_reward_count": int(
                self.invalid_reward_count
            ),
        }

    def _ucb(
        self,
        action: int,
        x: np.ndarray,
    ) -> float:
        mean, uncertainty = (
            self._estimate_and_uncertainty(
                action,
                x,
            )
        )

        return float(
            mean + self.alpha * uncertainty
        )

    def _estimate_and_uncertainty(
        self,
        action: int,
        x: np.ndarray,
    ) -> tuple[float, float]:
        try:
            theta = np.linalg.solve(
                self.A[action],
                self.b[action],
            )

            inv_x = np.linalg.solve(
                self.A[action],
                x,
            )

        except np.linalg.LinAlgError:
            A = (
                self.A[action]
                + 1e-8
                * np.eye(
                    self.A.shape[1]
                )
            )

            theta = np.linalg.solve(
                A,
                self.b[action],
            )

            inv_x = np.linalg.solve(
                A,
                x,
            )

        return (
            float(theta @ x),
            float(
                np.sqrt(
                    max(
                        0.0,
                        x @ inv_x,
                    )
                )
            ),
        )

    def _validate_context(
        self,
        context: list[float],
    ) -> np.ndarray:
        if len(context) != self.context_size:
            raise ValueError(
                f"Expected context of length "
                f"{self.context_size}, received "
                f"{len(context)}"
            )

        arr = np.asarray(
            context,
            dtype=float,
        )

        if not np.all(
            np.isfinite(arr)
        ):
            raise ValueError(
                "Context contains NaN or infinite values"
            )

        if np.any(arr < -1.0) or np.any(arr > 1.0):
            raise ValueError(
                "Context values must be bounded to [-1, 1]"
            )

        return arr

    def _vector(
        self,
        context: list[float],
    ) -> np.ndarray:
        return np.asarray(
            [
                1.0,
                *self._validate_context(context),
            ],
            dtype=float,
        )

    @staticmethod
    def _validate_action(
        action: int,
    ) -> None:
        if action not in _ACTIONS:
            raise ValueError(
                "action must be an integer from 0 to 5"
            )

    @staticmethod
    def _validate_actions(
        valid_actions: Iterable[int] | None,
    ) -> list[int]:
        actions = list(
            _ACTIONS
            if valid_actions is None
            else dict.fromkeys(valid_actions)
        )

        if (
            not actions
            or any(
                action not in _ACTIONS
                for action in actions
            )
        ):
            raise ValueError(
                "valid_actions must contain at least "
                "one valid joint action"
            )

        return actions