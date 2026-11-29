"""Lightweight uncertainty-aware contextual bandit for Adaptive DART."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

DECREASE = 0
KEEP = 1
INCREASE = 2
_ACTIONS = (DECREASE, KEEP, INCREASE)


@dataclass(frozen=True)
class BanditDecision:
    action: int
    context: list[float]


class ContextualBandit:
    """Small LinUCB learner with optional decaying epsilon exploration."""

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
            raise ValueError("alpha >= 0, ridge > 0 and reward_clip > 0 are required")
        if not 0 < epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be in (0,1]")
        if not 0 <= min_epsilon <= 1:
            raise ValueError("min_epsilon must be in [0,1]")

        self.context_size = int(context_size)
        self.initial_epsilon = float(epsilon)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.min_epsilon = min(float(min_epsilon), float(epsilon))
        self.alpha = float(alpha)
        self.ridge = float(ridge)
        self.warmup = bool(warmup)
        self.reward_clip = float(reward_clip)
        self.rng = np.random.default_rng(seed)

        d = self.context_size + 1
        self.A = np.array([self.ridge * np.eye(d) for _ in _ACTIONS], dtype=float)
        self.b = np.zeros((3, d), dtype=float)
        self.counts = np.zeros(3, dtype=int)
        self.selection_counts = np.zeros(3, dtype=int)
        self.reward_sums = np.zeros(3, dtype=float)
        self.reward_squared_sums = np.zeros(3, dtype=float)
        self.best_reward = np.full(3, -np.inf)
        self.worst_reward = np.full(3, np.inf)
        self.invalid_reward_count = 0
        self.total_updates = 0
        # Deterministic, one-time warm-up order. Every action gets exactly
        # one selection before exploitation/epsilon logic takes over.
        self._warmup_order = list(_ACTIONS)
        self.rng.shuffle(self._warmup_order)
        self._warmup_index = 0

    def select_action(self, context: list[float], valid_actions: Iterable[int] | None = None) -> BanditDecision:
        x = self._vector(context)
        actions = self._validate_actions(valid_actions)

        if self.warmup and self._warmup_index < len(self._warmup_order):
            remaining = [a for a in self._warmup_order[self._warmup_index:] if a in actions]
            if remaining:
                action = remaining[0]
                self._warmup_index += 1
                self.selection_counts[action] += 1
                return BanditDecision(action, list(context))
            # If a warm-up action is temporarily invalid due to a boundary,
            # consume it without selecting it, then continue to the next valid action.
            self._warmup_index += 1
            return self.select_action(context, valid_actions)

        if self.epsilon > 0 and self.rng.random() < self.epsilon:
            action = int(self.rng.choice(actions))
            self.selection_counts[action] += 1
            return BanditDecision(action, list(context))

        scores = {}
        for action in actions:
            mean, uncertainty = self._estimate_and_uncertainty(action, x)
            scores[action] = mean + self.alpha * uncertainty
        best = max(scores.values())
        ties = [a for a in actions if np.isclose(scores[a], best, rtol=1e-9, atol=1e-12)]
        action = int(self.rng.choice(ties))
        self.selection_counts[action] += 1
        return BanditDecision(action, list(context))

    def update(self, context: list[float], action: int, reward: float) -> None:
        self._validate_action(action)
        x = self._vector(context)
        if not np.isfinite(reward):
            self.invalid_reward_count += 1
            return
        r = float(np.clip(reward, -self.reward_clip, self.reward_clip))
        self.A[action] += np.outer(x, x)
        self.b[action] += r * x
        self.counts[action] += 1
        self.total_updates += 1
        self.reward_sums[action] += r
        self.reward_squared_sums[action] += r * r
        self.best_reward[action] = max(self.best_reward[action], r)
        self.worst_reward[action] = min(self.worst_reward[action], r)
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def estimated_values(self, context: list[float], valid_actions: Iterable[int] | None = None) -> dict[int, float]:
        x = self._vector(context)
        actions = self._validate_actions(valid_actions)
        return {a: self._estimate_and_uncertainty(a, x)[0] for a in actions}

    def ucb_values(self, context: list[float], valid_actions: Iterable[int] | None = None) -> dict[int, float]:
        x = self._vector(context)
        actions = self._validate_actions(valid_actions)
        return {a: sum(self._estimate_and_uncertainty(a, x)) if False else self._ucb(a, x) for a in actions}

    def action_statistics(self) -> dict[int, dict[str, float | int]]:
        result = {}
        for action in _ACTIONS:
            n = int(self.counts[action])
            if n:
                mean = self.reward_sums[action] / n
                var = max(0.0, self.reward_squared_sums[action] / n - mean * mean)
                result[action] = {
                    "selection_count": int(self.selection_counts[action]),
                    "reward_count": n,
                    "mean_reward": float(mean),
                    "reward_std": float(np.sqrt(var)),
                    "best_reward": float(self.best_reward[action]),
                    "worst_reward": float(self.worst_reward[action]),
                }
            else:
                result[action] = {
                    "selection_count": int(self.selection_counts[action]),
                    "reward_count": 0,
                    "mean_reward": 0.0,
                    "reward_std": 0.0,
                    "best_reward": 0.0,
                    "worst_reward": 0.0,
                }
        return result

    def learning_summary(self) -> dict[str, float | int]:
        return {
            "total_updates": int(self.total_updates),
            "epsilon": float(self.epsilon),
            "initial_epsilon": float(self.initial_epsilon),
            "min_epsilon": float(self.min_epsilon),
            "invalid_reward_count": int(self.invalid_reward_count),
        }

    def context_similarity(self, context_a: list[float], context_b: list[float]) -> float:
        a = self._validate_context(context_a)
        b = self._validate_context(context_b)
        return float(1.0 - np.clip(np.mean(np.abs(a - b)), 0.0, 1.0))

    def _ucb(self, action: int, x: np.ndarray) -> float:
        mean, uncertainty = self._estimate_and_uncertainty(action, x)
        return float(mean + self.alpha * uncertainty)

    def _estimate_and_uncertainty(self, action: int, x: np.ndarray) -> tuple[float, float]:
        try:
            theta = np.linalg.solve(self.A[action], self.b[action])
            inv_x = np.linalg.solve(self.A[action], x)
        except np.linalg.LinAlgError:
            A = self.A[action] + 1e-8 * np.eye(self.A.shape[1])
            theta = np.linalg.solve(A, self.b[action])
            inv_x = np.linalg.solve(A, x)
        return float(theta @ x), float(np.sqrt(max(0.0, x @ inv_x)))

    def _validate_context(self, context: list[float]) -> np.ndarray:
        if len(context) != self.context_size:
            raise ValueError(f"Expected context of length {self.context_size}, received {len(context)}")
        arr = np.asarray(context, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Context contains NaN or infinite values")
        # The canonical context contains signed temporal deltas.
        if np.any(arr < -1.0) or np.any(arr > 1.0):
            raise ValueError("Context values must be bounded to [-1, 1]")
        return arr

    def _vector(self, context: list[float]) -> np.ndarray:
        return np.asarray([1.0, *self._validate_context(context)], dtype=float)

    @staticmethod
    def _validate_action(action: int) -> None:
        if action not in _ACTIONS:
            raise ValueError("action must be 0, 1, or 2")

    @staticmethod
    def _validate_actions(valid_actions: Iterable[int] | None) -> list[int]:
        actions = list(_ACTIONS if valid_actions is None else dict.fromkeys(valid_actions))
        if not actions or any(a not in _ACTIONS for a in actions):
            raise ValueError("valid_actions must contain at least one valid action")
        return actions
