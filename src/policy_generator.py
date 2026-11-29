"""Interpretable, conservative initial rate_drop policy generation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .dataset_analyzer import DatasetProfile


@dataclass(frozen=True)
class InitialPolicy:
    level: str
    rate_drop: float
    score: float
    signal_scores: dict[str, float]
    confidence: float = 0.0
    dominant_signal: str = ""
    rationale: str = ""
    source: str = "heuristic"

    def __repr__(self) -> str:
        return (
            "INITIAL POLICY\n"
            "-------------------------\n"
            f"Policy: {self.level.title()}\n"
            f"rate_drop: {self.rate_drop:.2f}\n"
            f"Score: {self.score:.3f}\n"
            f"Confidence: {self.confidence:.3f}\n"
            f"Source: {self.source}\n"
            f"Dominant Signal: {self.dominant_signal or 'N/A'}\n"
            f"Rationale: {self.rationale or 'N/A'}\n"
            "-------------------------"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "rate_drop": float(self.rate_drop),
            "score": float(self.score),
            "signal_scores": {k: float(v) for k, v in self.signal_scores.items()},
            "confidence": float(self.confidence),
            "dominant_signal": self.dominant_signal,
            "rationale": self.rationale,
            "source": self.source,
        }


class InitialPolicyGenerator:
    """Cheap prior; never runs model search or validation experiments."""

    REQUIRED_SIGNALS = {
        "small_dataset",
        "low_samples_features",
        "feature_redundancy",
        "missingness",
        "imbalance",
        "dimensionality",
        "noise",
        "outlier",
    }

    def __init__(self, config: dict[str, Any] | None = None):
        cfg = (config or {}).get("policy_generator", {})
        self.policy_levels = cfg.get(
            "policy_levels",
            {
                "conservative": {"rate_drop": 0.10},
                "moderate": {"rate_drop": 0.20},
                "strong": {"rate_drop": 0.30},
            },
        )
        self.thresholds = cfg.get(
            "level_thresholds",
            {
                "conservative": [0.00, 0.34],
                "moderate": [0.34, 0.67],
                "strong": [0.67, 1.01],
            },
        )
        self.weights = cfg.get(
            "signal_weights",
            {
                "small_dataset": 0.25,
                "low_samples_features": 0.25,
                "feature_redundancy": 0.20,
                "missingness": 0.15,
                "imbalance": 0.15,
                "dimensionality": 0.10,
                "noise": 0.10,
                "outlier": 0.05,
            },
        )
        self.params = cfg.get("signal_params", {})
        self.safety = cfg.get(
            "small_dataset_safety",
            {
                "tiny_samples": 100,
                "conservative_until_samples": 150,
                "minimum_evidence_score": 0.50,
            },
        )
        self._validate_config()

    def generate(self, profile: DatasetProfile) -> InitialPolicy:
        signals = self._signal_scores(profile)
        total = sum(self.weights.values())
        if total <= 0:
            raise ValueError("Total signal weight must be positive")
        score = self._clip(
            sum(self.weights.get(name, 0.0) * signals.get(name, 0.0) for name in self.REQUIRED_SIGNALS) / total,
            0.0,
            1.0,
        )

        if self._requires_conservative_start(profile, signals):
            level = self._conservative_level()
            safety_note = "Tiny/low-evidence dataset; starting conservatively."
        else:
            level = self._level_for_score(score)
            safety_note = ""

        rate_drop = float(self.policy_levels[level]["rate_drop"])
        dominant = self._dominant_signal(signals)
        confidence = self._estimate_confidence(score, profile)
        rationale = self._build_rationale(
            level, rate_drop, score, signals, dominant, profile, safety_note
        )
        return InitialPolicy(
            level=level,
            rate_drop=rate_drop,
            score=score,
            signal_scores=signals,
            confidence=confidence,
            dominant_signal=dominant,
            rationale=rationale,
            source="heuristic",
        )

    def _signal_scores(self, profile: DatasetProfile) -> dict[str, float]:
        p = self.params
        fuzzy = profile.fuzzy_membership or {}
        # Use fuzzy memberships when available. Fall back to the original
        # monotonic rules so old custom configs remain valid.
        return {
            "small_dataset": fuzzy.get("small_sample", self._rising_score(
                profile.n_samples,
                p.get("small_dataset", {}).get("large_samples", 5000),
                p.get("small_dataset", {}).get("tiny_samples", 100),
            )),
            "low_samples_features": fuzzy.get("low_sample_feature", self._falling_score(
                profile.samples_features_ratio,
                p.get("low_samples_features", {}).get("low_ratio", 10),
                p.get("low_samples_features", {}).get("high_ratio", 100),
            )),
            "feature_redundancy": fuzzy.get("redundancy", self._rising_score(
                profile.mean_abs_correlation or 0.0,
                p.get("feature_redundancy", {}).get("high_corr", 0.8),
                p.get("feature_redundancy", {}).get("low_corr", 0.1),
            )),
            "missingness": fuzzy.get("missingness", self._rising_score(
                profile.missing_ratio,
                p.get("missingness", {}).get("high_missing", 20.0),
                p.get("missingness", {}).get("low_missing", 0.0),
            )),
            "imbalance": fuzzy.get("imbalance", self._rising_score(
                profile.imbalance_ratio,
                p.get("imbalance", {}).get("severe_ratio", 5.0),
                p.get("imbalance", {}).get("balanced_ratio", 1.0),
            )),
            "dimensionality": fuzzy.get("high_dimensional", profile.dimensionality_score),
            "noise": fuzzy.get("noise", profile.noise_score),
            "outlier": fuzzy.get("outlier", profile.outlier_score),
        }

    def _requires_conservative_start(
        self,
        profile: DatasetProfile,
        signals: dict[str, float],
    ) -> bool:
        tiny = float(self.safety.get("tiny_samples", 100))
        until = float(self.safety.get("conservative_until_samples", 150))
        minimum = float(self.safety.get("minimum_evidence_score", 0.50))
        if profile.n_samples <= tiny:
            return True
        others = [
            "low_samples_features",
            "feature_redundancy",
            "missingness",
            "imbalance",
        ]
        total = sum(self.weights[n] for n in others)
        risk = sum(self.weights[n] * signals[n] for n in others) / total if total else 0.0
        return profile.n_samples <= until and risk < minimum

    def _conservative_level(self) -> str:
        if "conservative" in self.policy_levels:
            return "conservative"
        return min(self.policy_levels, key=lambda x: self.policy_levels[x]["rate_drop"])

    def _level_for_score(self, score: float) -> str:
        for level, bounds in sorted(self.thresholds.items(), key=lambda x: x[1][0]):
            lower, upper = bounds
            if lower <= score < upper or (upper > 1.0 and lower <= score <= 1.0):
                return level
        return max(self.thresholds, key=lambda x: self.thresholds[x][0])

    def _estimate_confidence(self, score: float, profile: DatasetProfile) -> float:
        """Heuristic confidence; lower near policy thresholds or tiny datasets."""
        score = self._clip(score, 0.0, 1.0)
        tiny = float(self.safety.get("tiny_samples", 100))
        if profile.n_samples <= tiny:
            return 0.35
        # More observations and a stronger, internally consistent fuzzy
        # signal increase prior confidence; conflicting signals reduce it.
        fuzzy = profile.fuzzy_membership or {}
        if fuzzy:
            vals = np.asarray(list(fuzzy.values()), dtype=float)
            consistency = 1.0 - float(np.std(vals))
            evidence = min(1.0, np.log1p(profile.n_samples) / np.log1p(1000))
        else:
            consistency, evidence = 0.5, min(1.0, profile.n_samples / 1000.0)
        boundaries = []
        for lower, upper in self.thresholds.values():
            if 0.0 < lower < 1.0:
                boundaries.append(float(lower))
            if 0.0 < upper < 1.0:
                boundaries.append(float(upper))
        boundaries = sorted(set(boundaries))
        if not boundaries:
            return 0.5
        distance = min(abs(score - b) for b in boundaries)
        return float(self._clip(distance / 0.17, 0.0, 1.0))

    def _dominant_signal(self, signals: dict[str, float]) -> str:
        return max(signals, key=lambda n: self.weights[n] * signals[n])

    @staticmethod
    def _build_rationale(
        level: str,
        rate_drop: float,
        score: float,
        signals: dict[str, float],
        dominant_signal: str,
        profile: DatasetProfile,
        safety_note: str,
    ) -> str:
        return (
            f"{level.title()} initial prior (rate_drop={rate_drop:.2f}) from "
            f"dataset-risk score={score:.3f}; dominant signal={dominant_signal} "
            f"({signals[dominant_signal]:.3f}). {safety_note}"
            if safety_note
            else f"{level.title()} initial prior (rate_drop={rate_drop:.2f}) from "
                 f"dataset-risk score={score:.3f}; dominant signal={dominant_signal} "
                 f"({signals[dominant_signal]:.3f})."
        )

    @staticmethod
    def _rising_score(value: float, high: float, low: float) -> float:
        if high <= low:
            raise ValueError("Signal upper bound must be greater than lower bound")
        return InitialPolicyGenerator._clip((float(value) - low) / (high - low), 0.0, 1.0)

    @staticmethod
    def _falling_score(value: float, low: float, high: float) -> float:
        return 1.0 - InitialPolicyGenerator._rising_score(value, high, low)

    @staticmethod
    def _clip(value: float, low: float, high: float) -> float:
        return float(max(low, min(high, float(value))))

    def _validate_config(self) -> None:
        if not self.policy_levels:
            raise ValueError("At least one policy level is required")
        if set(self.policy_levels) != set(self.thresholds):
            raise ValueError("Policy levels and thresholds must contain the same names")
        missing = {"small_dataset", "low_samples_features", "feature_redundancy", "missingness", "imbalance"} - set(self.weights)
        if missing:
            raise ValueError(f"Weights are missing required signals: {sorted(missing)}")
        for optional in ("dimensionality", "noise", "outlier"):
            self.weights.setdefault(optional, 0.0)
        if any(v < 0 for v in self.weights.values()) or sum(self.weights.values()) <= 0:
            raise ValueError("Signal weights must be non-negative and sum to > 0")
        for level, policy in self.policy_levels.items():
            rate = policy.get("rate_drop")
            if rate is None or not 0.0 <= float(rate) <= 1.0:
                raise ValueError(f"rate_drop for {level} must be in [0, 1]")
        for level, bounds in self.thresholds.items():
            if not isinstance(bounds, list) or len(bounds) != 2:
                raise ValueError(f"Threshold for {level} must be [lower, upper]")
            lo, hi = map(float, bounds)
            if not 0.0 <= lo < hi <= 1.01:
                raise ValueError(f"Invalid threshold for {level}: {bounds}")
