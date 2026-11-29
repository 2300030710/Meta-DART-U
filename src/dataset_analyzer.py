"""Lightweight dataset profiling for dataset-aware Adaptive DART."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Hashable

import numpy as np
import pandas as pd


@dataclass
class DatasetProfile:
    """Ten core, cheap dataset meta-features used by the initial policy."""

    n_samples: int
    n_features: int
    n_classes: int
    class_distribution: dict[Hashable, int]
    imbalance_ratio: float
    missing_ratio: float
    samples_features_ratio: float
    numeric_features: int
    categorical_features: int
    mean_abs_correlation: float | None
    # Fuzzy/meta diagnostics: deliberately separate from the original
    # ten core features so downstream memory/tests remain compatible.
    fuzzy_membership: dict[str, float] | None = None
    dimensionality_score: float = 0.0
    noise_score: float = 0.0
    class_entropy: float = 0.0
    outlier_score: float = 0.0
    # Not counted as a meta-feature; used only as a stable memory key.
    dataset_signature: str = ""

    def as_dict(self) -> dict[str, Any]:
        """Return the original ten research meta-features.

        Fuzzy/extended diagnostics are exposed separately through
        ``fuzzy_features`` and dedicated profile attributes so the original
        public contract remains stable.
        """
        return {
            "n_samples": int(self.n_samples),
            "n_features": int(self.n_features),
            "n_classes": int(self.n_classes),
            "class_distribution": {str(k): int(v) for k, v in self.class_distribution.items()},
            "imbalance_ratio": float(self.imbalance_ratio),
            "missing_ratio": float(self.missing_ratio),
            "samples_features_ratio": float(self.samples_features_ratio),
            "numeric_features": int(self.numeric_features),
            "categorical_features": int(self.categorical_features),
            "mean_abs_correlation": (
                None if self.mean_abs_correlation is None else float(self.mean_abs_correlation)
            ),
        }

    def memory_key(self) -> str:
        """Return the stable signature used by policy memory."""
        return self.dataset_signature

    def __repr__(self) -> str:
        corr = (
            f"{self.mean_abs_correlation:.4f}"
            if self.mean_abs_correlation is not None
            else "N/A"
        )
        return (
            "DATASET PROFILE\n"
            "-------------------------\n"
            f"Samples: {self.n_samples}\n"
            f"Features: {self.n_features}\n"
            f"Classes: {self.n_classes}\n"
            f"Imbalance Ratio: {self.imbalance_ratio:.2f}\n"
            f"Missing Ratio: {self.missing_ratio:.2f}%\n"
            f"Samples/Features: {self.samples_features_ratio:.2f}\n"
            f"Numeric Features: {self.numeric_features}\n"
            f"Categorical Features: {self.categorical_features}\n"
            f"Mean Absolute Correlation: {corr}\n"
            f"Dataset Signature: {self.dataset_signature}\n"
            "-------------------------"
        )


class DatasetAnalyzer:
    """Extract cheap, deterministic classification-dataset meta-features."""

    def __init__(self, config: dict[str, Any] | None = None):
        cfg = (config or {}).get("dataset_analyzer", {})
        self.correlation_method = cfg.get("correlation_method", "pearson")
        self.min_numeric_for_correlation = int(
            cfg.get("min_numeric_for_correlation", 2)
        )
        if self.min_numeric_for_correlation < 2:
            raise ValueError("min_numeric_for_correlation must be >= 2")

    def analyze(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
    ) -> DatasetProfile:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        X = X.reset_index(drop=True)
        y_arr = np.asarray(y).ravel()

        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a non-empty 2-D feature matrix")
        if len(y_arr) != len(X) or len(y_arr) == 0:
            raise ValueError("X and y must contain the same non-zero number of samples")
        if pd.isna(y_arr).any():
            raise ValueError("Target labels contain missing values")

        n_samples, n_features = X.shape
        n_classes, class_dist, imbalance_ratio = self._class_stats(y_arr)
        if n_classes < 2:
            raise ValueError("Classification requires at least two classes")

        numeric, categorical = self._feature_types(X)
        missing = self._missing_ratio(X)
        ratio = self._samples_features_ratio(n_samples, n_features)
        corr = self._mean_abs_correlation(X, numeric)
        dimensionality = self._dimensionality_score(n_samples, n_features)
        entropy = self._class_entropy(y_arr)
        noise = self._noise_proxy(X, y_arr)
        outlier = self._outlier_score(X)
        fuzzy = {
            "small_sample": self._sigmoid_membership(n_samples, 180.0, 0.018),
            "high_dimensional": dimensionality,
            "low_sample_feature": float(1.0 / (1.0 + np.exp(np.clip((ratio - 10.0) / 5.0, -30, 30)))),
            "redundancy": self._clip((corr or 0.0) ** 1.15, 0.0, 1.0),
            "missingness": self._clip(missing / 15.0, 0.0, 1.0),
            "imbalance": self._clip(np.log1p(max(0.0, imbalance_ratio - 1.0)) / np.log(6.0), 0.0, 1.0),
            "noise": noise,
            "outlier": outlier,
            "class_uncertainty": self._clip(1.0 - entropy, 0.0, 1.0),
        }
        signature = self._dataset_signature(
            n_samples=n_samples,
            n_features=n_features,
            n_classes=n_classes,
            numeric_features=numeric,
            categorical_features=categorical,
            imbalance_ratio=imbalance_ratio,
            missing_ratio=missing,
            samples_features_ratio=ratio,
            mean_abs_correlation=corr,
            dimensionality_score=dimensionality,
            noise_score=noise,
            class_entropy=entropy,
            outlier_score=outlier,
        )

        return DatasetProfile(
            n_samples=n_samples,
            n_features=n_features,
            n_classes=n_classes,
            class_distribution=class_dist,
            imbalance_ratio=imbalance_ratio,
            missing_ratio=missing,
            samples_features_ratio=ratio,
            numeric_features=numeric,
            categorical_features=categorical,
            mean_abs_correlation=corr,
            fuzzy_membership=fuzzy,
            dimensionality_score=dimensionality,
            noise_score=noise,
            class_entropy=entropy,
            outlier_score=outlier,
            dataset_signature=signature,
        )

    def fuzzy_features(self, profile: DatasetProfile) -> dict[str, float]:
        """Return smooth [0,1] memberships instead of brittle binary flags.

        The memberships describe *degree* of risk, not a hard dataset class.
        This makes the initial policy less sensitive to arbitrary thresholds.
        """
        f = profile.fuzzy_membership or {}
        return {k: float(np.clip(v, 0.0, 1.0)) for k, v in f.items()}

    def analyze_csv(self, path: str | Path, target_column: str) -> DatasetProfile:
        df = pd.read_csv(path)
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in {path}")
        return self.analyze(df.drop(columns=[target_column]), df[target_column])

    @staticmethod
    def _class_stats(y: np.ndarray) -> tuple[int, dict[Hashable, int], float]:
        classes, counts = np.unique(y, return_counts=True)
        dist = {
            c.item() if hasattr(c, "item") else c: int(n)
            for c, n in zip(classes, counts)
        }
        ratio = float(counts.max() / counts.min()) if counts.min() > 0 else float("inf")
        return int(classes.size), dist, ratio

    @staticmethod
    def _missing_ratio(X: pd.DataFrame) -> float:
        return float(X.isna().sum().sum() / X.size * 100.0) if X.size else 0.0

    @staticmethod
    def _samples_features_ratio(n_samples: int, n_features: int) -> float:
        return float(n_samples / n_features) if n_features else 0.0

    @staticmethod
    def _feature_types(X: pd.DataFrame) -> tuple[int, int]:
        numeric = int(X.select_dtypes(include="number").shape[1])
        return numeric, int(X.shape[1] - numeric)

    def _mean_abs_correlation(self, X: pd.DataFrame, numeric_count: int) -> float | None:
        if numeric_count < self.min_numeric_for_correlation:
            return None
        numeric = X.select_dtypes(include="number")
        corr = numeric.corr(method=self.correlation_method)
        if corr.shape[0] < 2:
            return None
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        values = upper.abs().stack().dropna()
        return float(values.mean()) if not values.empty else None

    @staticmethod
    def _clip(value: float, low: float, high: float) -> float:
        return float(max(low, min(high, float(value))))

    @staticmethod
    def _sigmoid_membership(value: float, midpoint: float, slope: float) -> float:
        z = (float(value) - midpoint) * slope
        # Decreasing membership: risk is high below the midpoint and falls
        # smoothly as sample count grows.
        return float(1.0 / (1.0 + np.exp(np.clip(z, -30, 30))))

    @classmethod
    def _dimensionality_score(cls, n_samples: int, n_features: int) -> float:
        ratio = n_samples / max(1, n_features)
        # Near 0 when there are many samples per feature; near 1 when p is
        # large relative to n. Smooth rather than a binary p>n rule.
        return cls._clip(1.0 / (1.0 + np.exp((ratio - 20.0) / 8.0)), 0.0, 1.0)

    @staticmethod
    def _class_entropy(y: np.ndarray) -> float:
        _, counts = np.unique(y, return_counts=True)
        p = counts / counts.sum()
        entropy = -float(np.sum(p * np.log(p + 1e-12)))
        return float(entropy / np.log(len(p))) if len(p) > 1 else 0.0

    @classmethod
    def _noise_proxy(cls, X: pd.DataFrame, y: np.ndarray) -> float:
        """Cheap supervised noise proxy based on within/between dispersion."""
        numeric = X.select_dtypes(include="number")
        if numeric.shape[1] == 0:
            return 0.0
        vals = numeric.apply(pd.to_numeric, errors="coerce")
        vals = vals.fillna(vals.median(numeric_only=True)).fillna(0.0)
        arr = vals.to_numpy(dtype=float)
        overall = np.nanvar(arr, axis=0) + 1e-12
        within_parts = []
        for c in np.unique(y):
            group = arr[y == c]
            if len(group) > 1:
                within_parts.append(np.nanvar(group, axis=0))
        if not within_parts:
            return 0.0
        within = np.nanmean(np.vstack(within_parts), axis=0)
        ratio = float(np.mean(within / overall))
        return cls._clip(ratio, 0.0, 1.0)

    @classmethod
    def _outlier_score(cls, X: pd.DataFrame) -> float:
        numeric = X.select_dtypes(include="number")
        if numeric.shape[1] == 0 or len(numeric) < 8:
            return 0.0
        a = numeric.to_numpy(dtype=float)
        med = np.nanmedian(a, axis=0)
        mad = np.nanmedian(np.abs(a - med), axis=0) + 1e-9
        valid = mad > 1e-8
        if not np.any(valid):
            return 0.0
        robust_z = np.abs((a[:, valid] - med[valid]) / (1.4826 * mad[valid]))
        # A single extreme value is not enough to label a row as noisy.
        min_extremes = max(2, int(np.ceil(0.10 * robust_z.shape[1])))
        row_outlier = np.sum(robust_z > 6.0, axis=1) >= min_extremes
        return cls._clip(float(np.mean(row_outlier)), 0.0, 1.0)

    @staticmethod
    def _dataset_signature(**kwargs: Any) -> str:
        """Create a compact deterministic signature for memory lookup."""
        payload = json.dumps(kwargs, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Analyze a CSV classification dataset")
    parser.add_argument("csv", type=str)
    parser.add_argument("--target", required=True)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    config = None
    if args.config:
        with open(args.config, encoding="utf-8") as f:
            config = json.load(f)

    profile = DatasetAnalyzer(config).analyze_csv(args.csv, args.target)
    print(profile)
    print(json.dumps(profile.as_dict(), indent=2))


if __name__ == "__main__":
    _main()
