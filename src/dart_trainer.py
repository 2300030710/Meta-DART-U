"""Chunked XGBoost DART trainer with explicit continuation semantics."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import xgboost as xgb


@dataclass(frozen=True)
class DartConfig:
    max_rounds: int = 60
    adapt_every: int = 5
    max_depth: int = 3
    learning_rate: float = 0.10
    min_child_weight: float = 1.0
    subsample: float = 1.0
    colsample_bytree: float = 1.0
    seed: int = 42
    n_jobs: int = 1
    verbose_eval: bool = False
    min_rate_drop: float = 0.0
    max_rate_drop: float = 1.0
    skip_drop: float = 0.0
    one_drop: int = 0
    normalize_type: str = "tree"
    sample_type: str = "uniform"
    verify_effective_rate_drop: bool = False


class DartTrainer:
    """Train DART in chunks; the caller controls dropout parameters."""

    def __init__(self, config: DartConfig | None = None):
        self.config = config or DartConfig()
        self._validate_config()
        self._train_matrix: xgb.DMatrix | None = None
        self._eval_matrices: dict[str, xgb.DMatrix] = {}
        self.chunk_history: list[dict[str, float]] = []

    def _validate_config(self) -> None:
        if self.config.max_rounds <= 0 or self.config.adapt_every <= 0:
            raise ValueError("max_rounds and adapt_every must be positive")

        if self.config.max_depth <= 0 or self.config.learning_rate <= 0:
            raise ValueError("max_depth and learning_rate must be positive")

        if (
            not 0 < self.config.subsample <= 1
            or not 0 < self.config.colsample_bytree <= 1
        ):
            raise ValueError(
                "subsample and colsample_bytree must be in (0,1]"
            )

        if not 0 <= self.config.min_rate_drop <= self.config.max_rate_drop <= 1:
            raise ValueError("invalid trainer rate_drop bounds")

        if self.config.n_jobs <= 0:
            raise ValueError("n_jobs must be positive")

        if not 0.0 <= self.config.skip_drop <= 1.0:
            raise ValueError("skip_drop must be in [0, 1]")

        if int(self.config.one_drop) not in (0, 1):
            raise ValueError("one_drop must be 0 or 1")

        if self.config.normalize_type not in ("tree", "forest"):
            raise ValueError(
                "normalize_type must be 'tree' or 'forest'"
            )

        if self.config.sample_type not in ("uniform", "weighted"):
            raise ValueError(
                "sample_type must be 'uniform' or 'weighted'"
            )

    def base_params(
        self,
        n_classes: int,
        rate_drop: float,
        skip_drop: float | None = None,
    ) -> dict[str, Any]:
        if n_classes < 2:
            raise ValueError("n_classes must be at least 2")

        if not self.config.min_rate_drop <= rate_drop <= self.config.max_rate_drop:
            raise ValueError(
                f"rate_drop {rate_drop} outside trainer bounds"
            )

        effective_skip_drop = (
            float(self.config.skip_drop)
            if skip_drop is None
            else float(skip_drop)
        )

        if not 0.0 <= effective_skip_drop <= 1.0:
            raise ValueError(
                f"skip_drop {effective_skip_drop} outside [0, 1]"
            )

        return {
            "booster": "dart",
            "objective": "multi:softprob",
            "num_class": int(n_classes),
            "max_depth": self.config.max_depth,
            "eta": self.config.learning_rate,
            "min_child_weight": self.config.min_child_weight,
            "subsample": self.config.subsample,
            "colsample_bytree": self.config.colsample_bytree,
            "rate_drop": float(rate_drop),
            "skip_drop": effective_skip_drop,
            "sample_type": str(self.config.sample_type),
            "normalize_type": str(self.config.normalize_type),
            "one_drop": int(self.config.one_drop),
            "seed": self.config.seed,
            "nthread": self.config.n_jobs,
            "tree_method": "hist",
            "device": "cuda",
        }

    def _get_train_matrix(
        self,
        X_train: Any,
        y_train: np.ndarray,
    ) -> xgb.DMatrix:
        if self._train_matrix is None:
            self._train_matrix = xgb.DMatrix(
                X_train,
                label=np.asarray(y_train),
            )

        return self._train_matrix

    def _get_eval_matrices(
        self,
        eval_sets: list[tuple[Any, str]],
    ) -> list[tuple[xgb.DMatrix, str]]:
        result = []

        for X_eval, name in eval_sets:
            if name not in self._eval_matrices:
                self._eval_matrices[name] = xgb.DMatrix(X_eval)

            result.append(
                (self._eval_matrices[name], name)
            )

        return result

    def train_chunk(
        self,
        booster: xgb.Booster | None,
        X_train: Any,
        y_train: np.ndarray,
        rate_drop: float,
        n_classes: int,
        rounds: int,
        eval_sets: list[tuple[Any, str]] | None = None,
        skip_drop: float | None = None,
    ) -> xgb.Booster:
        if rounds <= 0:
            raise ValueError("rounds must be positive")

        dtrain = self._get_train_matrix(
            X_train,
            y_train,
        )

        params = self.base_params(
            n_classes,
            float(rate_drop),
            skip_drop=skip_drop,
        )

        evals = (
            self._get_eval_matrices(eval_sets)
            if eval_sets
            else None
        )

        before = (
            int(booster.num_boosted_rounds())
            if booster is not None
            else 0
        )

        updated = xgb.train(
            params=params,
            dtrain=dtrain,
            num_boost_round=int(rounds),
            evals=evals,
            xgb_model=booster,
            verbose_eval=self.config.verbose_eval,
        )

        after = int(
            updated.num_boosted_rounds()
        )

        if after != before + rounds:
            raise RuntimeError(
                "Unexpected continuation length: "
                f"expected {before + rounds}, got {after}"
            )

        requested_skip_drop = (
            float(self.config.skip_drop)
            if skip_drop is None
            else float(skip_drop)
        )

        effective_rate_drop, effective_skip_drop = (
            self.dart_dropout_from_config(updated)
        )

        row = {
            "start_round": float(before),
            "end_round": float(after),
            "rounds": float(rounds),
            "rate_drop": float(rate_drop),
            "skip_drop": float(requested_skip_drop),
            "effective_rate_drop": float(effective_rate_drop),
            "effective_skip_drop": float(effective_skip_drop),
        }

        if self.config.verify_effective_rate_drop:
            if not np.isclose(
                effective_rate_drop,
                rate_drop,
                rtol=1e-6,
                atol=1e-6,
            ):
                raise RuntimeError(
                    f"Requested rate_drop={rate_drop}, "
                    f"effective={effective_rate_drop}"
                )

            if not np.isclose(
                effective_skip_drop,
                requested_skip_drop,
                rtol=1e-6,
                atol=1e-6,
            ):
                raise RuntimeError(
                    f"Requested skip_drop={requested_skip_drop}, "
                    f"effective={effective_skip_drop}"
                )

        self.chunk_history.append(row)

        return updated

    def next_chunk_size(
        self,
        current_round: int,
    ) -> int:
        if current_round < 0:
            raise ValueError(
                "current_round cannot be negative"
            )

        if current_round >= self.config.max_rounds:
            return 0

        return min(
            self.config.adapt_every,
            self.config.max_rounds - current_round,
        )

    @staticmethod
    def dart_dropout_from_config(
        booster: xgb.Booster,
    ) -> tuple[float, float]:
        cfg = json.loads(
            booster.save_config()
        )

        try:
            dart_params = cfg[
                "learner"
            ][
                "gradient_booster"
            ][
                "dart_train_param"
            ]

            rate_drop = float(
                dart_params["rate_drop"]
            )
            skip_drop = float(
                dart_params["skip_drop"]
            )

            return rate_drop, skip_drop

        except KeyError as exc:
            raise RuntimeError(
                "Could not locate DART rate_drop/skip_drop "
                "in XGBoost config"
            ) from exc

    @staticmethod
    def rate_drop_from_config(
        booster: xgb.Booster,
    ) -> float:
        rate_drop, _ = DartTrainer.dart_dropout_from_config(
            booster
        )
        return rate_drop

    @staticmethod
    def skip_drop_from_config(
        booster: xgb.Booster,
    ) -> float:
        _, skip_drop = DartTrainer.dart_dropout_from_config(
            booster
        )
        return skip_drop

    def verify_dynamic_rate_drop(
        self,
        X_train: Any,
        y_train: np.ndarray,
        n_classes: int,
        first_rate_drop: float,
        second_rate_drop: float,
    ) -> bool:
        if np.isclose(
            first_rate_drop,
            second_rate_drop,
        ):
            raise ValueError(
                "first_rate_drop and second_rate_drop "
                "must differ"
            )

        first = self.train_chunk(
            None,
            X_train,
            y_train,
            first_rate_drop,
            n_classes,
            1,
        )

        second = self.train_chunk(
            first,
            X_train,
            y_train,
            second_rate_drop,
            n_classes,
            1,
        )

        return bool(
            np.isclose(
                self.rate_drop_from_config(first),
                first_rate_drop,
                atol=1e-6,
            )
            and np.isclose(
                self.rate_drop_from_config(second),
                second_rate_drop,
                atol=1e-6,
            )
        )

    @staticmethod
    def predict(
        booster: xgb.Booster,
        X: Any,
    ) -> np.ndarray:
        if booster is None:
            raise ValueError(
                "booster cannot be None"
            )

        return np.asarray(
            booster.predict(
                xgb.DMatrix(X)
            )
        )

    def clear_cache(self) -> None:
        self._train_matrix = None
        self._eval_matrices.clear()
        self.chunk_history.clear()