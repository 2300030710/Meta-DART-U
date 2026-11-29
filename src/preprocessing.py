"""Leakage-safe tabular classification preprocessing for generic Adaptive DART."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


@dataclass
class TabularPreprocessor:
    """Fit preprocessing on training data only and reuse it for validation/test."""

    transformer: ColumnTransformer | None = None
    feature_names_: list[str] | None = None

    def fit(self, X: pd.DataFrame) -> "TabularPreprocessor":
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        numeric = X.select_dtypes(include=["number"]).columns.tolist()
        categorical = [c for c in X.columns if c not in numeric]
        transformers = []
        if numeric:
            transformers.append((
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                numeric,
            ))
        if categorical:
            transformers.append((
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
                ]),
                categorical,
            ))
        if not transformers:
            raise ValueError("No usable feature columns")
        self.transformer = ColumnTransformer(transformers, remainder="drop")
        self.transformer.fit(X)
        try:
            self.feature_names_ = self.transformer.get_feature_names_out().tolist()
        except Exception:
            self.feature_names_ = None
        return self

    def transform(self, X: pd.DataFrame):
        if self.transformer is None:
            raise RuntimeError("Preprocessor is not fitted")
        return self.transformer.transform(X)

    def fit_transform(self, X: pd.DataFrame):
        return self.fit(X).transform(X)
