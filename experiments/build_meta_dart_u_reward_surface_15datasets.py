# CHECKPOINT-CONDITIONED META-DART-U REWARD SURFACE
# 15 datasets × 3 seeds × 3 checkpoints × 4 horizons × 25 actions × 5 reps
#
# Reward:
#   R = L_A0(checkpoint -> target_T) - L_action(checkpoint -> target_T)
#
# The A0 baseline is the zero-rate/zero-skip continuation from the SAME
# checkpoint to the SAME target horizon, using the SAME branch seed.
#
# This preserves the paired continuation methodology of the original
# reward-surface experiment while expanding it to the final 15 datasets.

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.datasets import load_breast_cancer, load_digits, load_wine, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.dart_trainer import DartTrainer, DartConfig
from src.preprocessing import TabularPreprocessor
from src.evaluation import evaluate_classification


DATASETS = [
    "cancer",
    "digits",
    "ionosphere",
    "pima",
    "sdss",
    "spambase",
    "wine",
    "yeast",
    "iris",
    "optdigits",
    "pendigits",
    "usps",
    "adult",
    "bank-marketing",
    "vehicle",
]

SEEDS = [42, 101, 2024]
CHECKPOINTS = [10, 20, 30]
HORIZONS = [60, 100, 200, 300]

RATE_LEVELS = [0.00, 0.05, 0.10, 0.15, 0.20]
SKIP_LEVELS = [0.00, 0.20, 0.30, 0.50, 0.70]

REPLICATES = 5

OUT_RAW = Path("results/meta_dart_u_15_reward_surface_raw.csv")
OUT_AGG = Path("results/meta_dart_u_15_reward_surface_aggregated.csv")
OUT_STATES = Path("results/meta_dart_u_15_reward_surface_states.csv")
OUT_CHECKPOINTS = Path("results/meta_dart_u_15_reward_surface_checkpoints.json")
OUT_PROVENANCE = Path("results/meta_dart_u_15_reward_surface_provenance.json")
OUT_RESUME = Path("results/meta_dart_u_15_reward_surface_resume.json")


OPENML_DATASETS = {
    "pima": {"id": 37, "is_large": False, "target": "class"},
    "ionosphere": {"id": 59, "is_large": False, "target": "class"},
    "spambase": {"id": 44, "is_large": False, "target": "class"},
    "yeast": {"id": 181, "is_large": False, "target": "class"},
    "sdss": {"id": 43455, "is_large": True, "target": "class"},
    "optdigits": {"name": "optdigits", "version": 1, "is_large": False},
    "pendigits": {"name": "pendigits", "version": 1, "is_large": False},
    "usps": {"name": "usps", "version": 2, "is_large": False},
    "adult": {"name": "adult", "version": 1, "is_large": False},
    "bank-marketing": {"name": "bank-marketing", "version": 1, "is_large": False},
    "vehicle": {"name": "vehicle", "version": 1, "is_large": False},
}


def load_dataset(name: str):
    """Load one of the final 15 datasets."""
    if name == "cancer":
        d = load_breast_cancer(as_frame=True)
        return d.data.copy(), pd.Series(d.target, name="target")

    if name == "digits":
        d = load_digits()
        return pd.DataFrame(d.data), pd.Series(d.target, name="target")

    if name == "wine":
        d = load_wine()
        return pd.DataFrame(d.data), pd.Series(d.target, name="target")

    if name == "iris":
        d = load_iris(as_frame=True)
        return d.data.copy(), pd.Series(d.target, name="target")

    if name in OPENML_DATASETS:
        spec = OPENML_DATASETS[name]

        if "id" in spec:
            from sklearn.datasets import fetch_openml

            d = fetch_openml(
                data_id=spec["id"],
                as_frame=True,
                parser="auto",
            )
        else:
            from sklearn.datasets import fetch_openml

            d = fetch_openml(
                name=spec["name"],
                version=spec["version"],
                as_frame=True,
                parser="auto",
            )

        X = d.data.copy()

        # SDSS/OpenML 43455 can expose target as a column in the returned
        # frame. Ensure target is never retained as a feature.
        target_name = spec.get("target")

        if target_name is not None and target_name in X.columns:
            y = X[target_name].copy()
            X = X.drop(columns=[target_name])
        else:
            y = pd.Series(d.target, name="target")

        return X, pd.Series(y).reset_index(drop=True)

    raise ValueError(f"Unknown dataset: {name}")


def split_dataset(X, y, seed: int):
    """
    Exact 60/20/20 split:
      60% train
      20% validation
      20% test

    The same split is reused for every checkpoint/action/replicate belonging
    to a dataset-seed unit.
    """
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X,
        y,
        test_size=0.40,
        random_state=seed,
        stratify=y,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp,
        y_tmp,
        test_size=0.50,
        random_state=seed,
        stratify=y_tmp,
    )

    return (
        X_train.reset_index(drop=True),
        X_val.reset_index(drop=True),
        X_test.reset_index(drop=True),
        pd.Series(y_train).reset_index(drop=True),
        pd.Series(y_val).reset_index(drop=True),
        pd.Series(y_test).reset_index(drop=True),
    )


def preprocess(X_train, X_val, X_test):
    prep = TabularPreprocessor()
    Xtr = prep.fit_transform(X_train)
    Xv = prep.transform(X_val)
    Xt = prep.transform(X_test)
    return Xtr, Xv, Xt


def make_dmatrix(X, y):
    return xgb.DMatrix(X, label=y)


def train_a0_to_checkpoint(
    X_train,
    y_train,
    X_val,
    y_val,
    seed: int,
    checkpoint: int,
):
    """
    Train the A0 trajectory incrementally from round 0 to the requested
    checkpoint. A0 is rate_drop=0 and skip_drop=0.
    """
    config = DartConfig(
        max_rounds=checkpoint,
        adapt_every=10,
        seed=seed,
        n_jobs=1,
        min_rate_drop=0.0,
        max_rate_drop=0.3,
        skip_drop=0.0,
        one_drop=0,
        normalize_type="tree",
        sample_type="uniform",
    )

    trainer = DartTrainer(config)

    params = trainer.base_params(
        n_classes=len(np.unique(y_train)),
        rate_drop=0.0,
        skip_drop=0.0,
    )

    dtrain = make_dmatrix(X_train, y_train)
    dval = make_dmatrix(X_val, y_val)

    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=checkpoint,
        evals=[(dval, "val")],
        verbose_eval=False,
    )

    val_prob = booster.predict(dval)
    val_pred = np.argmax(val_prob, axis=1)

    try:
        cp_loss = float(
            evaluate_classification(
                y_val,
                val_prob,
                val_pred,
            )["log_loss"]
        )
    except Exception:
        from sklearn.metrics import log_loss
        cp_loss = float(log_loss(y_val, val_prob))

    raw = booster.save_raw(raw_format="ubj")

    return booster, raw, cp_loss


def continuation_from_checkpoint(
    checkpoint_raw: bytes,
    X_train,
    y_train,
    X_val,
    y_val,
    seed: int,
    checkpoint: int,
    target_T: int,
    rate_drop: float,
    skip_drop: float,
):
    """
    Continue the SAME checkpointed A0 model to target_T using one candidate
    policy.

    The branch seed is shared across all 25 candidate actions for a given
    dataset/seed/checkpoint/target/replicate so that the action comparison
    remains paired.
    """
    if target_T <= checkpoint:
        raise ValueError(
            f"target_T={target_T} must be greater than checkpoint={checkpoint}"
        )

    config = DartConfig(
        max_rounds=target_T,
        adapt_every=10,
        seed=seed,
        n_jobs=1,
        min_rate_drop=0.0,
        max_rate_drop=0.3,
        skip_drop=skip_drop,
        one_drop=0,
        normalize_type="tree",
        sample_type="uniform",
    )

    trainer = DartTrainer(config)

    params = trainer.base_params(
        n_classes=len(np.unique(y_train)),
        rate_drop=float(rate_drop),
        skip_drop=float(skip_drop),
    )

    dtrain = make_dmatrix(X_train, y_train)
    dval = make_dmatrix(X_val, y_val)

    booster = xgb.Booster()
    booster.load_model(bytearray(checkpoint_raw))

    continuation_rounds = target_T - checkpoint

    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=continuation_rounds,
        evals=[(dval, "val")],
        xgb_model=booster,
        verbose_eval=False,
    )

    val_prob = booster.predict(dval)
    val_pred = np.argmax(val_prob, axis=1)

    try:
        metrics = evaluate_classification(
            y_val,
            val_prob,
            val_pred,
        )
        loss = float(metrics["log_loss"])
    except Exception:
        from sklearn.metrics import log_loss
        loss = float(log_loss(y_val, val_prob))

    return booster, loss


def stable_hash_file(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def append_rows(rows):
    if not rows:
        return

    df = pd.DataFrame(rows)

    header = not OUT_RAW.exists()
    df.to_csv(
        OUT_RAW,
        mode="a",
        header=header,
        index=False,
    )


def aggregate_raw():
    df = pd.read_csv(OUT_RAW)

    group_cols = [
        "dataset",
        "seed",
        "checkpoint",
        "target_T",
        "rate_drop",
        "skip_drop",
    ]

    agg = (
        df.groupby(group_cols, as_index=False)
        .agg(
            mean_R=("reward", "mean"),
            std_R=("reward", "std"),
            mean_candidate_log_loss=("candidate_log_loss", "mean"),
            mean_a0_log_loss=("a0_log_loss", "mean"),
            n_replicates=("reward", "count"),
        )
    )

    agg["std_R"] = agg["std_R"].fillna(0.0)
    agg["maturity_fraction"] = (
        agg["checkpoint"].astype(float) / 300.0
    )

    agg.to_csv(OUT_AGG, index=False)

    return agg


def build_state_table():
    raw = pd.read_csv(OUT_RAW)

    state_cols = [
        "dataset",
        "seed",
        "checkpoint",
        "state_id",
        "maturity_fraction",
        "cp_loss",
        "history_action",
        "state_source",
    ]

    states = (
        raw[state_cols]
        .drop_duplicates()
        .sort_values(
            ["dataset", "seed", "checkpoint"]
        )
        .reset_index(drop=True)
    )

    states.to_csv(OUT_STATES, index=False)

    return states


def validate_integrity():
    raw = pd.read_csv(OUT_RAW)
    agg = pd.read_csv(OUT_AGG)
    states = pd.read_csv(OUT_STATES)

    actual_datasets = raw["dataset"].nunique()
    actual_seeds = raw["seed"].nunique()
    actual_checkpoints = raw["checkpoint"].nunique()
    actual_horizons = raw["target_T"].nunique()

    expected_raw = (
        actual_datasets
        * actual_seeds
        * actual_checkpoints
        * actual_horizons
        * 25
        * REPLICATES
    )

    expected_agg = (
        actual_datasets
        * actual_seeds
        * actual_checkpoints
        * actual_horizons
        * 25
    )

    expected_states = (
        actual_datasets
        * actual_seeds
        * actual_checkpoints
    )

    print("\n========== REWARD SURFACE INTEGRITY ==========")
    print("Raw rows:", len(raw), "expected:", expected_raw)
    print("Aggregated rows:", len(agg), "expected:", expected_agg)
    print("State rows:", len(states), "expected:", expected_states)

    if len(raw) != expected_raw:
        raise AssertionError(
            f"Raw row count mismatch: {len(raw)} != {expected_raw}"
        )

    if len(agg) != expected_agg:
        raise AssertionError(
            f"Aggregated row count mismatch: {len(agg)} != {expected_agg}"
        )

    if len(states) != expected_states:
        raise AssertionError(
            f"State row count mismatch: {len(states)} != {expected_states}"
        )

    expected_rates = set(RATE_LEVELS)
    expected_skips = set(SKIP_LEVELS)

    if set(raw["rate_drop"].round(10)) != expected_rates:
        raise AssertionError("Unexpected rate grid.")

    if set(raw["skip_drop"].round(10)) != expected_skips:
        raise AssertionError("Unexpected skip grid.")

    actual_checkpoints_set = set(raw["checkpoint"].astype(int))
    actual_horizons_set = set(raw["target_T"].astype(int))

    if actual_checkpoints_set != set(CHECKPOINTS).intersection(actual_checkpoints_set):
        raise AssertionError("Unexpected checkpoint values.")

    if actual_horizons_set != set(HORIZONS).intersection(actual_horizons_set):
        raise AssertionError("Unexpected target horizons.")

    if raw["reward"].isna().any():
        raise AssertionError("NaN rewards detected.")

    if not np.isfinite(raw["reward"].to_numpy()).all():
        raise AssertionError("Non-finite rewards detected.")

    dup_raw = raw.duplicated(
        subset=[
            "dataset",
            "seed",
            "checkpoint",
            "target_T",
            "rate_drop",
            "skip_drop",
            "replicate",
        ]
    ).sum()

    if dup_raw:
        raise AssertionError(
            f"Duplicate raw units detected: {dup_raw}"
        )

    counts = (
        raw.groupby(
            [
                "dataset",
                "seed",
                "checkpoint",
                "target_T",
                "rate_drop",
                "skip_drop",
            ]
        )
        .size()
    )

    if not (counts == REPLICATES).all():
        raise AssertionError(
            "Not every action/state/horizon group has exactly "
            f"{REPLICATES} replicates."
        )

    # A0 continuation must exist exactly once per replicate.
    a0 = raw[
        (raw["rate_drop"] == 0.0)
        & (raw["skip_drop"] == 0.0)
    ]

    expected_a0 = (
        actual_datasets
        * actual_seeds
        * actual_checkpoints
        * actual_horizons
        * REPLICATES
    )

    if len(a0) != expected_a0:
        raise AssertionError(
            f"A0 rows mismatch: {len(a0)} != {expected_a0}"
        )

    # Every reward must use the same A0 continuation baseline for its
    # dataset/seed/checkpoint/target/replicate.
    key_cols = [
        "dataset",
        "seed",
        "checkpoint",
        "target_T",
        "replicate",
    ]

    baseline = (
        a0[
            key_cols
            + ["candidate_log_loss"]
        ]
        .rename(
            columns={
                "candidate_log_loss": "expected_a0_log_loss"
            }
        )
    )

    merged = raw.merge(
        baseline,
        on=key_cols,
        how="left",
        validate="many_to_one",
    )

    if merged["expected_a0_log_loss"].isna().any():
        raise AssertionError(
            "Missing paired A0 continuation baseline."
        )

    baseline_error = np.abs(
        merged["a0_log_loss"]
        - merged["expected_a0_log_loss"]
    )

    if baseline_error.max() > 1e-10:
        raise AssertionError(
            "A0 baseline pairing mismatch: "
            f"max error={baseline_error.max()}"
        )

    reward_error = np.abs(
        merged["reward"]
        - (
            merged["a0_log_loss"]
            - merged["candidate_log_loss"]
        )
    )

    if reward_error.max() > 1e-10:
        raise AssertionError(
            "Reward formula mismatch: "
            f"max error={reward_error.max()}"
        )

    print("Datasets:", sorted(raw["dataset"].unique()))
    print("Seeds:", sorted(raw["seed"].unique()))
    print("Checkpoints:", sorted(raw["checkpoint"].unique()))
    print("Horizons:", sorted(raw["target_T"].unique()))
    print("Rate levels:", sorted(raw["rate_drop"].unique()))
    print("Skip levels:", sorted(raw["skip_drop"].unique()))
    print("Replicates:", sorted(raw["replicate"].unique()))
    print("Duplicate raw units:", dup_raw)
    print("Reward formula verified: R = A0 continuation loss - candidate loss")
    print("A0 pairing verified.")
    print("Checkpoint states verified.")
    print("========== INTEGRITY PASS ==========\n")


def save_provenance():
    provenance = {
        "experiment": "Meta-DART-U checkpoint-conditioned intervention reward surface",
        "datasets": DATASETS,
        "n_datasets": len(DATASETS),
        "seeds": SEEDS,
        "checkpoints": CHECKPOINTS,
        "target_horizons": HORIZONS,
        "rate_levels": RATE_LEVELS,
        "skip_levels": SKIP_LEVELS,
        "replicates": REPLICATES,
        "split": "60/20/20 train/validation/test",
        "metadata": "train-only unlabeled dataset-structure metadata",
        "reward_definition": (
            "R = L_A0(d,s,c->T) - L_action(d,s,c->T)"
        ),
        "a0_policy": {
            "rate_drop": 0.0,
            "skip_drop": 0.0,
        },
        "continuation_method": (
            "Train A0 to checkpoint, save raw booster, "
            "branch from identical checkpoint for each candidate action."
        ),
        "paired_seed": (
            "Same branch seed is used for all 25 actions within "
            "each dataset/seed/checkpoint/target/replicate unit."
        ),
        "raw_expected_rows": (
            len(DATASETS)
            * len(SEEDS)
            * len(CHECKPOINTS)
            * len(HORIZONS)
            * 25
            * REPLICATES
        ),
        "aggregated_expected_rows": (
            len(DATASETS)
            * len(SEEDS)
            * len(CHECKPOINTS)
            * len(HORIZONS)
            * 25
        ),
        "state_expected_rows": (
            len(DATASETS)
            * len(SEEDS)
            * len(CHECKPOINTS)
        ),
        "generated_at": time.strftime(
            "%Y-%m-%dT%H:%M:%S"
        ),
    }

    OUT_PROVENANCE.write_text(
        json.dumps(provenance, indent=2),
        encoding="utf-8",
    )


def unit_key(dataset, seed, checkpoint):
    return f"{dataset}|{int(seed)}|{int(checkpoint)}"


def replicate_key(
    dataset,
    seed,
    checkpoint,
    target_T,
    replicate,
):
    return (
        f"{dataset}|{int(seed)}|{int(checkpoint)}|"
        f"T={int(target_T)}|rep={int(replicate)}"
    )


def expected_rows_per_unit():
    return (
        len(HORIZONS)
        * 25
        * REPLICATES
    )


def load_completed_replicates():
    """
    Detect completed T ? replicate blocks.

    Each completed block contains exactly 25 joint
    (rate_drop, skip_drop) actions.

    The raw CSV is the authoritative resume source.
    """
    if not OUT_RAW.exists():
        return set()

    raw = pd.read_csv(OUT_RAW)

    if raw.empty:
        return set()

    required = {
        "dataset",
        "seed",
        "checkpoint",
        "target_T",
        "rate_drop",
        "skip_drop",
        "replicate",
        "reward",
    }

    missing = required - set(raw.columns)

    if missing:
        raise RuntimeError(
            "Existing reward-surface CSV is missing required "
            f"resume columns: {sorted(missing)}"
        )

    expected_actions = {
        (
            round(float(rate), 10),
            round(float(skip), 10),
        )
        for rate in RATE_LEVELS
        for skip in SKIP_LEVELS
    }

    completed = set()

    grouped = raw.groupby(
        [
            "dataset",
            "seed",
            "checkpoint",
            "target_T",
            "replicate",
        ],
        dropna=False,
    )

    for (
        dataset,
        seed,
        checkpoint,
        target_T,
        replicate,
    ), group in grouped:

        # A valid block must contain exactly 25 rows.
        if len(group) != 25:
            continue

        actual_actions = {
            (
                round(float(rate), 10),
                round(float(skip), 10),
            )
            for rate, skip in zip(
                group["rate_drop"],
                group["skip_drop"],
            )
        }

        # Require exactly the intended 5 ? 5 action grid.
        if actual_actions != expected_actions:
            continue

        # No duplicate action pairs.
        if group.duplicated(
            subset=["rate_drop", "skip_drop"]
        ).any():
            continue

        # All rewards must be finite.
        rewards = group["reward"].to_numpy(
            dtype=float
        )

        if not np.isfinite(rewards).all():
            continue

        completed.add(
            replicate_key(
                dataset,
                seed,
                checkpoint,
                target_T,
                replicate,
            )
        )

    return completed


def load_completed_units():
    """
    Determine completed dataset/seed/checkpoint units from the raw CSV.

    A unit is considered complete only when it contains exactly:
        4 horizons ? 25 actions ? 5 replicates = 500 rows

    The CSV is the source of truth. This makes resume robust even if the
    process was interrupted before the optional JSON manifest was updated.
    """
    if not OUT_RAW.exists():
        return set()

    raw = pd.read_csv(OUT_RAW)

    if raw.empty:
        return set()

    required = {
        "dataset",
        "seed",
        "checkpoint",
        "target_T",
        "rate_drop",
        "skip_drop",
        "replicate",
    }

    missing = required - set(raw.columns)

    if missing:
        raise RuntimeError(
            "Existing reward-surface CSV is missing required resume "
            f"columns: {sorted(missing)}"
        )

    expected = expected_rows_per_unit()

    completed = set()

    grouped = raw.groupby(
        ["dataset", "seed", "checkpoint"],
        dropna=False,
    )

    for (dataset, seed, checkpoint), group in grouped:
        if len(group) != expected:
            continue

        # Require exactly the intended experimental grid before declaring
        # a unit complete.
        if set(group["target_T"].astype(int)) != set(HORIZONS):
            continue

        if set(group["rate_drop"].round(10)) != set(RATE_LEVELS):
            continue

        if set(group["skip_drop"].round(10)) != set(SKIP_LEVELS):
            continue

        if set(group["replicate"].astype(int)) != set(range(1, REPLICATES + 1)):
            continue

        completed.add(
            unit_key(dataset, seed, checkpoint)
        )

    return completed


def save_resume_manifest(
    completed_units,
    completed_replicates,
):
    """
    Save resume information at both levels:

    1. complete dataset/seed/checkpoint units
    2. complete T ? replicate blocks

    The raw CSV remains the authoritative source.
    """

    expected_total_units = (
        len(DATASETS)
        * len(SEEDS)
        * len(CHECKPOINTS)
    )

    expected_total_replicate_blocks = (
        len(DATASETS)
        * len(SEEDS)
        * len(CHECKPOINTS)
        * len(HORIZONS)
        * REPLICATES
    )

    payload = {
        "experiment": (
            "Meta-DART-U 15-dataset "
            "checkpoint-conditioned reward surface"
        ),
        "completed_units": sorted(
            completed_units
        ),
        "completed_unit_count": len(
            completed_units
        ),
        "expected_total_units": (
            expected_total_units
        ),
        "completed_replicates": sorted(
            completed_replicates
        ),
        "completed_replicate_count": len(
            completed_replicates
        ),
        "expected_total_replicate_blocks": (
            expected_total_replicate_blocks
        ),
        "rows_per_replicate_block": 25,
        "rows_per_unit": expected_rows_per_unit(),
        "updated_at": time.strftime(
            "%Y-%m-%dT%H:%M:%S"
        ),
    }

    OUT_RESUME.write_text(
        json.dumps(
            payload,
            indent=2,
        ),
        encoding="utf-8",
    )



def run_unit(
    dataset,
    seed,
    checkpoint,
    horizons,
    completed_replicates=None,
):
    print(
        f"\n[{dataset} | seed={seed} | checkpoint={checkpoint}]"
    )

    if completed_replicates is None:
        completed_replicates = set()

    X, y = load_dataset(dataset)

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = split_dataset(X, y, seed)

    encoder = LabelEncoder()

    y_train_enc = encoder.fit_transform(
        y_train.astype(str)
    )

    y_val_enc = encoder.transform(
        y_val.astype(str)
    )

    X_train_p, X_val_p, _ = preprocess(
        X_train,
        X_val,
        X_test,
    )

    start = time.time()

    _, checkpoint_raw, cp_loss = train_a0_to_checkpoint(
        X_train_p,
        y_train_enc,
        X_val_p,
        y_val_enc,
        seed,
        checkpoint,
    )

    elapsed_checkpoint = time.time() - start

    print(
        f"  checkpoint loss={cp_loss:.6f}, "
        f"checkpoint_time={elapsed_checkpoint:.2f}s"
    )

    checkpoint_hash = hashlib.sha256(
        checkpoint_raw
    ).hexdigest()

    state_id = (
        f"{dataset}_{seed}_{checkpoint}_A0"
    )

    for target_T in horizons:

        if target_T <= checkpoint:
            continue

        for replicate in range(
            1,
            REPLICATES + 1,
        ):

            rep_key = replicate_key(
                dataset,
                seed,
                checkpoint,
                target_T,
                replicate,
            )

            if rep_key in completed_replicates:
                print(
                    f"    T={target_T}, rep={replicate}: "
                    f"already complete -> SKIP"
                )
                continue

            # Hold only this 25-action block in memory.
            rep_rows = []

            branch_seed = (
                int(seed)
                + int(checkpoint) * 100
                + int(replicate) * 1000
            )

            (
                a0_booster,
                a0_loss,
            ) = continuation_from_checkpoint(
                checkpoint_raw,
                X_train_p,
                y_train_enc,
                X_val_p,
                y_val_enc,
                branch_seed,
                checkpoint,
                target_T,
                0.0,
                0.0,
            )

            del a0_booster

            for rate_drop in RATE_LEVELS:
                for skip_drop in SKIP_LEVELS:

                    if (
                        rate_drop == 0.0
                        and skip_drop == 0.0
                    ):
                        candidate_loss = a0_loss

                    else:
                        (
                            candidate_booster,
                            candidate_loss,
                        ) = continuation_from_checkpoint(
                            checkpoint_raw,
                            X_train_p,
                            y_train_enc,
                            X_val_p,
                            y_val_enc,
                            branch_seed,
                            checkpoint,
                            target_T,
                            rate_drop,
                            skip_drop,
                        )

                        del candidate_booster

                    reward = (
                        float(a0_loss)
                        - float(candidate_loss)
                    )

                    rep_rows.append(
                        {
                            "dataset": dataset,
                            "seed": int(seed),
                            "checkpoint": int(checkpoint),
                            "state_id": state_id,
                            "maturity_fraction": (
                                float(checkpoint) / 300.0
                            ),
                            "target_T": int(target_T),
                            "rate_drop": float(rate_drop),
                            "skip_drop": float(skip_drop),
                            "replicate": int(replicate),
                            "branch_seed": int(branch_seed),
                            "cp_loss": float(cp_loss),
                            "a0_log_loss": float(a0_loss),
                            "candidate_log_loss": float(
                                candidate_loss
                            ),
                            "reward": float(reward),
                            "history_action": "A0",
                            "state_source": (
                                "A0_incremental_checkpoint"
                            ),
                            "checkpoint_sha256": (
                                checkpoint_hash
                            ),
                            "one_drop": 0,
                            "normalize_type": "tree",
                            "sample_type": "uniform",
                            "is_zero_rate_control": int(
                                rate_drop == 0.0
                                and skip_drop == 0.0
                            ),
                        }
                    )

            if len(rep_rows) != 25:
                raise RuntimeError(
                    f"Expected 25 rows for "
                    f"{dataset}, seed={seed}, "
                    f"checkpoint={checkpoint}, "
                    f"T={target_T}, rep={replicate}; "
                    f"got {len(rep_rows)}"
                )

            # ------------------------------------------------
            # CRITICAL RESUME CHECKPOINT:
            # save immediately after this 25-row block.
            # ------------------------------------------------
            append_rows(rep_rows)

            completed_replicates.add(
                rep_key
            )

            completed_units_now = (
                load_completed_units()
            )

            save_resume_manifest(
                completed_units_now,
                completed_replicates,
            )

            print(
                f"    T={target_T}, rep={replicate}: "
                f"25 actions complete + SAVED"
            )

    print(
        f"  completed requested blocks for "
        f"{dataset} | seed={seed} | checkpoint={checkpoint}"
    )



def smoke_expected_rows():
    # One dataset × one seed × one checkpoint × one horizon ×
    # 25 actions × 5 reps.
    return 25 * REPLICATES


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Delete existing raw reward-surface output before running.",
    )

    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="Optional subset of datasets.",
    )

    args = parser.parse_args()

    if args.fresh:
        if OUT_RAW.exists():
            OUT_RAW.unlink()

        if OUT_AGG.exists():
            OUT_AGG.unlink()

        if OUT_STATES.exists():
            OUT_STATES.unlink()

        if OUT_CHECKPOINTS.exists():
            OUT_CHECKPOINTS.unlink()

        if OUT_PROVENANCE.exists():
            OUT_PROVENANCE.unlink()

        if OUT_RESUME.exists():
            OUT_RESUME.unlink()

    datasets = (
        args.datasets
        if args.datasets
        else DATASETS
    )

    seeds = SEEDS
    checkpoints = CHECKPOINTS
    horizons = HORIZONS

    print("==============================================")
    print("Meta-DART-U 15-dataset reward surface")
    print("==============================================")
    print("Datasets:", datasets)
    print("Seeds:", seeds)
    print("Checkpoints:", checkpoints)
    print("Horizons:", horizons)
    print("Rate levels:", RATE_LEVELS)
    print("Skip levels:", SKIP_LEVELS)
    print("Replicates:", REPLICATES)
    print("==============================================\n")

    completed_units = load_completed_units()
    completed_replicates = load_completed_replicates()

    print(
        f"Resume status: "
        f"{len(completed_units)} completed units, "
        f"{len(completed_replicates)} completed "
        f"T?replicate blocks detected from raw CSV."
    )

    total_requested_units = (
        len(datasets)
        * len(seeds)
        * len(checkpoints)
    )

    for dataset in datasets:
        for seed in seeds:
            for checkpoint in checkpoints:

                key = unit_key(
                    dataset,
                    seed,
                    checkpoint,
                )

                if key in completed_units:
                    print(
                        f"SKIP completed unit: "
                        f"{dataset} | seed={seed} | checkpoint={checkpoint}"
                    )
                    continue

                run_unit(
                    dataset,
                    seed,
                    checkpoint,
                    horizons,
                    completed_replicates,
                )

                refreshed = load_completed_units()

                if key in refreshed:
                    completed_units = refreshed

                completed_replicates = (
                    load_completed_replicates()
                )

                save_resume_manifest(
                    completed_units,
                    completed_replicates,
                )

                print(
                    f"CHECKPOINT SAVED: {key} | "
                    f"{len(completed_units)}/{total_requested_units} "
                    f"complete units | "
                    f"{len(completed_replicates)} "
                    f"T?replicate blocks"
                )

    # Always rebuild aggregate/state artifacts from raw source.
    aggregate_raw()
    build_state_table()
    save_provenance()

    completed_units = load_completed_units()
    completed_replicates = load_completed_replicates()

    save_resume_manifest(
        completed_units,
        completed_replicates,
    )

    validate_integrity()

    print("Artifacts:")
    print(" ", OUT_RAW)
    print(" ", OUT_AGG)
    print(" ", OUT_STATES)
    print(" ", OUT_PROVENANCE)
    print(" ", OUT_RESUME)

    print(
        f"Completed units: "
        f"{len(completed_units)}/{total_requested_units}"
    )

    print(
        f"Completed T?replicate blocks: "
        f"{len(completed_replicates)}"
    )



if __name__ == "__main__":
    main()
