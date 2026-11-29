"""
Final Meta-DART-U benchmark.

Purpose
-------
Evaluate a zero-shot dataset-aware DART action-selection policy using
UNSUPERVISED dataset meta-features.

The policy predicts the reward of all 25 DART actions and selects the
highest predicted action.

Protocols
---------
LOSO: Leave-One-State-Out
LODO: Leave-One-Dataset-Out

Reference arms
--------------
A0
BestFixed
Oracle

The reward surface itself is never used to construct dataset meta-features.
The held-out dataset's meta-features are fixed dataset-level descriptors.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import HistGradientBoostingRegressor


# ================================================================
# CONFIGURATION
# ================================================================

SEED = 42

REWARD_PATH = Path(
    "results/meta_dart_u_15_reward_surface_aggregated.csv"
)

STATES_PATH = Path(
    "results/meta_dart_u_15_reward_surface_states.csv"
)

META_PATH = Path(
    "results/dataset_meta_features_cache.csv"
)

OUT_RESULTS = Path(
    "results/meta_dart_u_final_results.csv"
)

OUT_SUMMARY = Path(
    "results/meta_dart_u_final_summary.csv"
)

OUT_DATASET = Path(
    "results/meta_dart_u_final_dataset_summary.csv"
)


# ================================================================
# FEATURE DEFINITION
# ================================================================

ACTION_FEATURES = [
    "target_T",
    "rate_drop",
    "skip_drop",
]

# IMPORTANT:
# These are dataset-structure features only.
# No n_classes / imbalance / noise / class_uncertainty.
META_UNSUPERVISED = [
    "n_samples",
    "n_features",
    "missing_ratio",
    "samples_features_ratio",
    "numeric_features",
    "categorical_features",
    "mean_abs_correlation",
    "small_sample",
    "high_dimensional",
    "low_sample_feature",
    "redundancy",
    "missingness",
    "outlier",
]


# ================================================================
# DATA LOADING
# ================================================================

def load_data():

    print("[1] Loading reward surface...")

    reward = pd.read_csv(REWARD_PATH)
    states = pd.read_csv(STATES_PATH)

    required_reward = [
        "dataset",
        "seed",
        "checkpoint",
        "target_T",
        "rate_drop",
        "skip_drop",
        "mean_R",
    ]

    missing_reward = [
        c for c in required_reward
        if c not in reward.columns
    ]

    if missing_reward:
        raise ValueError(
            f"Missing reward-surface columns: {missing_reward}"
        )

    required_states = [
        "dataset",
        "seed",
        "checkpoint",
        "state_id",
        "maturity_fraction",
        "cp_loss",
    ]

    missing_states = [
        c for c in required_states
        if c not in states.columns
    ]

    if missing_states:
        raise ValueError(
            f"Missing state columns: {missing_states}"
        )

    df = reward.merge(
        states[required_states],
        on=["dataset", "seed", "checkpoint"],
        how="left",
        validate="many_to_one",
    )

    if df["state_id"].isna().any():
        raise ValueError(
            "Missing state_id after reward/state merge."
        )

    print(f"    Reward rows: {len(df)}")
    print(f"    States: {df['state_id'].nunique()}")
    print(f"    Datasets: {df['dataset'].nunique()}")

    print("[2] Loading meta-features...")

    meta = pd.read_csv(META_PATH)

    required = [
        "dataset"
    ] + META_UNSUPERVISED

    missing = [
        c for c in required
        if c not in meta.columns
    ]

    if missing:
        raise ValueError(
            f"Missing meta-feature columns: {missing}"
        )

    if meta["dataset"].duplicated().any():
        raise ValueError(
            "Meta-feature table contains duplicate dataset rows."
        )

    df = df.merge(
        meta[required],
        on="dataset",
        how="left",
        validate="many_to_one",
    )

    if (
        df[META_UNSUPERVISED]
        .isna()
        .any()
        .any()
    ):
        raise ValueError(
            "Missing meta-features after merge."
        )

    return df


# ================================================================
# REFERENCE ARMS
# ================================================================

def best_fixed_from(train_df):

    idx = (
        train_df
        .groupby(
            [
                "rate_drop",
                "skip_drop",
            ]
        )["mean_R"]
        .mean()
        .idxmax()
    )

    return (
        float(idx[0]),
        float(idx[1]),
    )


def evaluate_group(group, selected_idx, best_fixed):

    a0_mask = (
        np.isclose(
            group["rate_drop"],
            0.0,
        )
        &
        np.isclose(
            group["skip_drop"],
            0.0,
        )
    )

    if not a0_mask.any():
        raise ValueError(
            "A0 action missing from context."
        )

    a0_reward = float(
        group.loc[
            a0_mask,
            "mean_R",
        ].iloc[0]
    )

    bf_mask = (
        np.isclose(
            group["rate_drop"],
            best_fixed[0],
        )
        &
        np.isclose(
            group["skip_drop"],
            best_fixed[1],
        )
    )

    if bf_mask.any():
        best_fixed_reward = float(
            group.loc[
                bf_mask,
                "mean_R",
            ].iloc[0]
        )
    else:
        best_fixed_reward = a0_reward

    oracle_idx = group[
        "mean_R"
    ].idxmax()

    oracle_reward = float(
        group.loc[
            oracle_idx,
            "mean_R",
        ]
    )

    selected_reward = float(
        group.loc[
            selected_idx,
            "mean_R",
        ]
    )

    selected_rate = float(
        group.loc[
            selected_idx,
            "rate_drop",
        ]
    )

    selected_skip = float(
        group.loc[
            selected_idx,
            "skip_drop",
        ]
    )

    oracle_rate = float(
        group.loc[
            oracle_idx,
            "rate_drop",
        ]
    )

    oracle_skip = float(
        group.loc[
            oracle_idx,
            "skip_drop",
        ]
    )

    rank = float(
        group["mean_R"]
        .rank(
            method="min",
            ascending=False,
        )
        .loc[selected_idx]
    )

    return {
        "reward": selected_reward,
        "a0_reward": a0_reward,
        "best_fixed_reward": best_fixed_reward,
        "oracle_reward": oracle_reward,
        "regret": oracle_reward - selected_reward,
        "adv_a0": selected_reward - a0_reward,
        "adv_best_fixed": (
            selected_reward
            - best_fixed_reward
        ),
        "selected_rate": selected_rate,
        "selected_skip": selected_skip,
        "oracle_rate": oracle_rate,
        "oracle_skip": oracle_skip,
        "exact_accuracy": int(
            np.isclose(
                selected_rate,
                oracle_rate,
            )
            and
            np.isclose(
                selected_skip,
                oracle_skip,
            )
        ),
        "action_rank": rank,
    }


# ================================================================
# ONE OUTER FOLD
# ================================================================

def run_fold(
    train_df,
    test_df,
    evaluation,
    outer_fold,
    held_out_group,
):

    best_fixed = best_fixed_from(
        train_df
    )

    X_train = train_df[
        ACTION_FEATURES
    ].copy()

    X_test = test_df[
        ACTION_FEATURES
    ].copy()

    X_train = pd.concat(
        [
            X_train.reset_index(drop=True),
            train_df[
                META_UNSUPERVISED
            ].reset_index(drop=True),
        ],
        axis=1,
    )

    X_test = pd.concat(
        [
            X_test.reset_index(drop=True),
            test_df[
                META_UNSUPERVISED
            ].reset_index(drop=True),
        ],
        axis=1,
    )

    y_train = (
        train_df["mean_R"]
        .reset_index(drop=True)
    )

    model = HistGradientBoostingRegressor(
        max_iter=30,
        max_depth=5,
        random_state=SEED,
    )

    model.fit(
        X_train,
        y_train,
    )

    predictions = model.predict(
        X_test
    )

    pred_df = test_df.copy()

    pred_df[
        "pred_R"
    ] = predictions

    rows = []

    for (
        state_id,
        target_T,
    ), group in pred_df.groupby(
        [
            "state_id",
            "target_T",
        ]
    ):

        # The model chooses the action with
        # maximum predicted reward.
        selected_idx = group[
            "pred_R"
        ].idxmax()

        metrics = evaluate_group(
            group,
            selected_idx,
            best_fixed,
        )

        dataset = group[
            "dataset"
        ].iloc[0]

        rows.append(
            {
                "evaluation": evaluation,
                "outer_fold": outer_fold,
                "held_out_group": held_out_group,
                "policy": "Meta-DART-U",
                "state_id": state_id,
                "dataset": dataset,
                "target_T": target_T,
                "selected_model": "HistGBM",
                **metrics,
            }
        )

    return rows


# ================================================================
# REFERENCE ROWS
# ================================================================

def add_reference_rows(
    train_df,
    test_df,
    evaluation,
    outer_fold,
    held_out_group,
):

    best_fixed = best_fixed_from(
        train_df
    )

    rows = []

    for (
        state_id,
        target_T,
    ), group in test_df.groupby(
        [
            "state_id",
            "target_T",
        ]
    ):

        oracle_idx = group[
            "mean_R"
        ].idxmax()

        a0_mask = (
            np.isclose(
                group["rate_drop"],
                0.0,
            )
            &
            np.isclose(
                group["skip_drop"],
                0.0,
            )
        )

        bf_mask = (
            np.isclose(
                group["rate_drop"],
                best_fixed[0],
            )
            &
            np.isclose(
                group["skip_drop"],
                best_fixed[1],
            )
        )

        a0_idx = group.index[
            a0_mask
        ][0]

        if bf_mask.any():
            bf_idx = group.index[
                bf_mask
            ][0]
        else:
            bf_idx = a0_idx

        oracle_rate = float(
            group.loc[
                oracle_idx,
                "rate_drop",
            ]
        )

        oracle_skip = float(
            group.loc[
                oracle_idx,
                "skip_drop",
            ]
        )

        dataset = group[
            "dataset"
        ].iloc[0]

        references = [
            (
                "A0",
                a0_idx,
            ),
            (
                "BestFixed",
                bf_idx,
            ),
            (
                "Oracle",
                oracle_idx,
            ),
        ]

        for policy, idx in references:

            reward = float(
                group.loc[
                    idx,
                    "mean_R",
                ]
            )

            rate = float(
                group.loc[
                    idx,
                    "rate_drop",
                ]
            )

            skip = float(
                group.loc[
                    idx,
                    "skip_drop",
                ]
            )

            rows.append(
                {
                    "evaluation": evaluation,
                    "outer_fold": outer_fold,
                    "held_out_group": held_out_group,
                    "policy": policy,
                    "state_id": state_id,
                    "dataset": dataset,
                    "target_T": target_T,
                    "selected_model": np.nan,
                    "selected_rate": rate,
                    "selected_skip": skip,
                    "oracle_rate": oracle_rate,
                    "oracle_skip": oracle_skip,
                    "reward": reward,
                    "a0_reward": float(
                        group.loc[
                            a0_idx,
                            "mean_R",
                        ]
                    ),
                    "best_fixed_reward": float(
                        group.loc[
                            bf_idx,
                            "mean_R",
                        ]
                    ),
                    "oracle_reward": float(
                        group.loc[
                            oracle_idx,
                            "mean_R",
                        ]
                    ),
                    "regret": (
                        float(
                            group.loc[
                                oracle_idx,
                                "mean_R",
                            ]
                        )
                        - reward
                    ),
                    "adv_a0": (
                        reward
                        - float(
                            group.loc[
                                a0_idx,
                                "mean_R",
                            ]
                        )
                    ),
                    "adv_best_fixed": (
                        reward
                        - float(
                            group.loc[
                                bf_idx,
                                "mean_R",
                            ]
                        )
                    ),
                    "exact_accuracy": int(
                        np.isclose(
                            rate,
                            oracle_rate,
                        )
                        and
                        np.isclose(
                            skip,
                            oracle_skip,
                        )
                    ),
                    "action_rank": float(
                        group["mean_R"]
                        .rank(
                            method="min",
                            ascending=False,
                        )
                        .loc[idx]
                    ),
                }
            )

    return rows


# ================================================================
# MAIN
# ================================================================

def main():

    start = time.time()

    print(
        "\n=============================================="
    )
    print(
        " META-DART-U FINAL BENCHMARK"
    )
    print(
        "=============================================="
    )

    df = load_data()

    all_rows = []

    # ------------------------------------------------------------
    # LOSO
    # ------------------------------------------------------------

    print(
        "\n=== LOSO ==="
    )

    logo = LeaveOneGroupOut()

    groups = df[
        "state_id"
    ]

    for fold, (
        train_idx,
        test_idx,
    ) in enumerate(
        logo.split(
            df,
            df["mean_R"],
            groups,
        )
    ):

        train_df = df.iloc[
            train_idx
        ].copy()

        test_df = df.iloc[
            test_idx
        ].copy()

        held_out = str(
            groups.iloc[
                test_idx
            ].iloc[0]
        )

        print(
            f"Fold {fold + 1}/"
            f"{groups.nunique()} | "
            f"Held-out: {held_out}"
        )

        all_rows.extend(
            run_fold(
                train_df,
                test_df,
                "LOSO",
                fold,
                held_out,
            )
        )

        all_rows.extend(
            add_reference_rows(
                train_df,
                test_df,
                "LOSO",
                fold,
                held_out,
            )
        )

    # ------------------------------------------------------------
    # LODO
    # ------------------------------------------------------------

    print(
        "\n=== LODO ==="
    )

    groups = df[
        "dataset"
    ]

    for fold, (
        train_idx,
        test_idx,
    ) in enumerate(
        logo.split(
            df,
            df["mean_R"],
            groups,
        )
    ):

        train_df = df.iloc[
            train_idx
        ].copy()

        test_df = df.iloc[
            test_idx
        ].copy()

        held_out = str(
            groups.iloc[
                test_idx
            ].iloc[0]
        )

        print(
            f"Fold {fold + 1}/"
            f"{groups.nunique()} | "
            f"Held-out: {held_out}"
        )

        all_rows.extend(
            run_fold(
                train_df,
                test_df,
                "LODO",
                fold,
                held_out,
            )
        )

        all_rows.extend(
            add_reference_rows(
                train_df,
                test_df,
                "LODO",
                fold,
                held_out,
            )
        )

    # ------------------------------------------------------------
    # Save context-level results
    # ------------------------------------------------------------

    results = pd.DataFrame(
        all_rows
    )

    results.to_csv(
        OUT_RESULTS,
        index=False,
    )

    # ------------------------------------------------------------
    # Main summary
    # ------------------------------------------------------------

    summary = (
        results
        .groupby(
            [
                "evaluation",
                "policy",
            ]
        )
        .agg(
            mean_reward=(
                "reward",
                "mean",
            ),
            mean_adv_a0=(
                "adv_a0",
                "mean",
            ),
            mean_adv_best_fixed=(
                "adv_best_fixed",
                "mean",
            ),
            mean_regret=(
                "regret",
                "mean",
            ),
            median_regret=(
                "regret",
                "median",
            ),
            mean_rank=(
                "action_rank",
                "mean",
            ),
            exact_accuracy=(
                "exact_accuracy",
                "mean",
            ),
        )
        .reset_index()
    )

    summary.to_csv(
        OUT_SUMMARY,
        index=False,
    )

    # ------------------------------------------------------------
    # Dataset-level summary
    # ------------------------------------------------------------

    lodo = results[
        results["evaluation"]
        == "LODO"
    ]

    dataset_summary = (
        lodo
        .groupby(
            [
                "policy",
                "dataset",
            ]
        )
        .agg(
            mean_reward=(
                "reward",
                "mean",
            ),
            mean_adv_a0=(
                "adv_a0",
                "mean",
            ),
            mean_adv_best_fixed=(
                "adv_best_fixed",
                "mean",
            ),
            mean_regret=(
                "regret",
                "mean",
            ),
            mean_rank=(
                "action_rank",
                "mean",
            ),
            exact_accuracy=(
                "exact_accuracy",
                "mean",
            ),
        )
        .reset_index()
    )

    dataset_summary.to_csv(
        OUT_DATASET,
        index=False,
    )

    elapsed = (
        time.time() - start
    )

    print(
        "\n=============================================="
    )
    print(
        " META-DART-U COMPLETE"
    )
    print(
        "=============================================="
    )

    print(
        f"Runtime: {elapsed:.2f}s"
    )

    print(
        "\n=== LODO SUMMARY ==="
    )

    print(
        summary[
            summary["evaluation"]
            == "LODO"
        ].to_string(
            index=False
        )
    )

    print(
        "\n=== DATASET LODO SUMMARY ==="
    )

    print(
        dataset_summary.to_string(
            index=False
        )
    )

    print(
        "\nSaved:"
    )

    print(
        OUT_RESULTS
    )

    print(
        OUT_SUMMARY
    )

    print(
        OUT_DATASET
    )


if __name__ == "__main__":
    main()