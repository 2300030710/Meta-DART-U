from __future__ import annotations

import copy
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

# ---------------------------------------------------------------------
# Ensure project root is importable BEFORE importing src.*
# ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------
from src.dataset_analyzer import DatasetAnalyzer
from src.policy_generator import InitialPolicyGenerator
from src.policy_manager import PolicyManager
from src.contextual_bandit import ContextualBandit
from src.reward import RewardFunction, RewardConfig
from src.rate_policy_evaluator import RatePolicyEvaluatorConfig
from src.dart_trainer import DartTrainer, DartConfig
from src.training_monitor import TrainingStateMonitor
from src.preprocessing import TabularPreprocessor
from src.evaluation import evaluate_classification


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
META_TRAINONLY_PATH = (
    ROOT
    / "results"
    / "dataset_meta_features_trainonly.csv"
)


# ---------------------------------------------------------------------
# EXACT FEATURE DEFINITION USED BY FROZEN META-DART-U
# ---------------------------------------------------------------------
ACTION_FEATURES = [
    "target_T",
    "rate_drop",
    "skip_drop",
]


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


# ---------------------------------------------------------------------
# EXACT 25-ACTION GRID USED BY META-DART-U
# ---------------------------------------------------------------------
RATE_VALUES = [
    0.00,
    0.05,
    0.10,
    0.15,
    0.20,
]

SKIP_VALUES = [
    0.00,
    0.20,
    0.30,
    0.50,
    0.70,
]


# ---------------------------------------------------------------------
# ALL HORIZONS PRESENT IN THE REWARD SURFACE
# ---------------------------------------------------------------------
TARGET_T_VALUES = [
    60,
    100,
    200,
    300,
]


# ---------------------------------------------------------------------
# LOAD REWARD SURFACE + META FEATURES
# ---------------------------------------------------------------------
def load_meta_training_surface() -> pd.DataFrame:
    print("[1] Loading Meta-DART-U 15-dataset reward surface...")

    reward_path = (
        ROOT
        / "results"
        / "meta_dart_u_15_reward_surface_aggregated.csv"
    )

    states_path = (
        ROOT
        / "results"
        / "meta_dart_u_15_reward_surface_states.csv"
    )

    if not reward_path.exists():
        raise FileNotFoundError(f"Missing file: {reward_path}")

    if not states_path.exists():
        raise FileNotFoundError(f"Missing file: {states_path}")

    if not META_TRAINONLY_PATH.exists():
        raise FileNotFoundError(
            f"Missing file: {META_TRAINONLY_PATH}"
        )

    reward = pd.read_csv(reward_path)
    states = pd.read_csv(states_path)

    reward_cols = [
        "dataset",
        "seed",
        "checkpoint",
        "target_T",
        "rate_drop",
        "skip_drop",
        "mean_R",
    ]

    state_cols = [
        "dataset",
        "seed",
        "checkpoint",
        "state_id",
        "maturity_fraction",
        "cp_loss",
    ]

    for column in reward_cols:
        if column not in reward.columns:
            raise ValueError(
                f"Missing column '{column}' in {reward_path}"
            )

    for column in state_cols:
        if column not in states.columns:
            raise ValueError(
                f"Missing column '{column}' in {states_path}"
            )

    if states.duplicated(
        ["dataset", "seed", "checkpoint"]
    ).any():
        raise ValueError(
            "Duplicate dataset+seed+checkpoint rows detected "
            "in the 15-dataset state table."
        )

    df = reward[reward_cols].merge(
        states[state_cols],
        on=["dataset", "seed", "checkpoint"],
        how="left",
        validate="many_to_one",
    )

    if df["state_id"].isna().any():
        raise ValueError(
            "Missing state_id values after reward/state merge."
        )

    meta = pd.read_csv(META_TRAINONLY_PATH)

    required_meta = [
        "dataset",
        "seed",
        *META_UNSUPERVISED,
    ]

    missing_meta = [
        column
        for column in required_meta
        if column not in meta.columns
    ]

    if missing_meta:
        raise ValueError(
            "Missing Meta-DART-U meta-feature columns: "
            f"{missing_meta}"
        )

    if meta.duplicated(["dataset", "seed"]).any():
        raise ValueError(
            "Meta-feature table contains duplicate "
            "dataset+seed rows."
        )

    df = df.merge(
        meta[required_meta],
        on=["dataset", "seed"],
        how="left",
        validate="many_to_one",
    )

    if df[META_UNSUPERVISED].isna().any().any():
        raise ValueError(
            "Missing unsupervised meta-features after merge."
        )

    observed_rates = sorted(
        float(x)
        for x in df["rate_drop"].unique()
    )

    observed_skips = sorted(
        float(x)
        for x in df["skip_drop"].unique()
    )

    expected_rates = sorted(RATE_VALUES)
    expected_skips = sorted(SKIP_VALUES)

    if not np.allclose(
        observed_rates,
        expected_rates,
        atol=1e-12,
    ):
        raise ValueError(
            "Reward surface rate grid does not match "
            f"expected values.\nObserved: {observed_rates}\n"
            f"Expected: {expected_rates}"
        )

    if not np.allclose(
        observed_skips,
        expected_skips,
        atol=1e-12,
    ):
        raise ValueError(
            "Reward surface skip grid does not match "
            f"expected values.\nObserved: {observed_skips}\n"
            f"Expected: {expected_skips}"
        )

    print(f"    Reward rows       : {len(df)}")
    print(f"    States            : {df['state_id'].nunique()}")
    print(f"    Datasets          : {df['dataset'].nunique()}")
    print(f"    Horizons          : {sorted(df['target_T'].unique())}")

    return df

# ---------------------------------------------------------------------
# TRAIN FROZEN META-DART-U REWARD MODEL
# ---------------------------------------------------------------------
def build_meta_model(
    train_df: pd.DataFrame,
):
    feature_columns = [
        *ACTION_FEATURES,
        *META_UNSUPERVISED,
    ]

    model = HistGradientBoostingRegressor(
        max_iter=30,
        max_depth=5,
        random_state=42,
    )

    X_train = train_df[
        feature_columns
    ].copy()

    y_train = (
        train_df["mean_R"]
        .astype(float)
        .copy()
    )

    model.fit(
        X_train,
        y_train,
    )

    return model, feature_columns


# ---------------------------------------------------------------------
# SELECT INITIAL META-DART-U ACTION
# ---------------------------------------------------------------------
def select_initial_action(
    model,
    feature_columns,
    heldout_dataset: str,
    meta_df: pd.DataFrame,
    target_T: int,
    evaluation_seed: int,
):
    row = meta_df.loc[
        (meta_df["dataset"] == heldout_dataset)
        & (meta_df["seed"] == evaluation_seed)
    ].copy()

    if len(row) != 1:
        raise ValueError(
            f"Expected exactly one train-only meta-feature row "
            f"for '{heldout_dataset}' seed={evaluation_seed}, "
            f"found {len(row)}."
        )

    row = row.iloc[0]

    # Exact 25-action grid.
    candidates = pd.DataFrame(
        [
            {
                "target_T": int(target_T),
                "rate_drop": float(rate),
                "skip_drop": float(skip),
            }
            for rate in RATE_VALUES
            for skip in SKIP_VALUES
        ]
    )

    # Add the exact 13 unsupervised meta-features.
    for feature in META_UNSUPERVISED:
        candidates[feature] = float(
            row[feature]
        )

    # Exact training feature order:
    # target_T, rate_drop, skip_drop,
    # followed by 13 unsupervised meta-features.
    X_candidate = candidates[
        feature_columns
    ].copy()

    predictions = model.predict(
        X_candidate
    )

    predictions = np.asarray(
        predictions,
        dtype=float,
    )

    if len(predictions) != len(candidates):
        raise RuntimeError(
            "Prediction count does not match "
            "25-action candidate grid."
        )

    candidates[
        "predicted_reward"
    ] = predictions

    best_position = int(
        np.argmax(predictions)
    )

    selected = candidates.iloc[
        best_position
    ]

    return {
        "target_T": int(target_T),
        "rate_drop": float(
            selected["rate_drop"]
        ),
        "skip_drop": float(
            selected["skip_drop"]
        ),
        "predicted_reward": float(
            selected["predicted_reward"]
        ),
        "all_predictions": candidates,
    }


# ---------------------------------------------------------------------
# OPTIONAL ONLINE EXECUTION FUNCTION
#
# This is NOT called by the current 32-decision pilot.
# It is preserved here for the next controlled experiment.
# ---------------------------------------------------------------------
def run_online(
    X_train,
    y_train,
    X_validation,
    y_validation,
    X_test,
    y_test,
    config: dict[str, Any],
    seed: int,
    initial_rate: float,
    initial_skip: float,
):
    """
    Run DART using:

        Meta-DART-U initial rate/skip prior
                    +
        existing online PolicyManager rate adaptation

    skip_drop is fixed to the Meta-DART-U-selected value.
    rate_drop is allowed to adapt online.
    """

    cfg = copy.deepcopy(config)

    # Meta-DART-U controls the initial skip_drop
    # for this controlled extension.
    cfg["dart"]["skip_drop"] = float(
        initial_skip
    )

    # --------------------------------------------------------------
    # Dataset profile
    # --------------------------------------------------------------
    analyzer = DatasetAnalyzer(
        cfg
    )

    profile = analyzer.analyze(
        X_train,
        y_train,
    )

    # --------------------------------------------------------------
    # Preprocessing
    # --------------------------------------------------------------
    pre = TabularPreprocessor()

    Xtr = pre.fit_transform(
        X_train
    )

    Xv = pre.transform(
        X_validation
    )

    Xt = pre.transform(
        X_test
    )

    from sklearn.preprocessing import LabelEncoder

    encoder = LabelEncoder()

    ytr = encoder.fit_transform(
        np.asarray(y_train)
    )

    yv = encoder.transform(
        np.asarray(y_validation)
    )

    yt = encoder.transform(
        np.asarray(y_test)
    )

    # --------------------------------------------------------------
    # DART configuration
    # --------------------------------------------------------------
    dart_cfg = DartConfig(
        max_rounds=int(
            cfg["dart"]["max_rounds"]
        ),
        adapt_every=int(
            cfg["dart"]["adapt_every"]
        ),
        seed=seed,
        n_jobs=1,
        min_rate_drop=float(
            cfg["dart"].get(
                "min_rate_drop",
                0.0,
            )
        ),
        max_rate_drop=float(
            cfg["dart"].get(
                "max_rate_drop",
                1.0,
            )
        ),
        skip_drop=float(
            initial_skip
        ),
        one_drop=int(
            cfg["dart"].get(
                "one_drop",
                0,
            )
        ),
        normalize_type=str(
            cfg["dart"].get(
                "normalize_type",
                "tree",
            )
        ),
        sample_type=str(
            cfg["dart"].get(
                "sample_type",
                "uniform",
            )
        ),
    )

    trainer = DartTrainer(
        dart_cfg
    )

    monitor = TrainingStateMonitor(
        average=cfg["context"].get(
            "f1_average",
            "weighted",
        )
    )

    # --------------------------------------------------------------
    # Contextual bandit
    # --------------------------------------------------------------
    bandit = ContextualBandit(
        context_size=int(
            cfg["bandit"]["context_size"]
        ),
        epsilon=float(
            cfg["bandit"].get(
                "epsilon",
                0.05,
            )
        ),
        alpha=float(
            cfg["bandit"].get(
                "alpha",
                0.75,
            )
        ),
        ridge=float(
            cfg["bandit"].get(
                "ridge",
                1.0,
            )
        ),
        reward_clip=float(
            cfg["bandit"].get(
                "reward_clip",
                2.0,
            )
        ),
        epsilon_decay=float(
            cfg["bandit"].get(
                "epsilon_decay",
                0.97,
            )
        ),
        min_epsilon=float(
            cfg["bandit"].get(
                "min_epsilon",
                0.02,
            )
        ),
        warmup=bool(
            cfg["bandit"].get(
                "warmup",
                True,
            )
        ),
        seed=seed,
    )

    reward = RewardFunction(
        RewardConfig(
            **cfg["reward"]
        )
    )

    # --------------------------------------------------------------
    # Existing heuristic generator
    #
    # Used ONLY for risk/confidence configuration.
    # Meta-DART-U still supplies the actual initial rate.
    # --------------------------------------------------------------
    generated = InitialPolicyGenerator(
        cfg
    ).generate(profile)

    generated = replace(
        generated,
        rate_drop=float(
            initial_rate
        ),
    )

    # --------------------------------------------------------------
    # Existing online PolicyManager
    # --------------------------------------------------------------
    heuristic_cfg = cfg.get(
        "heuristic",
        {},
    )

    manager = PolicyManager(
        bandit,
        reward,
        step_size=float(
            cfg["dart"]["step_size"]
        ),
        min_rate_drop=float(
            cfg["dart"]["min_rate_drop"]
        ),
        max_rate_drop=float(
            cfg["dart"]["max_rate_drop"]
        ),
        max_rounds=dart_cfg.max_rounds,
        window_size=int(
            cfg["dart"].get(
                "window_size",
                2,
            )
        ),
        context_dim=int(
            cfg["context"]["context_dim"]
        ),
        max_loss=float(
            cfg["context"].get(
                "max_loss",
                5.0,
            )
        ),
        min_hold_steps=int(
            heuristic_cfg.get(
                "min_hold_steps",
                1,
            )
        ),
        weak_reward_threshold=float(
            heuristic_cfg.get(
                "weak_reward_threshold",
                0.01,
            )
        ),
        strong_reward_threshold=float(
            heuristic_cfg.get(
                "strong_reward_threshold",
                0.04,
            )
        ),
        dataset_confidence=float(
            generated.confidence
        ),
        confidence_floor=float(
            heuristic_cfg.get(
                "confidence_floor",
                0.35,
            )
        ),
        low_confidence_hold=bool(
            heuristic_cfg.get(
                "low_confidence_hold",
                True,
            )
        ),
        conservative_trend_guard=bool(
            heuristic_cfg.get(
                "conservative_trend_guard",
                True,
            )
        ),
        negative_reward_to_change=float(
            heuristic_cfg.get(
                "negative_reward_to_change",
                0.005,
            )
        ),
        probe_unseen_neighbors=bool(
            heuristic_cfg.get(
                "probe_unseen_neighbors",
                True,
            )
        ),
        dataset_risk_score=float(
            generated.score
        ),
        low_risk_threshold=float(
            heuristic_cfg.get(
                "low_risk_threshold",
                0.34,
            )
        ),
        low_risk_change_margin=float(
            heuristic_cfg.get(
                "low_risk_change_margin",
                0.07,
            )
        ),
        low_risk_probe_budget=int(
            heuristic_cfg.get(
                "low_risk_probe_budget",
                1,
            )
        ),
        evaluator_config=RatePolicyEvaluatorConfig(
            **heuristic_cfg.get(
                "rate_evaluator",
                {},
            )
        ),
        balanced_probing=bool(
            heuristic_cfg.get(
                "balanced_probing",
                True,
            )
        ),
        exploration_decisions=int(
            heuristic_cfg.get(
                "exploration_decisions",
                6,
            )
        ),
        probe_expansion_threshold=float(
            heuristic_cfg.get(
                "probe_expansion_threshold",
                0.03,
            )
        ),
        anchor_rate_drop=float(
            initial_rate
        ),
        anchor_protection_enabled=bool(
            heuristic_cfg.get(
                "anchor_protection_enabled",
                True,
            )
        ),
        small_dataset_anchor_protection=bool(
            heuristic_cfg.get(
                "small_dataset_anchor_protection",
                True,
            )
        ),
        small_dataset_anchor_until=int(
            heuristic_cfg.get(
                "small_dataset_anchor_until",
                150,
            )
        ),
        anchor_escape_reward_threshold=float(
            heuristic_cfg.get(
                "anchor_escape_reward_threshold",
                0.04,
            )
        ),
        anchor_escape_consecutive_windows=int(
            heuristic_cfg.get(
                "anchor_escape_consecutive_windows",
                2,
            )
        ),
    )

    manager.configure_anchor_protection(
        n_samples=profile.n_samples,
        anchor_rate_drop=float(
            initial_rate
        ),
    )

    # --------------------------------------------------------------
    # Online DART loop
    # --------------------------------------------------------------
    booster = None

    rate_drop = float(
        initial_rate
    )

    logs = []

    for start in range(
        0,
        dart_cfg.max_rounds,
        dart_cfg.adapt_every,
    ):
        rounds = trainer.next_chunk_size(
            start
        )

        booster = trainer.train_chunk(
            booster,
            Xtr,
            ytr,
            rate_drop,
            profile.n_classes,
            rounds,
        )

        current_round = (
            start + rounds
        )

        state = monitor.measure(
            current_round,
            rate_drop,
            ytr,
            trainer.predict(
                booster,
                Xtr,
            ),
            yv,
            trainer.predict(
                booster,
                Xv,
            ),
        )

        # Final interval: evaluate but do not
        # select another action.
        if (
            current_round
            >= dart_cfg.max_rounds
        ):
            finalized = manager.finalize(
                state
            )

            if finalized is not None:
                final_reward, final_action, _ = finalized

                logs.append(
                    {
                        "round": int(
                            state.boosting_round
                        ),
                        "rate_used": float(
                            rate_drop
                        ),
                        "next_rate": float(
                            rate_drop
                        ),
                        "reward": float(
                            final_reward
                        ),
                        "validation_loss": float(
                            state.validation_loss
                        ),
                        "final_action_id": int(
                            final_action
                        ),
                    }
                )

            break

        # Existing online policy decision.
        decision = manager.decide(
            state
        )

        logs.append(
            {
                "round": int(
                    state.boosting_round
                ),
                "rate_used": float(
                    rate_drop
                ),
                "next_rate": float(
                    decision.new_rate_drop
                ),
                "reward": (
                    float(decision.reward)
                    if decision.reward is not None
                    else np.nan
                ),
                "validation_loss": float(
                    state.validation_loss
                ),
                "policy_changed": bool(
                    decision.new_rate_drop
                    != rate_drop
                ),
            }
        )

        rate_drop = float(
            decision.new_rate_drop
        )

    # --------------------------------------------------------------
    # Final test performance
    # --------------------------------------------------------------
    predictions = trainer.predict(
        booster,
        Xt,
    )

    metrics = evaluate_classification(
        yt,
        predictions,
    )

    reward_values = [
        float(row["reward"])
        for row in logs
        if np.isfinite(
            row["reward"]
        )
    ]

    total_reward = float(
        np.sum(reward_values)
    ) if reward_values else 0.0

    return {
        "metrics": metrics,
        "initial_rate": float(
            initial_rate
        ),
        "initial_skip": float(
            initial_skip
        ),
        "final_rate": float(
            rate_drop
        ),
        "policy_changes": int(
            manager.change_count
        ),
        "reward_updates": int(
            manager.reward_update_count
        ),
        "total_reward": total_reward,
        "logs": logs,
    }


# ---------------------------------------------------------------------
# MAIN PILOT
#
# IMPORTANT:
# This stage ONLY verifies the Meta-DART-U initial prior.
# It does NOT yet launch the expensive online DART experiment.
# ---------------------------------------------------------------------
def main():

    print(
        "=" * 80
    )
    print(
        "META-DART-U + ONLINE INITIAL-PRIOR PILOT"
    )
    print(
        "=" * 80
    )

    surface = load_meta_training_surface()

    meta = pd.read_csv(
        META_TRAINONLY_PATH
    )

    datasets = sorted(
        surface["dataset"].unique()
    )

    # Verify that all expected horizons exist.
    observed_horizons = sorted(
        int(x)
        for x in surface["target_T"].unique()
    )

    missing_horizons = [
        T
        for T in TARGET_T_VALUES
        if T not in observed_horizons
    ]

    if missing_horizons:
        raise ValueError(
            "Expected horizons are missing from "
            f"the reward surface: {missing_horizons}"
        )

    print(
        "\nDatasets:"
    )

    for dataset in datasets:
        print(
            f"  - {dataset}"
        )

    print(
        "\nTarget horizons:"
    )

    results = []

    for target_T in TARGET_T_VALUES:

        print(
            "\n"
            + "=" * 80
        )
        print(
            f"TARGET HORIZON = {target_T}"
        )
        print(
            "=" * 80
        )

        for heldout in datasets:

            print(
                "\n"
                + "-" * 80
            )
            print(
                f"Held-out dataset: {heldout}"
            )
            print(
                "-" * 80
            )

            train_surface = surface.loc[
                surface["dataset"] != heldout
            ].copy()

            if train_surface.empty:
                raise RuntimeError(
                    "LODO training surface is empty."
                )

            model, feature_columns = build_meta_model(
                train_surface
            )

            for evaluation_seed in [42, 101, 2024]:

                selection = select_initial_action(
                    model,
                    feature_columns,
                    heldout,
                    meta,
                    target_T,
                    evaluation_seed,
                )

                selected_rate = float(
                    selection["rate_drop"]
                )

                selected_skip = float(
                    selection["skip_drop"]
                )

                predicted_reward = float(
                    selection["predicted_reward"]
                )

                print(
                    f"  seed={evaluation_seed} | "
                    f"rate={selected_rate:.2f} | "
                    f"skip={selected_skip:.2f} | "
                    f"pred_R={predicted_reward:.6f}"
                )

                results.append(
                    {
                        "evaluation": "LODO",
                        "held_out_dataset": heldout,
                        "target_T": int(target_T),
                        "seed": int(evaluation_seed),
                        "initial_rate": selected_rate,
                        "initial_skip": selected_skip,
                        "predicted_reward": predicted_reward,
                    }
                )

    # --------------------------------------------------------------
    # Save all 96 train-only decisions
    # --------------------------------------------------------------
    out = pd.DataFrame(
        results
    )

    output_path = (
        ROOT
        / "results"
        / "meta_dart_u_initial_policy_trainonly_pilot.csv"
    )

    out.to_csv(
        output_path,
        index=False,
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "PILOT COMPLETE"
    )

    print(
        "=" * 80
    )

    print(
        f"Saved results to:\n"
        f"{output_path}"
    )

    print(
        f"\nTotal decisions: "
        f"{len(out)}"
    )

    print(
        "\nInitial-policy decisions:"
    )

    print(
        out.to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()

