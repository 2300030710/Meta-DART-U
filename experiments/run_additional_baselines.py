
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.dart_trainer import DartConfig, DartTrainer
from src.evaluation import evaluate_classification
from src.preprocessing import TabularPreprocessor

from experiments.meta_dart_u_online_lodo_TRAINONLY import (
    DATASETS,
    HORIZONS,
    SEEDS,
    load_config,
    load_dataset,
    make_split,
)


# ============================================================
# BASELINE SETTINGS
# ============================================================

RATE_VALUES = [0.00, 0.05, 0.10, 0.15, 0.20]
SKIP_VALUES = [0.00, 0.20, 0.30, 0.50, 0.70]

ALL_CONFIGS = [
    (float(rate), float(skip))
    for rate in RATE_VALUES
    for skip in SKIP_VALUES
]

RANDOM_SEARCH_BUDGET = 5
RANDOM_SEARCH_SEED = 42

FIXED_DEFAULT_RATE = 0.10
FIXED_DEFAULT_SKIP = 0.50

RANDOM_CANDIDATE_OUTPUT = Path(
    "results/random_search_5_candidate_results.csv"
)

RANDOM_FINAL_OUTPUT = Path(
    "results/random_search_5_results.csv"
)

FIXED_FINAL_OUTPUT = Path(
    "results/fixed_default_010_050_results.csv"
)

CHECKPOINT = Path(
    "results/additional_baselines_checkpoint.json"
)


# ============================================================
# SAFETY
# ============================================================

def make_unit_id(
    dataset: str,
    target_T: int,
    seed: int,
) -> str:
    return f"{dataset}__T{int(target_T)}__seed{int(seed)}"


def atomic_write_csv(
    rows: list[dict[str, Any]],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(path.suffix + ".tmp")

    pd.DataFrame(rows).to_csv(
        tmp,
        index=False,
    )

    tmp.replace(path)


def save_checkpoint(completed_units: set[str]) -> None:
    CHECKPOINT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tmp = CHECKPOINT.with_suffix(
        CHECKPOINT.suffix + ".tmp"
    )

    payload = {
        "completed_units": sorted(
            completed_units
        ),
        "random_search_budget": int(
            RANDOM_SEARCH_BUDGET
        ),
        "random_search_seed": int(
            RANDOM_SEARCH_SEED
        ),
        "fixed_default_rate": float(
            FIXED_DEFAULT_RATE
        ),
        "fixed_default_skip": float(
            FIXED_DEFAULT_SKIP
        ),
    }

    tmp.write_text(
        json.dumps(
            payload,
            indent=2,
        ),
        encoding="utf-8",
    )

    tmp.replace(CHECKPOINT)


def load_checkpoint() -> set[str]:
    if not CHECKPOINT.exists():
        return set()

    payload = json.loads(
        CHECKPOINT.read_text(
            encoding="utf-8"
        )
    )

    return set(
        payload.get(
            "completed_units",
            [],
        )
    )


# ============================================================
# EXACT DART TRAINING PATH
# ============================================================

def run_fixed_action(
    Xtr,
    ytr,
    Xv,
    yv,
    Xt,
    yt,
    config: dict[str, Any],
    seed: int,
    target_T: int,
    rate_drop: float,
    skip_drop: float,
):
    cfg = copy.deepcopy(config)

    dart_cfg = DartConfig(
        max_rounds=int(target_T),
        adapt_every=int(
            cfg["dart"]["adapt_every"]
        ),
        seed=int(seed),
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
                0.2,
            )
        ),
        skip_drop=float(skip_drop),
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

    trainer = DartTrainer(dart_cfg)

    booster = None

    start_time = time.perf_counter()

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
            float(rate_drop),
            int(np.max(ytr) + 1),
            rounds,
            skip_drop=float(skip_drop),
        )

    training_elapsed = (
        time.perf_counter() - start_time
    )

    validation_probability = trainer.predict(
        booster,
        Xv,
    )

    validation_metrics = evaluate_classification(
        yv,
        validation_probability,
    )

    test_probability = trainer.predict(
        booster,
        Xt,
    )

    test_metrics = evaluate_classification(
        yt,
        test_probability,
    )

    return {
        "validation_log_loss": float(
            validation_metrics["log_loss"]
        ),
        "training_seconds": float(
            training_elapsed
        ),
        "test_accuracy": float(
            test_metrics["accuracy"]
        ),
        "test_precision_weighted": float(
            test_metrics["precision_weighted"]
        ),
        "test_recall_weighted": float(
            test_metrics["recall_weighted"]
        ),
        "test_f1_weighted": float(
            test_metrics["f1_weighted"]
        ),
        "test_log_loss": float(
            test_metrics["log_loss"]
        ),
    }


# ============================================================
# DETERMINISTIC RANDOM SEARCH CONFIGURATION
# ============================================================

def sample_random_configs(
    unit_index: int,
) -> list[tuple[float, float]]:
    rng = np.random.default_rng(
        RANDOM_SEARCH_SEED + int(unit_index)
    )

    indices = rng.choice(
        len(ALL_CONFIGS),
        size=RANDOM_SEARCH_BUDGET,
        replace=False,
    )

    return [
        ALL_CONFIGS[int(i)]
        for i in indices
    ]


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print("ADDITIONAL BASELINES — RANDOM SEARCH-5 + FIXED DEFAULT")
    print("=" * 100)

    print(
        f"Datasets={len(DATASETS)}, "
        f"Horizons={HORIZONS}, "
        f"Seeds={SEEDS}"
    )

    print(
        f"Random Search budget="
        f"{RANDOM_SEARCH_BUDGET}"
    )

    print(
        f"Random Search seed="
        f"{RANDOM_SEARCH_SEED}"
    )

    print(
        f"Fixed Default=("
        f"{FIXED_DEFAULT_RATE:.2f}, "
        f"{FIXED_DEFAULT_SKIP:.2f})"
    )

    total_units = (
        len(DATASETS)
        * len(HORIZONS)
        * len(SEEDS)
    )

    print(
        f"Expected evaluation units="
        f"{total_units}"
    )

    print(
        f"Expected Random Search trajectories="
        f"{total_units * RANDOM_SEARCH_BUDGET}"
    )

    print(
        f"Expected Fixed Default trajectories="
        f"{total_units}"
    )

    # --------------------------------------------------------
    # Existing output safety
    # --------------------------------------------------------

    for path in [
        RANDOM_CANDIDATE_OUTPUT,
        RANDOM_FINAL_OUTPUT,
        FIXED_FINAL_OUTPUT,
    ]:
        if path.exists():
            print(
                f"\nExisting output detected: {path}"
            )
            print(
                "The script will resume from existing "
                "results rather than overwrite them."
            )

    cfg = load_config()

    random_candidate_rows = []

    if RANDOM_CANDIDATE_OUTPUT.exists():
        random_candidate_rows = (
            pd.read_csv(
                RANDOM_CANDIDATE_OUTPUT
            ).to_dict("records")
        )

    random_final_rows = []

    if RANDOM_FINAL_OUTPUT.exists():
        random_final_rows = (
            pd.read_csv(
                RANDOM_FINAL_OUTPUT
            ).to_dict("records")
        )

    fixed_final_rows = []

    if FIXED_FINAL_OUTPUT.exists():
        fixed_final_rows = (
            pd.read_csv(
                FIXED_FINAL_OUTPUT
            ).to_dict("records")
        )

    completed_units = load_checkpoint()

    # CSVs are authoritative for already completed units.
    random_completed = {
        str(row["unit_id"])
        for row in random_final_rows
        if "unit_id" in row
    }

    fixed_completed = {
        str(row["unit_id"])
        for row in fixed_final_rows
        if "unit_id" in row
    }

    completed_units = (
        random_completed
        & fixed_completed
    )

    unit_index = 0

    for dataset in DATASETS:

        X, y, expected_classes = load_dataset(
            dataset
        )

        print(
            f"\n[{dataset}] "
            f"X={X.shape}, "
            f"classes={expected_classes}"
        )

        for T in HORIZONS:

            for seed in SEEDS:

                unit_index += 1

                unit_id = make_unit_id(
                    dataset,
                    T,
                    seed,
                )

                if unit_id in completed_units:
                    print(
                        f"SKIP {unit_index}/{total_units}: "
                        f"{unit_id}"
                    )
                    continue

                print("\n" + "-" * 100)
                print(
                    f"UNIT {unit_index}/{total_units}: "
                    f"{unit_id}"
                )
                print("-" * 100)

                (
                    X_train,
                    X_val,
                    X_test,
                    y_train,
                    y_val,
                    y_test,
                ) = make_split(
                    X,
                    y,
                    seed,
                )

                # ------------------------------------------------
                # EXACT preprocessing path used by exhaustive.
                # ------------------------------------------------

                pre = TabularPreprocessor()

                Xtr = pre.fit_transform(
                    X_train
                )

                Xv = pre.transform(
                    X_val
                )

                Xt = pre.transform(
                    X_test
                )

                encoder = LabelEncoder()

                ytr = encoder.fit_transform(
                    np.asarray(y_train)
                )

                yv = encoder.transform(
                    np.asarray(y_val)
                )

                yt = encoder.transform(
                    np.asarray(y_test)
                )

                # =================================================
                # RANDOM SEARCH-5
                # =================================================

                sampled_configs = (
                    sample_random_configs(
                        unit_index
                    )
                )

                print(
                    "Random Search configurations:"
                )

                for rate, skip in sampled_configs:
                    print(
                        f"  ({rate:.2f}, {skip:.2f})"
                    )

                candidate_results = []

                random_start = time.perf_counter()

                for candidate_index, (
                    rate_drop,
                    skip_drop,
                ) in enumerate(
                    sampled_configs,
                    start=1,
                ):

                    print(
                        f"  Random candidate "
                        f"{candidate_index}/"
                        f"{RANDOM_SEARCH_BUDGET}: "
                        f"rate={rate_drop:.2f}, "
                        f"skip={skip_drop:.2f}"
                    )

                    result = run_fixed_action(
                        Xtr=Xtr,
                        ytr=ytr,
                        Xv=Xv,
                        yv=yv,
                        Xt=Xt,
                        yt=yt,
                        config=cfg,
                        seed=seed,
                        target_T=T,
                        rate_drop=rate_drop,
                        skip_drop=skip_drop,
                    )

                    row = {
                        "unit_id": unit_id,
                        "dataset": dataset,
                        "target_T": int(T),
                        "seed": int(seed),
                        "candidate_index": int(
                            candidate_index
                        ),
                        "rate_drop": float(
                            rate_drop
                        ),
                        "skip_drop": float(
                            skip_drop
                        ),
                        "validation_log_loss": float(
                            result[
                                "validation_log_loss"
                            ]
                        ),
                        "training_seconds": float(
                            result[
                                "training_seconds"
                            ]
                        ),
                        "test_accuracy": float(
                            result[
                                "test_accuracy"
                            ]
                        ),
                        "test_precision_weighted": float(
                            result[
                                "test_precision_weighted"
                            ]
                        ),
                        "test_recall_weighted": float(
                            result[
                                "test_recall_weighted"
                            ]
                        ),
                        "test_f1_weighted": float(
                            result[
                                "test_f1_weighted"
                            ]
                        ),
                        "test_log_loss": float(
                            result[
                                "test_log_loss"
                            ]
                        ),
                    }

                    candidate_results.append(
                        row
                    )

                random_elapsed = (
                    time.perf_counter()
                    - random_start
                )

                candidate_df = pd.DataFrame(
                    candidate_results
                )

                best_idx = candidate_df[
                    "validation_log_loss"
                ].idxmin()

                selected = candidate_df.loc[
                    best_idx
                ]

                random_final_rows.append(
                    {
                        "unit_id": unit_id,
                        "dataset": dataset,
                        "target_T": int(T),
                        "seed": int(seed),
                        "budget": int(
                            RANDOM_SEARCH_BUDGET
                        ),
                        "random_search_seed": int(
                            RANDOM_SEARCH_SEED
                        ),
                        "selected_rate": float(
                            selected[
                                "rate_drop"
                            ]
                        ),
                        "selected_skip": float(
                            selected[
                                "skip_drop"
                            ]
                        ),
                        "selected_validation_log_loss": float(
                            selected[
                                "validation_log_loss"
                            ]
                        ),
                        "selected_test_accuracy": float(
                            selected[
                                "test_accuracy"
                            ]
                        ),
                        "selected_test_precision_weighted": float(
                            selected[
                                "test_precision_weighted"
                            ]
                        ),
                        "selected_test_recall_weighted": float(
                            selected[
                                "test_recall_weighted"
                            ]
                        ),
                        "selected_test_f1_weighted": float(
                            selected[
                                "test_f1_weighted"
                            ]
                        ),
                        "selected_test_log_loss": float(
                            selected[
                                "test_log_loss"
                            ]
                        ),
                        "search_elapsed_seconds": float(
                            random_elapsed
                        ),
                        "total_training_seconds": float(
                            candidate_df[
                                "training_seconds"
                            ].sum()
                        ),
                    }
                )

                random_candidate_rows.extend(
                    candidate_results
                )

                # =================================================
                # FIXED DEFAULT
                # =================================================

                print(
                    "  Fixed Default: "
                    f"rate={FIXED_DEFAULT_RATE:.2f}, "
                    f"skip={FIXED_DEFAULT_SKIP:.2f}"
                )

                fixed_start = time.perf_counter()

                fixed_result = run_fixed_action(
                    Xtr=Xtr,
                    ytr=ytr,
                    Xv=Xv,
                    yv=yv,
                    Xt=Xt,
                    yt=yt,
                    config=cfg,
                    seed=seed,
                    target_T=T,
                    rate_drop=FIXED_DEFAULT_RATE,
                    skip_drop=FIXED_DEFAULT_SKIP,
                )

                fixed_elapsed = (
                    time.perf_counter()
                    - fixed_start
                )

                fixed_final_rows.append(
                    {
                        "unit_id": unit_id,
                        "dataset": dataset,
                        "target_T": int(T),
                        "seed": int(seed),
                        "rate_drop": float(
                            FIXED_DEFAULT_RATE
                        ),
                        "skip_drop": float(
                            FIXED_DEFAULT_SKIP
                        ),
                        "validation_log_loss": float(
                            fixed_result[
                                "validation_log_loss"
                            ]
                        ),
                        "test_accuracy": float(
                            fixed_result[
                                "test_accuracy"
                            ]
                        ),
                        "test_precision_weighted": float(
                            fixed_result[
                                "test_precision_weighted"
                            ]
                        ),
                        "test_recall_weighted": float(
                            fixed_result[
                                "test_recall_weighted"
                            ]
                        ),
                        "test_f1_weighted": float(
                            fixed_result[
                                "test_f1_weighted"
                            ]
                        ),
                        "test_log_loss": float(
                            fixed_result[
                                "test_log_loss"
                            ]
                        ),
                        "elapsed_seconds": float(
                            fixed_elapsed
                        ),
                        "training_seconds": float(
                            fixed_result[
                                "training_seconds"
                            ]
                        ),
                    }
                )

                # ------------------------------------------------
                # Atomic persistence after every unit.
                # ------------------------------------------------

                atomic_write_csv(
                    random_candidate_rows,
                    RANDOM_CANDIDATE_OUTPUT,
                )

                atomic_write_csv(
                    random_final_rows,
                    RANDOM_FINAL_OUTPUT,
                )

                atomic_write_csv(
                    fixed_final_rows,
                    FIXED_FINAL_OUTPUT,
                )

                completed_units.add(
                    unit_id
                )

                save_checkpoint(
                    completed_units
                )

                print(
                    f"  RANDOM SELECTED: "
                    f"rate={selected['rate_drop']:.2f}, "
                    f"skip={selected['skip_drop']:.2f}, "
                    f"val_log_loss="
                    f"{selected['validation_log_loss']:.6f}, "
                    f"test_accuracy="
                    f"{selected['test_accuracy']:.6f}, "
                    f"test_log_loss="
                    f"{selected['test_log_loss']:.6f}"
                )

                print(
                    f"  FIXED DEFAULT: "
                    f"accuracy="
                    f"{fixed_result['test_accuracy']:.6f}, "
                    f"log_loss="
                    f"{fixed_result['test_log_loss']:.6f}"
                )

    print("\n" + "=" * 100)
    print("BASELINE EXPERIMENT COMPLETE")
    print("=" * 100)

    print(
        f"Random candidate results: "
        f"{RANDOM_CANDIDATE_OUTPUT}"
    )

    print(
        f"Random Search results: "
        f"{RANDOM_FINAL_OUTPUT}"
    )

    print(
        f"Fixed Default results: "
        f"{FIXED_FINAL_OUTPUT}"
    )

    print(
        f"Checkpoint: "
        f"{CHECKPOINT}"
    )


if __name__ == "__main__":
    main()
