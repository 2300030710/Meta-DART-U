
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Any
import copy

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
# Paths / protocol
# ============================================================

PROJECT_ROOT = Path(
    "/content/drive/MyDrive/MetaDARTU_RewardSurface_CP1/clean_project"
)
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_CANDIDATE_CSV = (
    RESULTS_DIR / "random_search_5_v2_candidate_validation_results.csv"
)
RANDOM_RESULT_CSV = (
    RESULTS_DIR / "random_search_5_v2_results.csv"
)
FIXED_RESULT_CSV = (
    RESULTS_DIR / "fixed_default_010_050_v2_results.csv"
)
CHECKPOINT_JSON = (
    RESULTS_DIR / "additional_baselines_v2_checkpoint.json"
)

RANDOM_SEARCH_BUDGET = 5
RANDOM_SEARCH_SEED = 42

RATE_VALUES = [0.00, 0.05, 0.10, 0.15, 0.20]
SKIP_VALUES = [0.00, 0.20, 0.30, 0.50, 0.70]

ALL_CONFIGS = [
    (rate_drop, skip_drop)
    for rate_drop in RATE_VALUES
    for skip_drop in SKIP_VALUES
]

FIXED_RATE = 0.10
FIXED_SKIP = 0.50

DATASETS_ORDER = list(DATASETS)
HORIZONS_ORDER = list(HORIZONS)
SEEDS_ORDER = list(SEEDS)


# ============================================================
# Utility functions
# ============================================================

def unit_key(dataset: str, target_T: int, seed: int) -> str:
    return f"{dataset}|T={target_T}|seed={seed}"


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def atomic_json_write(
    path: Path,
    payload: dict[str, Any],
) -> None:
    ensure_parent(path)

    tmp = path.with_suffix(path.suffix + ".tmp")

    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    os.replace(tmp, path)


def load_checkpoint() -> dict[str, Any]:

    if not CHECKPOINT_JSON.exists():
        return {
            "version": 2,
            "random_completed_units": [],
            "fixed_completed_units": [],
        }

    with CHECKPOINT_JSON.open(
        "r",
        encoding="utf-8",
    ) as f:
        state = json.load(f)

    if state.get("version") != 2:
        raise RuntimeError(
            "Checkpoint version mismatch: "
            f"expected 2, got {state.get('version')}"
        )

    return state


def append_csv_row(
    path: Path,
    row: dict[str, Any],
    fieldnames: list[str],
) -> None:

    ensure_parent(path)

    exists = path.exists()

    with path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        if not exists:
            writer.writeheader()

        writer.writerow(row)


def make_rng(
    unit_index: int,
) -> np.random.Generator:

    return np.random.default_rng(
        RANDOM_SEARCH_SEED + unit_index
    )


def sample_random_configs(
    unit_index: int,
) -> list[tuple[float, float]]:

    rng = make_rng(unit_index)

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
# Exact DART configuration used by exhaustive experiment
# ============================================================

def make_trainer(
    cfg: dict[str, Any],
    target_T: int,
    seed: int,
    rate_drop: float,
    skip_drop: float,
) -> DartTrainer:

    dart_cfg = DartConfig(
        max_rounds=target_T,
        adapt_every=cfg["dart"]["adapt_every"],
        seed=seed,
        n_jobs=1,
        skip_drop=skip_drop,
        min_rate_drop=cfg["dart"].get(
            "min_rate_drop",
            0.0,
        ),
        max_rate_drop=cfg["dart"].get(
            "max_rate_drop",
            0.2,
        ),
        one_drop=cfg["dart"].get(
            "one_drop",
            0,
        ),
        normalize_type=cfg["dart"].get(
            "normalize_type",
            "tree",
        ),
        sample_type=cfg["dart"].get(
            "sample_type",
            "uniform",
        ),
    )

    return DartTrainer(dart_cfg)


# ============================================================
# Candidate training
#
# IMPORTANT:
# This function performs validation ONLY.
# It does NOT access X_test or y_test.
#
# The trained trainer/booster objects are returned separately
# from the CSV-safe candidate record.
# ============================================================

def train_candidate_validation_only(
    cfg,
    X_train,
    y_train,
    X_val,
    y_val,
    target_T,
    seed,
    rate_drop,
    skip_drop,
    n_classes,
):
    """
    Train exactly one fixed DART configuration on the training partition,
    evaluate validation loss, and retain the trained booster.

    The training procedure intentionally matches the validated exhaustive
    experiment: DART is trained in continuing chunks, with dropout
    parameters supplied to train_chunk() at each chunk.
    """
    cfg = copy.deepcopy(cfg)

    dart_cfg = DartConfig(
        max_rounds=int(target_T),
        adapt_every=int(cfg["dart"]["adapt_every"]),
        seed=int(seed),
        n_jobs=1,
        min_rate_drop=float(
            cfg["dart"].get("min_rate_drop", 0.0)
        ),
        max_rate_drop=float(
            cfg["dart"].get("max_rate_drop", 0.2)
        ),
        skip_drop=float(skip_drop),
        one_drop=int(
            cfg["dart"].get("one_drop", 0)
        ),
        normalize_type=str(
            cfg["dart"].get("normalize_type", "tree")
        ),
        sample_type=str(
            cfg["dart"].get("sample_type", "uniform")
        ),
    )

    trainer = DartTrainer(dart_cfg)

    booster = None

    training_start = time.perf_counter()

    for start in range(
        0,
        dart_cfg.max_rounds,
        dart_cfg.adapt_every,
    ):
        rounds = trainer.next_chunk_size(start)

        booster = trainer.train_chunk(
            booster,
            X_train,
            y_train,
            float(rate_drop),
            int(n_classes),
            rounds,
            skip_drop=float(skip_drop),
        )

    training_elapsed = time.perf_counter() - training_start

    validation_probability = trainer.predict(
        booster,
        X_val,
    )

    validation_metrics = evaluate_classification(
        y_val,
        validation_probability,
    )

    validation_log_loss = float(
        validation_metrics["log_loss"]
    )

    return {
        "validation_log_loss": float(
            validation_log_loss
        ),
        "training_seconds": float(
            training_elapsed
        ),
        "trainer": trainer,
        "booster": booster,
    }


def evaluate_selected_candidate(
    trainer,
    booster,
    X_test,
    y_test,
) -> dict[str, float]:

    test_proba = trainer.predict(
        booster,
        X_test,
    )

    metrics = evaluate_classification(
        y_test,
        test_proba,
    )

    return {
        "test_accuracy": float(
            metrics["accuracy"]
        ),
        "test_precision_weighted": float(
            metrics["precision_weighted"]
        ),
        "test_recall_weighted": float(
            metrics["recall_weighted"]
        ),
        "test_f1_weighted": float(
            metrics["f1_weighted"]
        ),
        "test_log_loss": float(
            metrics["log_loss"]
        ),
    }


# ============================================================
# Preprocessing
# ============================================================

def prepare_unit(
    cfg: dict[str, Any],
    dataset: str,
    target_T: int,
    seed: int,
):

    X, y, expected_classes = load_dataset(dataset)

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
        seed=seed,
    )

    preprocessor = TabularPreprocessor()

    X_train = preprocessor.fit_transform(
        X_train
    )

    X_val = preprocessor.transform(
        X_val
    )

    X_test = preprocessor.transform(
        X_test
    )

    label_encoder = LabelEncoder()

    y_train = label_encoder.fit_transform(
        y_train
    )

    y_val = label_encoder.transform(
        y_val
    )

    y_test = label_encoder.transform(
        y_test
    )

    return (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        int(expected_classes),
    )


# ============================================================
# Random Search 5
# ============================================================

RANDOM_CANDIDATE_FIELDS = [
    "dataset",
    "target_T",
    "seed",
    "candidate_index",
    "rate_drop",
    "skip_drop",
    "validation_log_loss",
    "training_seconds",
]

RANDOM_RESULT_FIELDS = [
    "dataset",
    "target_T",
    "seed",
    "budget",
    "random_search_seed",
    "selected_candidate_index",
    "selected_rate",
    "selected_skip",
    "selected_validation_log_loss",
    "test_accuracy",
    "test_precision_weighted",
    "test_recall_weighted",
    "test_f1_weighted",
    "test_log_loss",
    "search_elapsed_seconds",
    "total_training_seconds",
]


def run_random_unit(
    cfg: dict[str, Any],
    dataset: str,
    target_T: int,
    seed: int,
    unit_index: int,
):

    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        expected_classes,
    ) = prepare_unit(
        cfg,
        dataset,
        target_T,
        seed,
    )

    sampled_configs = sample_random_configs(
        unit_index
    )

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # candidate_records:
    #     CSV-safe information only.
    #
    # trained_candidates:
    #     actual trained trainer/booster objects.
    #
    # The selected candidate is linked by candidate_index.
    # --------------------------------------------------------

    candidate_records = []
    trained_candidates = []

    search_start = time.perf_counter()

    total_training_seconds = 0.0

    for candidate_index, (
        rate_drop,
        skip_drop,
    ) in enumerate(sampled_configs):

        result = train_candidate_validation_only(
            cfg=cfg,
            target_T=target_T,
            seed=seed,
            rate_drop=rate_drop,
            skip_drop=skip_drop,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            n_classes=expected_classes,
        )

        total_training_seconds += (
            result["training_seconds"]
        )

        candidate_records.append(
            {
                "dataset": dataset,
                "target_T": target_T,
                "seed": seed,
                "candidate_index": candidate_index,
                "rate_drop": rate_drop,
                "skip_drop": skip_drop,
                "validation_log_loss": (
                    result["validation_log_loss"]
                ),
                "training_seconds": (
                    result["training_seconds"]
                ),
            }
        )

        trained_candidates.append(
            {
                "candidate_index": candidate_index,
                "rate_drop": rate_drop,
                "skip_drop": skip_drop,
                "trainer": result["trainer"],
                "booster": result["booster"],
            }
        )

    # --------------------------------------------------------
    # Select ONLY using validation log-loss.
    # --------------------------------------------------------

    selected_position = int(
        np.argmin(
            [
                record["validation_log_loss"]
                for record in candidate_records
            ]
        )
    )

    selected_record = candidate_records[
        selected_position
    ]

    selected_objects = trained_candidates[
        selected_position
    ]

    # --------------------------------------------------------
    # TEST IS EVALUATED EXACTLY ONCE.
    #
    # It uses the trainer corresponding to the selected
    # validation candidate.
    # --------------------------------------------------------

    test_metrics = evaluate_selected_candidate(
        selected_objects["trainer"],
        selected_objects["booster"],
        X_test,
        y_test,
    )

    search_elapsed_seconds = (
        time.perf_counter() - search_start
    )

    final_record = {
        "dataset": dataset,
        "target_T": target_T,
        "seed": seed,
        "budget": RANDOM_SEARCH_BUDGET,
        "random_search_seed": RANDOM_SEARCH_SEED,
        "selected_candidate_index": (
            selected_record["candidate_index"]
        ),
        "selected_rate": (
            selected_record["rate_drop"]
        ),
        "selected_skip": (
            selected_record["skip_drop"]
        ),
        "selected_validation_log_loss": (
            selected_record[
                "validation_log_loss"
            ]
        ),
        **test_metrics,
        "search_elapsed_seconds": float(
            search_elapsed_seconds
        ),
        "total_training_seconds": float(
            total_training_seconds
        ),
    }

    return candidate_records, final_record


# ============================================================
# Fixed Default
# ============================================================

FIXED_RESULT_FIELDS = [
    "dataset",
    "target_T",
    "seed",
    "rate_drop",
    "skip_drop",
    "validation_log_loss",
    "test_accuracy",
    "test_precision_weighted",
    "test_recall_weighted",
    "test_f1_weighted",
    "test_log_loss",
    "elapsed_seconds",
    "training_seconds",
]


def run_fixed_default_unit(
    cfg: dict[str, Any],
    dataset: str,
    target_T: int,
    seed: int,
):

    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        expected_classes,
    ) = prepare_unit(
        cfg,
        dataset,
        target_T,
        seed,
    )

    elapsed_start = time.perf_counter()

    result = train_candidate_validation_only(
        cfg=cfg,
        target_T=target_T,
        seed=seed,
        rate_drop=FIXED_RATE,
        skip_drop=FIXED_SKIP,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        n_classes=expected_classes,
    )

    test_metrics = evaluate_selected_candidate(
        result["trainer"],
        result["booster"],
        X_test,
        y_test,
    )

    elapsed_seconds = (
        time.perf_counter() - elapsed_start
    )

    return {
        "dataset": dataset,
        "target_T": target_T,
        "seed": seed,
        "rate_drop": FIXED_RATE,
        "skip_drop": FIXED_SKIP,
        "validation_log_loss": (
            result["validation_log_loss"]
        ),
        **test_metrics,
        "elapsed_seconds": float(
            elapsed_seconds
        ),
        "training_seconds": float(
            result["training_seconds"]
        ),
    }


# ============================================================
# Main
# ============================================================

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    cfg = load_config()

    checkpoint = load_checkpoint()

    random_completed = set(
        checkpoint.get(
            "random_completed_units",
            [],
        )
    )

    fixed_completed = set(
        checkpoint.get(
            "fixed_completed_units",
            [],
        )
    )

    total_units = (
        len(DATASETS_ORDER)
        * len(HORIZONS_ORDER)
        * len(SEEDS_ORDER)
    )

    print("=" * 72)
    print("Meta-DART-U Additional Baselines v2")
    print("=" * 72)
    print(
        f"Datasets:             "
        f"{len(DATASETS_ORDER)}"
    )
    print(
        f"Horizons:             "
        f"{HORIZONS_ORDER}"
    )
    print(
        f"Seeds:                "
        f"{SEEDS_ORDER}"
    )
    print(
        f"Total units:          "
        f"{total_units}"
    )
    print(
        f"Random Search budget: "
        f"{RANDOM_SEARCH_BUDGET}"
    )
    print(
        f"Random Search seed:   "
        f"{RANDOM_SEARCH_SEED}"
    )
    print(
        f"Fixed Default:        "
        f"(rate_drop={FIXED_RATE:.2f}, "
        f"skip_drop={FIXED_SKIP:.2f})"
    )
    print()
    print(
        "IMPORTANT: TEST IS NOT USED "
        "DURING RANDOM CANDIDATE SELECTION."
    )
    print("=" * 72)

    unit_index = 0

    for dataset in DATASETS_ORDER:

        for target_T in HORIZONS_ORDER:

            for seed in SEEDS_ORDER:

                key = unit_key(
                    dataset,
                    target_T,
                    seed,
                )

                # ------------------------------------------------
                # Random Search 5
                # ------------------------------------------------

                if key not in random_completed:

                    print(
                        "[Random Search] "
                        f"{unit_index + 1}/"
                        f"{total_units}: "
                        f"{dataset}, "
                        f"T={target_T}, "
                        f"seed={seed}"
                    )

                    (
                        candidate_rows,
                        final_row,
                    ) = run_random_unit(
                        cfg=cfg,
                        dataset=dataset,
                        target_T=target_T,
                        seed=seed,
                        unit_index=unit_index,
                    )

                    for row in candidate_rows:

                        append_csv_row(
                            RANDOM_CANDIDATE_CSV,
                            row,
                            RANDOM_CANDIDATE_FIELDS,
                        )

                    append_csv_row(
                        RANDOM_RESULT_CSV,
                        final_row,
                        RANDOM_RESULT_FIELDS,
                    )

                    random_completed.add(key)

                    checkpoint[
                        "random_completed_units"
                    ] = sorted(
                        random_completed
                    )

                    atomic_json_write(
                        CHECKPOINT_JSON,
                        checkpoint,
                    )

                else:

                    print(
                        "[Random Search] "
                        f"SKIP completed: "
                        f"{dataset}, "
                        f"T={target_T}, "
                        f"seed={seed}"
                    )

                # ------------------------------------------------
                # Fixed Default
                # ------------------------------------------------

                if key not in fixed_completed:

                    print(
                        "[Fixed Default] "
                        f"{dataset}, "
                        f"T={target_T}, "
                        f"seed={seed}"
                    )

                    fixed_row = (
                        run_fixed_default_unit(
                            cfg=cfg,
                            dataset=dataset,
                            target_T=target_T,
                            seed=seed,
                        )
                    )

                    append_csv_row(
                        FIXED_RESULT_CSV,
                        fixed_row,
                        FIXED_RESULT_FIELDS,
                    )

                    fixed_completed.add(key)

                    checkpoint[
                        "fixed_completed_units"
                    ] = sorted(
                        fixed_completed
                    )

                    atomic_json_write(
                        CHECKPOINT_JSON,
                        checkpoint,
                    )

                else:

                    print(
                        "[Fixed Default] "
                        f"SKIP completed: "
                        f"{dataset}, "
                        f"T={target_T}, "
                        f"seed={seed}"
                    )

                unit_index += 1

    print()
    print("=" * 72)
    print("Baseline v2 experiment completed.")
    print("=" * 72)
    print(
        f"Random candidates: "
        f"{RANDOM_CANDIDATE_CSV}"
    )
    print(
        f"Random results:    "
        f"{RANDOM_RESULT_CSV}"
    )
    print(
        f"Fixed Default:     "
        f"{FIXED_RESULT_CSV}"
    )
    print(
        f"Checkpoint:        "
        f"{CHECKPOINT_JSON}"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
