
from __future__ import annotations

import copy
import hashlib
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


RATE_VALUES = [0.00, 0.05, 0.10, 0.15, 0.20]
SKIP_VALUES = [0.00, 0.20, 0.30, 0.50, 0.70]

OUTPUT = Path(
    "results/meta_dart_u_exhaustive_25_action_results.csv"
)

CHECKPOINT = Path(
    "results/meta_dart_u_exhaustive_25_action_checkpoint.json"
)


def run_fixed_action(
    Xtr,
    ytr,
    Xv,
    yv,
    config: dict[str, Any],
    seed: int,
    target_T: int,
    rate_drop: float,
    skip_drop: float,
):
    cfg = copy.deepcopy(config)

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

    start_time = time.perf_counter()

    for start in range(
        0,
        dart_cfg.max_rounds,
        dart_cfg.adapt_every,
    ):
        rounds = trainer.next_chunk_size(start)

        booster = trainer.train_chunk(
            booster,
            Xtr,
            ytr,
            float(rate_drop),
            int(np.max(ytr) + 1),
            rounds,
            skip_drop=float(skip_drop),
        )

    training_elapsed = time.perf_counter() - start_time

    validation_probability = trainer.predict(
        booster,
        Xv,
    )

    validation_loss = float(
        evaluate_classification(
            yv,
            validation_probability,
        )["log_loss"]
    )

    return {
        "validation_log_loss": validation_loss,
        "training_seconds": float(training_elapsed),
        "_trainer": trainer,
        "_booster": booster,
    }


def protocol_signature() -> dict[str, Any]:
    return {
        "datasets": list(DATASETS),
        "horizons": [int(x) for x in HORIZONS],
        "seeds": [int(x) for x in SEEDS],
        "rate_values": [float(x) for x in RATE_VALUES],
        "skip_values": [float(x) for x in SKIP_VALUES],
        "expected_units": (
            len(DATASETS)
            * len(HORIZONS)
            * len(SEEDS)
        ),
        "expected_trajectories": (
            len(DATASETS)
            * len(HORIZONS)
            * len(SEEDS)
            * len(RATE_VALUES)
            * len(SKIP_VALUES)
        ),
    }


def protocol_hash() -> str:
    payload = json.dumps(
        protocol_signature(),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def make_unit_id(
    dataset: str,
    target_T: int,
    seed: int,
) -> str:
    return f"{dataset}|T={int(target_T)}|seed={int(seed)}"


def save_checkpoint(completed_units: set[str]) -> None:
    CHECKPOINT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "protocol": protocol_signature(),
        "protocol_hash": protocol_hash(),
        "completed_units": sorted(completed_units),
        "completed_unit_count": len(completed_units),
    }

    tmp = CHECKPOINT.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
        )
    )

    tmp.replace(CHECKPOINT)


def load_checkpoint() -> set[str]:
    if not CHECKPOINT.exists():
        return set()

    payload = json.loads(
        CHECKPOINT.read_text()
    )

    if payload.get("protocol_hash") != protocol_hash():
        raise RuntimeError(
            "Checkpoint protocol mismatch. "
            "Archive/delete the checkpoint before "
            "starting a different benchmark."
        )

    return set(
        str(x)
        for x in payload.get(
            "completed_units",
            [],
        )
    )


def load_completed_units_from_results() -> set[str]:
    """
    Determine completed benchmark units from the result CSV.

    The CSV is authoritative. A unit is complete only when it
    contains exactly the 25 unique actions in the canonical grid.
    Any malformed partial or duplicated unit causes a hard failure
    rather than being silently accepted.
    """
    if not OUTPUT.exists():
        return set()

    df = pd.read_csv(OUTPUT)

    if df.empty:
        return set()

    required = {
        "dataset",
        "target_T",
        "seed",
        "rate_drop",
        "skip_drop",
    }

    missing = required.difference(df.columns)
    if missing:
        raise RuntimeError(
            "Result CSV is missing required columns: "
            + ", ".join(sorted(missing))
        )

    expected_actions = {
        (float(rate), float(skip))
        for rate in RATE_VALUES
        for skip in SKIP_VALUES
    }

    completed = set()

    grouped = df.groupby(
        ["dataset", "target_T", "seed"],
        dropna=False,
    )

    for (dataset, target_T, seed), group in grouped:
        unit_id = make_unit_id(
            str(dataset),
            int(target_T),
            int(seed),
        )

        action_pairs = [
            (float(rate), float(skip))
            for rate, skip in zip(
                group["rate_drop"],
                group["skip_drop"],
            )
        ]

        action_set = set(action_pairs)

        if len(group) != len(expected_actions):
            raise RuntimeError(
                f"Malformed result CSV: {unit_id} has "
                f"{len(group)} rows; expected exactly "
                f"{len(expected_actions)}."
            )

        if len(action_set) != len(expected_actions):
            raise RuntimeError(
                f"Malformed result CSV: {unit_id} contains "
                "duplicate action combinations."
            )

        if action_set != expected_actions:
            missing_actions = sorted(
                expected_actions - action_set
            )
            extra_actions = sorted(
                action_set - expected_actions
            )

            raise RuntimeError(
                f"Malformed result CSV: {unit_id} has an "
                "incorrect action grid. "
                f"Missing={missing_actions}, "
                f"Extra={extra_actions}"
            )

        completed.add(unit_id)

    return completed


def atomic_write_results(rows: list[dict[str, Any]]) -> None:
    """
    Atomically replace the result CSV.

    The temporary file is written completely before replacing
    the authoritative CSV.
    """
    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tmp = OUTPUT.with_suffix(".tmp")

    pd.DataFrame(rows).to_csv(
        tmp,
        index=False,
    )

    tmp.replace(OUTPUT)


def main():
    cfg = load_config()

    # Recover all previously completed action-level results so that
    # resumed execution preserves the existing CSV instead of
    # overwriting it with only the current session's rows.
    if OUTPUT.exists():
        existing_results = pd.read_csv(OUTPUT)
        rows = existing_results.to_dict("records")
    else:
        rows = []

    csv_completed_units = load_completed_units_from_results()
    checkpoint_completed_units = load_checkpoint()

    if checkpoint_completed_units != csv_completed_units:
        print(
            "\nCHECKPOINT/CSV RECONCILIATION:"
        )
        print(
            f"  checkpoint units: "
            f"{len(checkpoint_completed_units)}"
        )
        print(
            f"  CSV-authoritative units: "
            f"{len(csv_completed_units)}"
        )
        print(
            "  Using CSV as the authoritative "
            "completion record."
        )

        save_checkpoint(csv_completed_units)

    completed_units = csv_completed_units

    total_units = (
        len(DATASETS)
        * len(HORIZONS)
        * len(SEEDS)
    )

    unit_counter = 0

    print("=" * 90)
    print("EXHAUSTIVE 25-ACTION DART REFERENCE")
    print("=" * 90)
    print(
        f"Datasets={len(DATASETS)}, "
        f"Horizons={HORIZONS}, "
        f"Seeds={SEEDS}, "
        f"Actions={len(RATE_VALUES) * len(SKIP_VALUES)}"
    )
    print(
        f"Expected independent units: {total_units}"
    )
    print(
        f"Expected DART trajectories: "
        f"{total_units * len(RATE_VALUES) * len(SKIP_VALUES)}"
    )

    for dataset in DATASETS:
        X, y, expected_classes = load_dataset(dataset)

        print(
            f"\\n[{dataset}] "
            f"X={X.shape}, classes={expected_classes}"
        )

        for T in HORIZONS:
            for seed in SEEDS:
                unit_counter += 1

                unit_id = make_unit_id(
                    dataset,
                    T,
                    seed,
                )

                if unit_id in completed_units:
                    print(
                        f"SKIP {unit_counter}/{total_units}: "
                        f"{unit_id} [already completed]"
                    )
                    continue

                print("\\n" + "-" * 90)
                print(
                    f"UNIT {unit_counter}/{total_units}: "
                    f"{dataset} | T={T} | seed={seed}"
                )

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

                # --------------------------------------------------
                # Leakage-safe preprocessing is fitted ONCE per
                # evaluation unit and reused by all 25 candidates.
                # --------------------------------------------------
                pre = TabularPreprocessor()

                Xtr = pre.fit_transform(X_train)
                Xv = pre.transform(X_val)
                Xt = pre.transform(X_test)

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

                # Total wall-clock cost of the complete exhaustive
                # search, including preprocessing, all 25 candidate
                # trajectories, validation selection, and final test
                # evaluation of the selected candidate.
                search_start = time.perf_counter()

                action_results = []

                for rate_drop in RATE_VALUES:
                    for skip_drop in SKIP_VALUES:

                        print(
                            f"  action "
                            f"rate={rate_drop:.2f}, "
                            f"skip={skip_drop:.2f}"
                        )

                        result = run_fixed_action(
                            Xtr=Xtr,
                            ytr=ytr,
                            Xv=Xv,
                            yv=yv,
                            config=cfg,
                            seed=seed,
                            target_T=T,
                            rate_drop=rate_drop,
                            skip_drop=skip_drop,
                        )

                        action_results.append(
                            {
                                "dataset": dataset,
                                "target_T": int(T),
                                "seed": int(seed),
                                "rate_drop": float(rate_drop),
                                "skip_drop": float(skip_drop),
                                **result,
                            }
                        )

                # --------------------------------------------------
                # Select using validation ONLY.
                # Test metrics are not used for selection.
                # --------------------------------------------------
                action_df = pd.DataFrame(action_results)

                best_idx = action_df[
                    "validation_log_loss"
                ].idxmin()

                selected = action_df.loc[
                    best_idx
                ]

                selected_trainer = selected["_trainer"]
                selected_booster = selected["_booster"]

                # Test evaluation is performed ONLY for the
                # validation-selected configuration.
                test_probability = selected_trainer.predict(
                    selected_booster,
                    Xt,
                )

                selected_test_metrics = evaluate_classification(
                    yt,
                    test_probability,
                )

                search_elapsed = (
                    time.perf_counter() - search_start
                )

                training_seconds = float(
                    action_df["training_seconds"].sum()
                )

                # Remove model objects before storing the audit table.
                action_df = action_df.drop(
                    columns=["_trainer", "_booster"]
                )

                for _, row in action_df.iterrows():
                    rows.append(
                        {
                            **row.to_dict(),
                            "selected_by_validation": int(
                                (
                                    row["rate_drop"]
                                    == selected["rate_drop"]
                                )
                                and
                                (
                                    row["skip_drop"]
                                    == selected["skip_drop"]
                                )
                            ),
                            "selected_rate": float(
                                selected["rate_drop"]
                            ),
                            "selected_skip": float(
                                selected["skip_drop"]
                            ),
                            "selected_validation_log_loss": float(
                                selected[
                                    "validation_log_loss"
                                ]
                            ),
                            "selected_test_accuracy": float(
                                selected_test_metrics[
                                    "accuracy"
                                ]
                            ),
                            "selected_test_precision_weighted": float(
                                selected_test_metrics[
                                    "precision_weighted"
                                ]
                            ),
                            "selected_test_recall_weighted": float(
                                selected_test_metrics[
                                    "recall_weighted"
                                ]
                            ),
                            "selected_test_f1_weighted": float(
                                selected_test_metrics[
                                    "f1_weighted"
                                ]
                            ),
                            "selected_test_log_loss": float(
                                selected_test_metrics[
                                    "log_loss"
                                ]
                            ),
                            "search_elapsed_seconds": float(
                                search_elapsed
                            ),
                            "total_training_seconds": float(
                                training_seconds
                            ),
                        }
                    )

                print(
                    f"  SELECTED: "
                    f"rate={selected['rate_drop']:.2f}, "
                    f"skip={selected['skip_drop']:.2f}, "
                    f"val_log_loss="
                    f"{selected['validation_log_loss']:.6f}"
                )
                print(
                    f"  SELECTED TEST: "
                    f"accuracy="
                    f"{selected_test_metrics['accuracy']:.6f}, "
                    f"log_loss="
                    f"{selected_test_metrics['log_loss']:.6f}"
                )
                print(
                    f"  SEARCH TIME: "
                    f"{search_elapsed:.3f}s | "
                    f"TRAINING TIME: "
                    f"{training_seconds:.3f}s"
                )

                atomic_write_results(rows)

                # Re-read and validate the authoritative CSV before
                # marking this unit complete in the checkpoint.
                completed_units = load_completed_units_from_results()

                expected_unit_id = make_unit_id(
                    dataset,
                    T,
                    seed,
                )

                if expected_unit_id not in completed_units:
                    raise RuntimeError(
                        "Unit finished in memory but was not "
                        "validated as complete in the result CSV: "
                        f"{expected_unit_id}"
                    )

                save_checkpoint(completed_units)

                # Release references to the selected booster and
                # candidate objects before proceeding to the next unit.
                del selected_booster
                del selected_trainer
                del action_results
                del action_df

    atomic_write_results(rows)

    completed_units = load_completed_units_from_results()

    if len(completed_units) != total_units:
        raise RuntimeError(
            "Final result validation failed: "
            f"{len(completed_units)} completed units "
            f"found; expected {total_units}."
        )

    save_checkpoint(completed_units)

    results = pd.DataFrame(rows)

    print("\\n" + "=" * 90)
    print("EXHAUSTIVE 25-ACTION BENCHMARK COMPLETE")
    print("=" * 90)
    print(f"Rows written: {len(results)}")
    print(f"Output: {OUTPUT}")

