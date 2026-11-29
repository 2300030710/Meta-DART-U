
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


RATE_VALUES = [0.00, 0.05, 0.10, 0.15, 0.20]
SKIP_VALUES = [0.00, 0.20, 0.30, 0.50, 0.70]

OUTPUT = Path(
    "results/meta_dart_u_exhaustive_25_action_results.csv"
)


def run_fixed_action(
    X_train,
    y_train,
    X_validation,
    y_validation,
    X_test,
    y_test,
    config: dict[str, Any],
    seed: int,
    target_T: int,
    rate_drop: float,
    skip_drop: float,
):
    cfg = copy.deepcopy(config)

    pre = TabularPreprocessor()

    Xtr = pre.fit_transform(X_train)
    Xv = pre.transform(X_validation)
    Xt = pre.transform(X_test)

    encoder = LabelEncoder()

    ytr = encoder.fit_transform(np.asarray(y_train))
    yv = encoder.transform(np.asarray(y_validation))
    yt = encoder.transform(np.asarray(y_test))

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
            len(encoder.classes_),
            rounds,
            skip_drop=float(skip_drop),
        )

    elapsed = time.perf_counter() - start_time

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

    test_probability = trainer.predict(
        booster,
        Xt,
    )

    test_metrics = evaluate_classification(
        yt,
        test_probability,
    )

    return {
        "validation_log_loss": validation_loss,
        **test_metrics,
        "elapsed_seconds": float(elapsed),
    }


def main():
    cfg = load_config()

    rows = []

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
            f"\n[{dataset}] "
            f"X={X.shape}, classes={expected_classes}"
        )

        for T in HORIZONS:
            for seed in SEEDS:
                unit_counter += 1

                print("\n" + "-" * 90)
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

                action_results = []

                for rate_drop in RATE_VALUES:
                    for skip_drop in SKIP_VALUES:

                        print(
                            f"  action "
                            f"rate={rate_drop:.2f}, "
                            f"skip={skip_drop:.2f}"
                        )

                        result = run_fixed_action(
                            X_train=X_train,
                            y_train=y_train,
                            X_validation=X_val,
                            y_validation=y_val,
                            X_test=X_test,
                            y_test=y_test,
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
                                selected["accuracy"]
                            ),
                            "selected_test_log_loss": float(
                                selected["log_loss"]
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
                    f"accuracy={selected['accuracy']:.6f}, "
                    f"log_loss={selected['log_loss']:.6f}"
                )

                current = pd.DataFrame(rows)
                current.to_csv(
                    OUTPUT,
                    index=False,
                )

    results = pd.DataFrame(rows)
    results.to_csv(
        OUTPUT,
        index=False,
    )

    print("\n" + "=" * 90)
    print("EXHAUSTIVE 25-ACTION REFERENCE COMPLETE")
    print("=" * 90)
    print(f"Rows: {len(results)}")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
