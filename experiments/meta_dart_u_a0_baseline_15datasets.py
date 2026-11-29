
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.meta_dart_u_online_lodo_TRAINONLY import (
    DATASETS,
    HORIZONS,
    SEEDS,
    load_config,
    load_dataset,
    make_split,
)

from src.dart_trainer import DartConfig, DartTrainer
from src.preprocessing import TabularPreprocessor
from src.evaluation import evaluate_classification


BASE = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE / "results"

OUTPUT_CSV = RESULTS_DIR / "meta_dart_u_a0_baseline_15datasets_results.csv"


def run_a0(
    X_train,
    y_train,
    X_validation,
    y_validation,
    X_test,
    y_test,
    config: dict,
    seed: int,
):
    from sklearn.preprocessing import LabelEncoder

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
        max_rounds=int(cfg["dart"]["max_rounds"]),
        adapt_every=int(cfg["dart"]["adapt_every"]),
        seed=seed,
        n_jobs=1,
        min_rate_drop=0.0,
        max_rate_drop=0.0,
        skip_drop=0.0,
        one_drop=int(cfg["dart"].get("one_drop", 0)),
        normalize_type=str(cfg["dart"].get("normalize_type", "tree")),
        sample_type=str(cfg["dart"].get("sample_type", "uniform")),
    )

    trainer = DartTrainer(dart_cfg)

    booster = None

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
            rate_drop=0.0,
            n_classes=int(pd.Series(ytr).nunique()),
            rounds=rounds,
            skip_drop=0.0,
        )

        # Keep the same validation-prediction path used by
        # Meta-DART-U, but do not use validation results to adapt A0.
        _ = trainer.predict(booster, Xv)

    predictions = trainer.predict(booster, Xt)
    metrics = evaluate_classification(yt, predictions)

    return metrics


def main():
    cfg = load_config()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    for dataset in DATASETS:
        X, y, expected_classes = load_dataset(dataset)

        print(
            f"\n[{dataset}] loaded: "
            f"X={X.shape}, classes={expected_classes}"
        )

        for T in HORIZONS:
            for seed in SEEDS:
                unit_id = f"{dataset}|{T}|{seed}|A0"

                print("\n" + "-" * 90)
                print(f"RUN {unit_id}")

                X_train, X_val, X_test, y_train, y_val, y_test = make_split(
                    X, y, seed
                )

                run_cfg = copy.deepcopy(cfg)
                run_cfg["dart"]["max_rounds"] = int(T)

                t0 = time.perf_counter()

                metrics = run_a0(
                    X_train=X_train,
                    y_train=y_train,
                    X_validation=X_val,
                    y_validation=y_val,
                    X_test=X_test,
                    y_test=y_test,
                    config=run_cfg,
                    seed=seed,
                )

                elapsed = time.perf_counter() - t0

                row = {
                    "unit_id": unit_id,
                    "evaluation": "A0",
                    "policy": "A0-Fixed-NoDropout",
                    "dataset": dataset,
                    "target_T": int(T),
                    "seed": int(seed),
                    "rate_drop": 0.0,
                    "skip_drop": 0.0,
                    "log_loss": float(metrics["log_loss"]),
                    "accuracy": float(metrics["accuracy"]),
                    "precision_weighted": float(
                        metrics["precision_weighted"]
                    ),
                    "recall_weighted": float(
                        metrics["recall_weighted"]
                    ),
                    "f1_weighted": float(
                        metrics["f1_weighted"]
                    ),
                    "elapsed_seconds": float(elapsed),
                    "n_train": int(len(X_train)),
                    "n_validation": int(len(X_val)),
                    "n_test": int(len(X_test)),
                    "online_steps": int(
                        T // run_cfg["dart"]["adapt_every"]
                    ),
                }

                rows.append(row)

                print(
                    f"[DONE] log_loss={row['log_loss']:.6f} | "
                    f"accuracy={row['accuracy']:.6f} | "
                    f"time={elapsed:.2f}s"
                )

    df = pd.DataFrame(rows)

    expected = len(DATASETS) * len(HORIZONS) * len(SEEDS)

    if len(df) != expected:
        raise RuntimeError(
            f"Expected {expected} A0 rows, found {len(df)}"
        )

    if df.duplicated(
        ["dataset", "target_T", "seed"]
    ).any():
        raise RuntimeError(
            "Duplicate A0 dataset/target_T/seed rows detected."
        )

    if df.isna().any().any():
        raise RuntimeError("NaN values detected in A0 results.")

    df.to_csv(OUTPUT_CSV, index=False)

    print("\n" + "=" * 90)
    print("A0 BASELINE COMPLETE")
    print("=" * 90)
    print(f"Rows:    {len(df)}")
    print(f"Output:  {OUTPUT_CSV}")
    print("=" * 90)


if __name__ == "__main__":
    main()
