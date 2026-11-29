"""
experiments/meta_dart_u_online_lodo.py

ACTUAL ONLINE META-DART-U LODO EXPERIMENT
-----------------------------------------
Purpose:
    Evaluate the previously frozen Meta-DART-U selector as an initial prior
    for the real online DART controller.

Design:
    - 8 datasets
    - strict Leave-One-Dataset-Out (LODO)
    - 4 target horizons: 60, 100, 200, 300
    - 3 independent training seeds: 42, 101, 2024
    - 13 unsupervised meta-features + action features
    - HistGradientBoostingRegressor(max_iter=30, max_depth=5, random_state=42)
    - selected (rate_drop, skip_drop) is used as the INITIAL DART prior
    - JointContextualBandit + JointPolicyManager jointly adapts rate_drop
      and skip_drop during online adaptation
    - no held-out reward/test information is used to select the action

Checkpointing:
    - one completed CSV row = one atomic experimental unit
    - JSON checkpoint is reconciled against CSV on startup
    - CSV-valid / JSON-missing units are recovered
    - JSON-complete / CSV-missing units are treated as fatal
    - protocol hash protects against accidental resume under a changed setup
    - rerun with --resume to continue exactly from completed units
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.datasets import fetch_openml, load_breast_cancer, load_digits, load_wine, load_iris
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Reuse the already-validated Meta-DART-U building blocks and the real online
# runner already validated in meta_dart_u_online_pilot.py.
from experiments.meta_dart_u_online_pilot_TRAINONLY import (
    ACTION_FEATURES,
    META_UNSUPERVISED,
    RATE_VALUES,
    SKIP_VALUES,
    build_meta_model,
    load_meta_training_surface,
    select_initial_action,
)
from src.dataset_analyzer import DatasetAnalyzer
from src.dart_trainer import DartTrainer, DartConfig
from src.training_monitor import TrainingStateMonitor
from src.reward import RewardFunction, RewardConfig
from src.preprocessing import TabularPreprocessor
from src.evaluation import evaluate_classification
from src.joint_contextual_bandit import JointContextualBandit
from src.joint_policy_manager import JointPolicyManager

RESULTS_DIR = ROOT / "results"
CONFIG_PATH = ROOT / "configs" / "default.json"

META_TRAINONLY_PATH = (
    ROOT / "results" / "dataset_meta_features_trainonly.csv"
)

DATASETS = ["cancer", "digits", "ionosphere", "pima", "sdss", "spambase", "wine", "yeast", "iris", "optdigits", "pendigits", "usps", "adult", "bank-marketing", "vehicle"]
HORIZONS = [60, 100, 200, 300]
SEEDS = [42, 101, 2024]

OUTPUT_CSV = RESULTS_DIR / "meta_dart_u_joint_online_lodo_trainonly_15datasets_results.csv"
SELECTION_CSV = RESULTS_DIR / "meta_dart_u_joint_online_lodo_trainonly_15datasets_selections.csv"
CHECKPOINT_JSON = RESULTS_DIR / "meta_dart_u_joint_online_lodo_trainonly_15datasets_checkpoint.json"
PROVENANCE_JSON = RESULTS_DIR / "meta_dart_u_joint_online_lodo_trainonly_15datasets_provenance.json"
TRACE_CSV = RESULTS_DIR / "dart_configuration_trace.csv"


OPENML_DATASETS = {
    "pima": {"id": 37, "is_large": False, "target": "class", "classes": 2},
    "ionosphere": {"id": 59, "is_large": False, "target": "class", "classes": 2},
    "spambase": {"id": 44, "is_large": False, "target": "class", "classes": 2},
    "yeast": {"id": 181, "is_large": False, "target": "class", "classes": 10},
    "sdss": {"id": 43455, "is_large": True, "target": "class", "classes": 3},
    "optdigits": {"name": "optdigits", "version": 1, "is_large": False},
    "pendigits": {"name": "pendigits", "version": 1, "is_large": False},
    "usps": {"name": "usps", "version": 2, "is_large": False},
    "adult": {"name": "adult", "version": 1, "is_large": False},
    "bank-marketing": {"name": "bank-marketing", "version": 1, "is_large": False},
    "vehicle": {"name": "vehicle", "version": 1, "is_large": False},
}


def atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True, default=str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def script_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing config: {CONFIG_PATH}")
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def canonical_protocol(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "datasets": DATASETS,
        "horizons": HORIZONS,
        "seeds": SEEDS,
        "action_features": ACTION_FEATURES,
        "meta_unsupervised": META_UNSUPERVISED,
        "rate_values": RATE_VALUES,
        "skip_values": SKIP_VALUES,
        "selector_model": {
            "class": "HistGradientBoostingRegressor",
            "max_iter": 30,
            "max_depth": 5,
            "random_state": 42,
        },
        "online_runner": {
            "controller": "JointContextualBandit + JointPolicyManager",
            "adaptation": "joint_rate_and_skip_drop",
            "skip_policy": "joint_online_adaptation",
            "context_dim": 7,
            "action_count": 6,
            "rate_levels": [0.00, 0.05, 0.10, 0.15, 0.20],
            "skip_levels": [0.00, 0.20, 0.30, 0.50, 0.70],
            "adapt_every": int(cfg["dart"]["adapt_every"]),
            "min_rate_drop": float(cfg["dart"].get("min_rate_drop", 0.0)),
            "max_rate_drop": float(cfg["dart"].get("max_rate_drop", 0.2)),
            "step_size": float(cfg["dart"].get("step_size", 0.05)),
            "window_size": 1,
            "one_drop": int(cfg["dart"].get("one_drop", 0)),
            "normalize_type": str(cfg["dart"].get("normalize_type", "tree")),
            "sample_type": str(cfg["dart"].get("sample_type", "uniform")),
            "bandit": {
                "epsilon": float(cfg["bandit"].get("epsilon", 0.05)),
                "alpha": float(cfg["bandit"].get("alpha", 0.75)),
                "ridge": float(cfg["bandit"].get("ridge", 1.0)),
                "reward_clip": float(cfg["bandit"].get("reward_clip", 2.0)),
                "epsilon_decay": float(cfg["bandit"].get("epsilon_decay", 0.97)),
                "min_epsilon": float(cfg["bandit"].get("min_epsilon", 0.02)),
                "warmup": bool(cfg["bandit"].get("warmup", True)),
            },
        },
        "dataset_protocol": {
            "split_1": "test_size=0.20, stratify=y, random_state=seed",
            "split_2": "test_size=0.25, stratify=y_dev, random_state=seed",
            "effective_split": "60% train / 20% validation / 20% test",
            "sdss_subsample": "train_size=5000, stratify=y, random_state=42",
            "meta_features": "train-only X metadata from exact 60/20/20 split, keyed by dataset and seed",
        },
        "environment": {
            "python": platform.python_version(),
            "xgboost": xgb.__version__,
            "sklearn": sklearn.__version__,
        },
    }


class Checkpoint:
    def __init__(self, fresh: bool, protocol_hash: str, script_sha: str):
        self.protocol_hash = protocol_hash
        self.script_sha = script_sha
        self.completed: set[str] = set()

        if fresh:
            for p in (OUTPUT_CSV, SELECTION_CSV, CHECKPOINT_JSON, PROVENANCE_JSON):
                if p.exists():
                    p.unlink()
            self.save()
            return

        self.recover()

    def save(self) -> None:
        atomic_json_write(
            CHECKPOINT_JSON,
            {
                "protocol_hash": self.protocol_hash,
                "script_sha256": self.script_sha,
                "completed_units": sorted(self.completed),
            },
        )

    @staticmethod
    def valid_unit(uid: str) -> bool:
        parts = uid.split("|")
        if len(parts) != 4:
            return False
        dataset, horizon, seed, arm = parts
        return (
            dataset in DATASETS
            and int(horizon) in HORIZONS
            and int(seed) in SEEDS
            and arm == "Meta-DART-U-Online"
        )

    def recover(self) -> None:
        json_units: set[str] = set()

        if CHECKPOINT_JSON.exists():
            data = json.loads(CHECKPOINT_JSON.read_text(encoding="utf-8"))
            if data.get("protocol_hash") != self.protocol_hash:
                raise RuntimeError(
                    "Protocol mismatch: refusing to resume with a different experimental configuration."
                )
            if data.get("script_sha256") != self.script_sha:
                print(
                    "[!] WARNING: script hash changed, but protocol hash matches; "
                    "resume is permitted."
                )
            json_units = set(data.get("completed_units", []))

        csv_units: set[str] = set()
        if OUTPUT_CSV.exists():
            df = pd.read_csv(OUTPUT_CSV)
            if not df.empty:
                if df["unit_id"].duplicated().any():
                    raise RuntimeError("Duplicate unit_id detected in results CSV.")
                csv_units = set(df["unit_id"].astype(str))
                invalid = [u for u in csv_units if not self.valid_unit(u)]
                if invalid:
                    raise RuntimeError(f"Invalid unit_id(s) in CSV: {invalid[:5]}")

        missing_csv = json_units - csv_units
        if missing_csv:
            raise RuntimeError(
                "Checkpoint lists completed units missing from CSV; "
                f"refusing to continue. First missing unit: {sorted(missing_csv)[0]}"
            )

        recovered = csv_units - json_units
        if recovered:
            print(f"[*] RECOVERY: registering {len(recovered)} CSV-complete units.")
            json_units |= recovered

        self.completed = json_units
        self.save()


def append_row(path: Path, row: dict[str, Any]) -> None:
    header = not path.exists()
    pd.DataFrame([row]).to_csv(path, mode="a", header=header, index=False)


def append_configuration_trace(
    path: Path,
    dataset: str,
    target_T: int,
    seed: int,
    chunk_history: list[dict[str, float]],
) -> None:
    rows = []

    for interval, chunk in enumerate(chunk_history, start=1):
        rows.append(
            {
                "dataset": dataset,
                "target_T": int(target_T),
                "seed": int(seed),
                "interval": int(interval),
                "start_round": int(chunk["start_round"]),
                "end_round": int(chunk["end_round"]),
                "requested_rate_drop": float(chunk["rate_drop"]),
                "requested_skip_drop": float(chunk["skip_drop"]),
                "effective_rate_drop": float(
                    chunk["effective_rate_drop"]
                ),
                "effective_skip_drop": float(
                    chunk["effective_skip_drop"]
                ),
            }
        )

    if rows:
        header = not path.exists()
        pd.DataFrame(rows).to_csv(
            path,
            mode="a",
            header=header,
            index=False,
        )


def load_dataset(name: str) -> tuple[pd.DataFrame, pd.Series, int]:
    if name == "cancer":
        d = load_breast_cancer(as_frame=True)
        return d.data.copy(), pd.Series(d.target).copy(), 2

    if name == "digits":
        d = load_digits(as_frame=True)
        return d.data.copy(), pd.Series(d.target).copy(), 10

    if name == "wine":
        d = load_wine(as_frame=True)
        return d.data.copy(), pd.Series(d.target).copy(), 3

    if name == "iris":
        d = load_iris(as_frame=True)
        return d.data.copy(), pd.Series(d.target).copy(), 3

    info = OPENML_DATASETS[name]

    if "name" in info:
        data = fetch_openml(
            name=info["name"],
            version=info["version"],
            as_frame=True,
            parser="auto",
        )
    else:
        data = fetch_openml(
            data_id=info["id"],
            as_frame=True,
            parser="auto",
        )

    if data.target is not None:
        X = data.data.copy()
        y = pd.Series(data.target).copy()
    else:
        X = data.frame.drop(columns=[info["target"]]).copy()
        y = pd.Series(data.frame[info["target"]]).copy()

    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]

    if info["is_large"]:
        X, _, y, _ = train_test_split(
            X,
            y,
            train_size=5000,
            stratify=y,
            random_state=42,
        )
        X = X.reset_index(drop=True)
        y = pd.Series(y).reset_index(drop=True)

        if len(X) != 5000:
            raise RuntimeError(
                f"{name}: expected exactly 5000 SDSS rows after subsampling."
            )

    n_classes = int(pd.Series(y).nunique())

    return (
        X.reset_index(drop=True),
        pd.Series(y).reset_index(drop=True),
        n_classes,
    )


def make_split(
    X: pd.DataFrame,
    y: pd.Series,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame,
           pd.Series, pd.Series, pd.Series]:
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=seed,
        stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=0.25,
        random_state=seed,
        stratify=y_dev,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def verify_meta_cache(meta: pd.DataFrame) -> None:
    required = {"dataset", "seed", *META_UNSUPERVISED}
    missing = required - set(meta.columns)

    if missing:
        raise RuntimeError(
            f"Train-only meta-feature cache missing columns: {sorted(missing)}"
        )

    expected_rows = len(DATASETS) * len(SEEDS)

    if len(meta) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} train-only metadata rows, "
            f"found {len(meta)}"
        )

    if set(meta["dataset"]) != set(DATASETS):
        raise RuntimeError(
            "Train-only metadata cache datasets mismatch: "
            f"{sorted(set(meta['dataset']))}"
        )

    if set(meta["seed"].astype(int)) != set(SEEDS):
        raise RuntimeError(
            "Train-only metadata cache seeds mismatch: "
            f"{sorted(set(meta['seed'].astype(int)))}"
        )

    if meta.duplicated(["dataset", "seed"]).any():
        raise RuntimeError(
            "Duplicate train-only metadata rows detected for "
            "dataset + seed."
        )


def compute_paired_summary() -> None:
    if not OUTPUT_CSV.exists():
        return

    df = pd.read_csv(OUTPUT_CSV)
    if df.empty:
        return

    print("\n" + "=" * 90)
    print("META-DART-U + ONLINE LODO SUMMARY")
    print("=" * 90)

    metric = "log_loss"
    print(f"\nCompleted units: {len(df)}")
    print(f"Datasets:        {df['dataset'].nunique()}")
    print(f"Horizons:        {sorted(df['target_T'].unique())}")
    print(f"Seeds:           {sorted(df['seed'].unique())}")

    print("\nMean log-loss by dataset:")
    print(
        df.groupby("dataset")[metric]
        .mean()
        .sort_index()
        .to_string(float_format=lambda x: f"{x:.6f}")
    )

    print("\nMean selected initial action by horizon:")
    print(
        df.groupby("target_T")[["initial_rate", "initial_skip", "predicted_reward"]]
        .mean()
        .to_string(float_format=lambda x: f"{x:.6f}")
    )

    print("\nMean final online rate by dataset:")
    print(
        df.groupby("dataset")["final_rate"]
        .mean()
        .sort_index()
        .to_string(float_format=lambda x: f"{x:.6f}")
    )



def run_joint_online(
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
    """Run Meta-DART-U with the validated joint controller.

    The metadata-selected (rate_drop, skip_drop) pair is used as the
    initial DART configuration. During online adaptation, both rate_drop
    and skip_drop may change through JointContextualBandit + JointPolicyManager.

    The final interval is finalized for reward attribution but no
    post-final action is selected.
    """
    import copy
    from sklearn.preprocessing import LabelEncoder

    cfg = copy.deepcopy(config)

    # --------------------------------------------------------------
    # Dataset profile
    # --------------------------------------------------------------
    analyzer = DatasetAnalyzer(cfg)

    profile = analyzer.analyze(
        X_train,
        y_train,
    )

    # --------------------------------------------------------------
    # Preprocessing
    # --------------------------------------------------------------
    pre = TabularPreprocessor()

    Xtr = pre.fit_transform(X_train)
    Xv = pre.transform(X_validation)
    Xt = pre.transform(X_test)

    encoder = LabelEncoder()

    ytr = encoder.fit_transform(np.asarray(y_train))
    yv = encoder.transform(np.asarray(y_validation))
    yt = encoder.transform(np.asarray(y_test))

    # --------------------------------------------------------------
    # DART configuration
    # --------------------------------------------------------------
    dart_cfg = DartConfig(
        max_rounds=int(cfg["dart"]["max_rounds"]),
        adapt_every=int(cfg["dart"]["adapt_every"]),
        seed=seed,
        n_jobs=1,
        min_rate_drop=float(
            cfg["dart"].get("min_rate_drop", 0.0)
        ),
        max_rate_drop=float(
            cfg["dart"].get("max_rate_drop", 0.2)
        ),
        skip_drop=float(initial_skip),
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

    monitor = TrainingStateMonitor(
        average=cfg["context"].get(
            "f1_average",
            "weighted",
        )
    )

    # --------------------------------------------------------------
    # Joint contextual bandit
    # --------------------------------------------------------------
    bandit_cfg = cfg["bandit"]

    bandit = JointContextualBandit(
        context_size=int(
            bandit_cfg.get("context_size", 7)
        ),
        epsilon=float(
            bandit_cfg.get("epsilon", 0.05)
        ),
        alpha=float(
            bandit_cfg.get("alpha", 0.75)
        ),
        ridge=float(
            bandit_cfg.get("ridge", 1.0)
        ),
        reward_clip=float(
            bandit_cfg.get("reward_clip", 2.0)
        ),
        epsilon_decay=float(
            bandit_cfg.get("epsilon_decay", 0.97)
        ),
        min_epsilon=float(
            bandit_cfg.get("min_epsilon", 0.02)
        ),
        warmup=bool(
            bandit_cfg.get("warmup", True)
        ),
        seed=seed,
    )

    reward = RewardFunction(
        RewardConfig(
            **cfg["reward"]
        )
    )

    # --------------------------------------------------------------
    # Joint policy manager
    #
    # Both rate_drop and skip_drop are adapted online over their
    # predefined controller grids.
    # --------------------------------------------------------------
    rate_levels = [
        0.00,
        0.05,
        0.10,
        0.15,
        0.20,
    ]

    manager = JointPolicyManager(
        bandit,
        reward,
        rate_step_size=float(
            cfg["dart"].get("step_size", 0.05)
        ),
        skip_step_size=0.20,
        min_rate_drop=float(
            cfg["dart"].get("min_rate_drop", 0.0)
        ),
        max_rate_drop=float(
            cfg["dart"].get("max_rate_drop", 0.2)
        ),
        min_skip_drop=0.0,
        max_skip_drop=0.7,
        rate_levels=rate_levels,
        skip_levels=[0.0, 0.20, 0.30, 0.50, 0.70],
        max_rounds=dart_cfg.max_rounds,
        window_size=1,
        context_dim=int(
            cfg["context"].get("context_dim", 7)
        ),
        max_loss=float(
            cfg["context"].get("max_loss", 5.0)
        ),
    )

    # --------------------------------------------------------------
    # Online DART loop
    # --------------------------------------------------------------
    booster = None
    rate_drop = float(initial_rate)
    skip_drop = float(initial_skip)

    logs = []
    policy_changes = 0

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
            rate_drop,
            profile.n_classes,
            rounds,
            skip_drop=skip_drop,
        )

        current_round = start + rounds

        state = monitor.measure(
            current_round,
            rate_drop,
            ytr,
            trainer.predict(booster, Xtr),
            yv,
            trainer.predict(booster, Xv),
        )

        # ----------------------------------------------------------
        # Final interval:
        # reward the final active action, but do not select another
        # action after the requested target horizon.
        # ----------------------------------------------------------
        if current_round >= dart_cfg.max_rounds:
            finalized = manager.finalize(state)

            if finalized is not None:
                final_reward, final_action, _ = finalized

                logs.append(
                    {
                        "round": int(state.boosting_round),
                        "rate_used": float(rate_drop),
                        "skip_used": float(skip_drop),
                        "next_rate": float(rate_drop),
                        "next_skip": float(skip_drop),
                        "reward": float(final_reward),
                        "validation_loss": float(
                            state.validation_loss
                        ),
                        "action_id": int(final_action),
                        "policy_changed": False,
                    }
                )

            break

        # ----------------------------------------------------------
        # Select next action.
        #
        # decide() first credits the previous active action, then
        # selects the next action from the currently valid actions.
        # skip_drop is passed explicitly and is constrained by the
        # manager to remain unchanged.
        # ----------------------------------------------------------
        decision = manager.decide(
            state,
            current_skip_drop=skip_drop,
        )

        next_rate = float(decision.new_rate_drop)
        next_skip = float(decision.new_skip_drop)

        changed = (
            not np.isclose(next_rate, rate_drop)
            or not np.isclose(next_skip, skip_drop)
        )

        if changed:
            policy_changes += 1

        logs.append(
            {
                "round": int(state.boosting_round),
                "rate_used": float(rate_drop),
                "skip_used": float(skip_drop),
                "next_rate": float(next_rate),
                "next_skip": float(next_skip),
                "reward": (
                    float(decision.reward)
                    if decision.reward is not None
                    else np.nan
                ),
                "validation_loss": float(
                    state.validation_loss
                ),
                "action_id": int(decision.action),
                "policy_changed": bool(changed),
            }
        )

        rate_drop = next_rate
        skip_drop = next_skip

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
        if np.isfinite(row["reward"])
    ]

    total_reward = (
        float(np.sum(reward_values))
        if reward_values
        else 0.0
    )

    learning_summary = manager.learning_summary()

    return {
        "metrics": metrics,
        "initial_rate": float(initial_rate),
        "initial_skip": float(initial_skip),
        "final_rate": float(rate_drop),
        "final_skip": float(skip_drop),
        "policy_changes": int(policy_changes),
        "reward_updates": int(
            learning_summary["reward_updates"]
        ),
        "total_reward": total_reward,
        "logs": logs,
        "chunk_history": list(trainer.chunk_history),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true",
                        help="Delete existing results/checkpoint and start over.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from the latest completed experimental unit.")
    parser.add_argument("--dataset", choices=DATASETS,
                        help="Run one dataset only (useful for a controlled pilot).")
    parser.add_argument("--horizon", type=int, choices=HORIZONS,
                        help="Run one horizon only (useful for a controlled pilot).")
    parser.add_argument("--seed", type=int, choices=SEEDS,
                        help="Run one online training seed only.")
    args = parser.parse_args()

    if args.fresh and args.resume:
        raise ValueError("Use only one of --fresh or --resume.")

    cfg = load_config()
    protocol = canonical_protocol(cfg)
    protocol_json = json.dumps(protocol, sort_keys=True)
    protocol_hash = hashlib.md5(protocol_json.encode("utf-8")).hexdigest()
    sha = script_hash()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not args.fresh and not args.resume and (
        OUTPUT_CSV.exists() or CHECKPOINT_JSON.exists()
    ):
        raise RuntimeError(
            "Existing run detected. Use --resume to continue or --fresh to restart."
        )

    ckpt = Checkpoint(
        fresh=args.fresh or not (OUTPUT_CSV.exists() or CHECKPOINT_JSON.exists()),
        protocol_hash=protocol_hash,
        script_sha=sha,
    )

    atomic_json_write(
        PROVENANCE_JSON,
        {
            "experiment": "Meta-DART-U + Online LODO",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "protocol_hash": protocol_hash,
            "script_sha256": sha,
            "protocol": protocol,
        },
    )

    selected_datasets = [args.dataset] if args.dataset else DATASETS
    selected_horizons = [args.horizon] if args.horizon else HORIZONS
    selected_seeds = [args.seed] if args.seed else SEEDS

    expected_units = [
        f"{dataset}|{T}|{seed}|Meta-DART-U-Online"
        for dataset in selected_datasets
        for T in selected_horizons
        for seed in selected_seeds
    ]

    surface = load_meta_training_surface()
    meta = pd.read_csv(META_TRAINONLY_PATH)
    verify_meta_cache(meta)

    print("=" * 90)
    print("META-DART-U + ONLINE LODO")
    print("=" * 90)
    print(f"Datasets          : {selected_datasets}")
    print(f"Horizons          : {selected_horizons}")
    print(f"Seeds             : {selected_seeds}")
    print(f"Expected units    : {len(expected_units)}")
    print(f"Already completed : {sum(u in ckpt.completed for u in expected_units)}")
    print()

    model_cache: dict[str, tuple[Any, list[str]]] = {}
    action_cache: dict[tuple[str, int, int], dict[str, Any]] = {}

    for heldout in selected_datasets:

        train_surface = surface[
            surface["dataset"] != heldout
        ].copy()

        model, features = build_meta_model(
            train_surface
        )

        model_cache[heldout] = (
            model,
            features,
        )

        for T in selected_horizons:

            for evaluation_seed in selected_seeds:

                selection = select_initial_action(
                    model,
                    features,
                    heldout,
                    meta,
                    T,
                    evaluation_seed,
                )

                action_cache[
                    (heldout, T, evaluation_seed)
                ] = selection

                sel_row = {
                    "unit_id": (
                        f"{heldout}|{T}|{evaluation_seed}"
                        f"|Meta-DART-U-Selection"
                    ),
                    "evaluation": "LODO",
                    "held_out_dataset": heldout,
                    "target_T": T,
                    "seed": evaluation_seed,
                    "initial_rate": float(
                        selection["rate_drop"]
                    ),
                    "initial_skip": float(
                        selection["skip_drop"]
                    ),
                    "predicted_reward": float(
                        selection["predicted_reward"]
                    ),
                }

                existing = pd.DataFrame()

                if SELECTION_CSV.exists():
                    existing = pd.read_csv(
                        SELECTION_CSV
                    )

                if (
                    existing.empty
                    or sel_row["unit_id"]
                    not in set(
                        existing["unit_id"].astype(str)
                    )
                ):
                    append_row(
                        SELECTION_CSV,
                        sel_row,
                    )

    for dataset in selected_datasets:
        X, y, expected_classes = load_dataset(dataset)
        print(f"\n[{dataset}] loaded: X={X.shape}, classes={expected_classes}")

        # Meta-DART-U selector metadata is already computed from
        # the exact X_train split for each dataset/seed.
        for T in selected_horizons:
            for seed in selected_seeds:
                selection = action_cache[(dataset, T, seed)]

                unit_id = f"{dataset}|{T}|{seed}|Meta-DART-U-Online"
                if unit_id in ckpt.completed:
                    print(f"[SKIP] {unit_id}")
                    continue

                print("\n" + "-" * 90)
                print(f"RUN  {unit_id}")
                print(
                    f"Initial prior: rate={selection['rate_drop']:.2f}, "
                    f"skip={selection['skip_drop']:.2f}, "
                    f"pred_R={selection['predicted_reward']:.6f}"
                )

                if T <= 0:
                    raise RuntimeError("Target horizon must be positive.")

                X_train, X_val, X_test, y_train, y_val, y_test = make_split(
                    X, y, seed
                )

                # Run exactly to the requested target horizon.  The shared
                # default config is copied so each unit remains isolated.
                import copy
                run_cfg = copy.deepcopy(cfg)
                run_cfg["dart"]["max_rounds"] = int(T)

                t0 = time.perf_counter()
                result = run_joint_online(
                    X_train=X_train,
                    y_train=y_train,
                    X_validation=X_val,
                    y_validation=y_val,
                    X_test=X_test,
                    y_test=y_test,
                    config=run_cfg,
                    seed=seed,
                    initial_rate=float(selection["rate_drop"]),
                    initial_skip=float(selection["skip_drop"]),
                )
                elapsed = time.perf_counter() - t0

                # --------------------------------------------------
                # Booster configuration audit trace.
                #
                # This is intentionally written AFTER the existing
                # runtime timer stops, so trace serialization does
                # not change the reported elapsed_seconds value.
                # --------------------------------------------------
                append_configuration_trace(
                    TRACE_CSV,
                    dataset=dataset,
                    target_T=int(T),
                    seed=int(seed),
                    chunk_history=result["chunk_history"],
                )

                metrics = result["metrics"]

                row = {
                    "unit_id": unit_id,
                    "evaluation": "LODO",
                    "policy": "Meta-DART-U-JointController",
                    "dataset": dataset,
                    "target_T": int(T),
                    "seed": int(seed),

                    # Selector output
                    "initial_rate": float(selection["rate_drop"]),
                    "initial_skip": float(selection["skip_drop"]),
                    "predicted_reward": float(selection["predicted_reward"]),

                    # Actual online result
                    "log_loss": float(metrics.get("log_loss", np.nan)),
                    "accuracy": float(metrics.get("accuracy", np.nan)),
                    "precision_weighted": float(metrics.get("precision_weighted", np.nan)),
                    "recall_weighted": float(metrics.get("recall_weighted", np.nan)),
                    "f1_weighted": float(metrics.get("f1_weighted", np.nan)),
                    "final_rate": float(result["final_rate"]),
                    "final_skip": float(result["final_skip"]),
                    "policy_changes": int(result["policy_changes"]),
                    "reward_updates": int(result["reward_updates"]),
                    "elapsed_seconds": float(elapsed),
                    "n_train": int(len(X_train)),
                    "n_validation": int(len(X_val)),
                    "n_test": int(len(X_test)),
                    "online_steps": int(T // run_cfg["dart"]["adapt_every"]),
                    "selected_action": f"{selection['rate_drop']:.2f}|{selection['skip_drop']:.2f}",
                }

                append_row(OUTPUT_CSV, row)
                ckpt.completed.add(unit_id)
                ckpt.save()

                print(
                    f"[DONE] log_loss={row['log_loss']:.6f} | "
                    f"accuracy={row['accuracy']:.6f} | "
                    f"final_rate={row['final_rate']:.2f} | "
                    f"time={elapsed:.2f}s"
                )

    compute_paired_summary()

    remaining = [u for u in expected_units if u not in ckpt.completed]
    print("\n" + "=" * 90)
    if remaining:
        print(f"RUN INCOMPLETE â€” remaining units: {len(remaining)}")
        print(f"Next command: python experiments\\meta_dart_u_online_lodo.py --resume")
    else:
        print("RUN COMPLETE â€” all requested online LODO units are finished.")
        print(f"Results     : {OUTPUT_CSV}")
        print(f"Selections  : {SELECTION_CSV}")
        print(f"Checkpoint  : {CHECKPOINT_JSON}")
    print("=" * 90)


if __name__ == "__main__":
    main()








