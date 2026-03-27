"""
xgb_tuner.py
------------
Optuna hyperparameter search for XGBoost walk-forward baseline.

Optimises mean Information Coefficient (IC) across all walk-forward folds.
Uses TPE sampler + Successive Halving pruner (prunes bad trials after
reporting IC at each fold).

Usage:
  python -m models.xgb_tuner                          # 50 trials, latest parquet
  python -m models.xgb_tuner --trials 30              # quick run
  python -m models.xgb_tuner --data path/to/file.parquet
"""

import os
import sys
import glob
import json
import argparse
import numpy as np
import pandas as pd
from collections import Counter

import optuna
from optuna.samplers import TPESampler
from optuna.pruners  import SuccessiveHalvingPruner
optuna.logging.set_verbosity(optuna.logging.WARNING)

from xgboost import XGBRegressor, XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.logger import get_logger, log_pipeline_header
from configs.config   import PROCESSED_DIR, MODELS_DIR, SEED
from models.dataset   import walk_forward_splits, get_feature_cols, build_classifier_labels
from models.evaluate  import information_coefficient

logger = get_logger(__name__)

MIN_TRAIN_SAMPLES = 200
MIN_VAL_SAMPLES   = 50

LEAKY_FEATURES = [
    "eps_surprise_pct",
    "eps_actual",
    "eps_estimate",
]

BEST_PARAMS_PATH = os.path.join(MODELS_DIR, "xgb_best_params.json")
STUDY_DB_PATH    = os.path.join(MODELS_DIR, "xgb_optuna_study.db")


# ── Hyperparameter space ───────────────────────────────────────────────────────

def sample_params(trial: optuna.Trial) -> dict:
    return {
        "n_estimators"     : trial.suggest_int("n_estimators", 100, 1000, step=50),
        "learning_rate"    : trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth"        : trial.suggest_int("max_depth", 3, 10),
        "subsample"        : trial.suggest_float("subsample", 0.5, 1.0, step=0.05),
        "colsample_bytree" : trial.suggest_float("colsample_bytree", 0.4, 1.0, step=0.05),
        "min_child_weight" : trial.suggest_int("min_child_weight", 1, 20),
        "gamma"            : trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha"        : trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda"       : trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
    }


# ── Single fold evaluation ────────────────────────────────────────────────────

def eval_fold(df, train_idx, val_idx, params: dict) -> float:
    structured_cols, nlp_cols = get_feature_cols(df)
    feature_cols = [c for c in structured_cols + nlp_cols if c not in LEAKY_FEATURES]

    X_train = df.loc[train_idx, feature_cols].fillna(0).values
    X_val   = df.loc[val_idx,   feature_cols].fillna(0).values
    y_train = df.loc[train_idx, "target_return"].values
    y_val   = df.loc[val_idx,   "target_return"].values

    xgb_params = {
        **params,
        "random_state": SEED,
        "n_jobs"      : 1,
        "verbosity"   : 0,
    }

    reg = XGBRegressor(**xgb_params)
    reg.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    pred = reg.predict(X_val)

    return information_coefficient(pred, y_val)


# ── Optuna objective ──────────────────────────────────────────────────────────

def objective(trial: optuna.Trial, df: pd.DataFrame) -> float:
    params = sample_params(trial)

    splits   = list(walk_forward_splits(df))
    fold_ics = []

    for fold_num, (train_idx, val_idx) in enumerate(splits, start=1):
        if len(train_idx) < MIN_TRAIN_SAMPLES or len(val_idx) < MIN_VAL_SAMPLES:
            continue

        try:
            ic = eval_fold(df, train_idx, val_idx, params)
        except Exception as e:
            logger.warning(f"Trial {trial.number} fold {fold_num} failed: {e}")
            ic = 0.0

        fold_ics.append(ic)

        # Report intermediate value for pruning after each fold
        trial.report(float(np.mean(fold_ics)), step=fold_num)
        if trial.should_prune():
            logger.info(
                f"Trial {trial.number} pruned at fold {fold_num} "
                f"(mean IC={np.mean(fold_ics):.4f})"
            )
            raise optuna.exceptions.TrialPruned()

    return float(np.mean(fold_ics)) if fold_ics else 0.0


# ── Study ─────────────────────────────────────────────────────────────────────

def build_study() -> optuna.Study:
    storage_url = f"sqlite:///{STUDY_DB_PATH}"
    sampler = TPESampler(seed=SEED, n_startup_trials=10, multivariate=True)
    pruner  = SuccessiveHalvingPruner(
        min_resource=3,
        reduction_factor=3,
        min_early_stopping_rate=0,
    )
    study = optuna.create_study(
        study_name     = "xgb_tuning",
        storage        = storage_url,
        sampler        = sampler,
        pruner         = pruner,
        direction      = "maximize",
        load_if_exists = True,
    )
    logger.info(
        f"Study: xgb_tuning | storage: {storage_url} | "
        f"existing trials: {len(study.trials)}"
    )
    return study


# ── Master tuning run ─────────────────────────────────────────────────────────

def run_xgb_tuning(df: pd.DataFrame, n_trials: int = 50) -> dict:
    log_pipeline_header(logger, "XGB HYPERPARAMETER TUNING")

    study = build_study()

    study.optimize(
        lambda trial: objective(trial, df),
        n_trials       = n_trials,
        gc_after_trial = True,
        show_progress_bar = False,
    )

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned    = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]

    logger.info("=" * 60)
    logger.info("TUNING COMPLETE")
    logger.info(f"  Total trials  : {len(study.trials)}")
    logger.info(f"  Completed     : {len(completed)}")
    logger.info(f"  Pruned        : {len(pruned)}")

    if not completed:
        logger.error("No completed trials.")
        return {}

    logger.info(f"  Best IC       : {study.best_value:.5f}")
    logger.info(f"  Best trial    : #{study.best_trial.number}")
    logger.info("  Best params:")
    for k, v in study.best_params.items():
        logger.info(f"    {k:<25} {v}")
    logger.info("=" * 60)

    # Hyperparameter importance
    try:
        importance = optuna.importance.get_param_importances(study)
        logger.info("Hyperparameter importance:")
        for param, score in sorted(importance.items(), key=lambda x: x[1], reverse=True):
            bar = "█" * int(score * 40)
            logger.info(f"  {param:<25} {score:.4f}  {bar}")
    except Exception as e:
        logger.warning(f"Could not compute hparam importance: {e}")

    # Save best params
    with open(BEST_PARAMS_PATH, "w") as f:
        json.dump(study.best_params, f, indent=2)
    logger.info(f"Best params saved: {BEST_PARAMS_PATH}")

    return study.best_params


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XGBoost hyperparameter tuning")
    parser.add_argument("--trials", type=int, default=50, help="Number of Optuna trials")
    parser.add_argument("--data",   type=str, default=None, help="Path to master parquet")
    args = parser.parse_args()

    if args.data:
        df = pd.read_parquet(args.data)
    else:
        files = sorted(glob.glob(os.path.join(PROCESSED_DIR, "master_*.parquet")))
        if not files:
            logger.error("No master parquet found. Run pipeline.py first.")
            sys.exit(1)
        df = pd.read_parquet(files[-1])
        logger.info(f"Loaded: {files[-1]} ({len(df)} rows)")

    best = run_xgb_tuning(df, n_trials=args.trials)

    print("\nBest XGBoost params:")
    for k, v in best.items():
        print(f"  {k:<25} {v}")
