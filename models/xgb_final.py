"""
xgb_final.py
------------
Trains the final XGBoost models (regressor + classifier) on the last
walk-forward fold's training split and saves them to disk.

This is the model used by the prediction app (app.py).

Usage:
  python -m models.xgb_final
  python -m models.xgb_final --data data/processed/master_xxx.parquet
"""

import os
import sys
import glob
import json
import joblib
import argparse
import numpy as np
import pandas as pd
from collections import Counter
from xgboost import XGBRegressor, XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.logger import get_logger, log_pipeline_header
from configs.config   import PROCESSED_DIR, MODELS_DIR, SEED
from models.dataset   import walk_forward_splits, get_feature_cols, build_classifier_labels

logger = get_logger(__name__)

LEAKY_FEATURES = [
    "eps_surprise_pct",
    "eps_actual",
    "eps_estimate",
]

BEST_PARAMS_PATH  = os.path.join(MODELS_DIR, "xgb_best_params.json")
REGRESSOR_PATH    = os.path.join(MODELS_DIR, "xgb_final_regressor.pkl")
CLASSIFIER_PATH   = os.path.join(MODELS_DIR, "xgb_final_classifier.pkl")
FEATURE_COLS_PATH = os.path.join(MODELS_DIR, "xgb_feature_cols.json")
VAL_DATA_PATH     = os.path.join(MODELS_DIR, "xgb_val_data.parquet")


def load_xgb_params() -> dict:
    if os.path.exists(BEST_PARAMS_PATH):
        with open(BEST_PARAMS_PATH) as f:
            tuned = json.load(f)
        logger.info(f"Loaded tuned params from {BEST_PARAMS_PATH}")
        return {**tuned, "random_state": SEED, "n_jobs": 1, "verbosity": 0}
    logger.info("No tuned params found — using defaults.")
    return dict(
        n_estimators=750, learning_rate=0.011, max_depth=10,
        subsample=0.95, colsample_bytree=0.5, min_child_weight=4,
        gamma=0.92, reg_alpha=0.003, reg_lambda=0.042,
        random_state=SEED, n_jobs=1, verbosity=0,
    )


def train_final_model(df: pd.DataFrame):
    log_pipeline_header(logger, "TRAINING FINAL XGB MODEL")

    # Use the last walk-forward fold
    splits = list(walk_forward_splits(df))
    train_idx, val_idx = splits[-1]
    logger.info(f"Using last fold: train={len(train_idx)}, val={len(val_idx)}")

    structured_cols, nlp_cols = get_feature_cols(df)
    feature_cols = [c for c in structured_cols + nlp_cols if c not in LEAKY_FEATURES]

    X_train = df.loc[train_idx, feature_cols].fillna(0).values
    X_val   = df.loc[val_idx,   feature_cols].fillna(0).values
    y_reg_train = df.loc[train_idx, "target_return"].values
    y_reg_val   = df.loc[val_idx,   "target_return"].values

    cls_labels  = build_classifier_labels(df)
    y_cls_train = cls_labels.loc[train_idx].values
    y_cls_val   = cls_labels.loc[val_idx].values

    params = load_xgb_params()

    # ── Regressor ──────────────────────────────────────────────────────────────
    logger.info("Training regressor...")
    reg = XGBRegressor(**params)
    reg.fit(X_train, y_reg_train, eval_set=[(X_val, y_reg_val)], verbose=False)
    joblib.dump(reg, REGRESSOR_PATH)
    logger.info(f"Regressor saved: {REGRESSOR_PATH}")

    # ── Classifier ─────────────────────────────────────────────────────────────
    logger.info("Training classifier...")
    counts = Counter(y_cls_train)
    total  = len(y_cls_train)
    sample_weights = np.array([total / (3 * counts[y]) for y in y_cls_train])

    cls = XGBClassifier(
        **params,
        num_class=3,
        objective="multi:softprob",
        eval_metric="mlogloss",
    )
    cls.fit(
        X_train, y_cls_train,
        sample_weight=sample_weights,
        eval_set=[(X_val, y_cls_val)],
        verbose=False,
    )
    joblib.dump(cls, CLASSIFIER_PATH)
    logger.info(f"Classifier saved: {CLASSIFIER_PATH}")

    # ── Save feature cols and val data for the app ─────────────────────────────
    with open(FEATURE_COLS_PATH, "w") as f:
        json.dump(feature_cols, f)
    logger.info(f"Feature cols saved: {FEATURE_COLS_PATH}")

    val_df = df.loc[val_idx].copy()
    val_df["predicted_return"]   = reg.predict(X_val)
    val_df["predicted_class"]    = cls.predict(X_val)
    probs = cls.predict_proba(X_val)
    val_df["prob_miss"]   = probs[:, 0]
    val_df["prob_inline"] = probs[:, 1]
    val_df["prob_beat"]   = probs[:, 2]
    val_df["actual_class"] = y_cls_val
    val_df.to_parquet(VAL_DATA_PATH)
    logger.info(f"Val data with predictions saved: {VAL_DATA_PATH}")

    logger.info("Done. Models ready for prediction app.")
    return reg, cls, feature_cols, val_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=None)
    args = parser.parse_args()

    if args.data:
        df = pd.read_parquet(args.data)
    else:
        files = sorted(glob.glob(os.path.join(PROCESSED_DIR, "master_*.parquet")))
        if not files:
            logger.error("No master parquet found.")
            sys.exit(1)
        df = pd.read_parquet(files[-1])
        logger.info(f"Loaded: {files[-1]} ({len(df)} rows)")

    train_final_model(df)
