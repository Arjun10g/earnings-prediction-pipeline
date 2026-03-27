"""
xgb_baseline.py
---------------
Walk-forward XGBoost evaluation — no transformer, no tuning overhead.

Runs XGBoost regression + classification across all walk-forward folds
with sufficient data, then summarises performance and feature importance.

Usage:
  python -m models.xgb_baseline
  python -m models.xgb_baseline --data data/processed/master_xxx.parquet
"""

import os
import sys
import glob
import json
import argparse
import numpy as np
import pandas as pd
from collections import Counter
from xgboost import XGBRegressor, XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.logger import get_logger, log_pipeline_header
from configs.config   import PROCESSED_DIR, MODELS_DIR, SEED
from models.dataset   import walk_forward_splits, get_feature_cols, build_classifier_labels
from models.evaluate  import information_coefficient, compute_hit_rate, compute_long_short_returns

logger = get_logger(__name__)

MIN_TRAIN_SAMPLES = 200
MIN_VAL_SAMPLES   = 50

# These columns leak the classification label (label = f(eps_surprise_pct))
# or can be used to reconstruct it, so they must be excluded from features.
LEAKY_FEATURES = [
    "eps_surprise_pct",   # IS the classification label
    "eps_actual",         # used to compute eps_surprise_pct
    "eps_estimate",       # used to compute eps_surprise_pct
]

_BEST_PARAMS_PATH = os.path.join(MODELS_DIR, "xgb_best_params.json")

def _load_xgb_params() -> dict:
    """Load tuned params from xgb_best_params.json if available, else use defaults."""
    if os.path.exists(_BEST_PARAMS_PATH):
        with open(_BEST_PARAMS_PATH) as f:
            tuned = json.load(f)
        logger.info(f"Loaded tuned XGB params from {_BEST_PARAMS_PATH}")
        return {**tuned, "random_state": SEED, "n_jobs": 1, "verbosity": 0}
    logger.info("No tuned params found — using defaults.")
    return dict(
        n_estimators     = 500,
        learning_rate    = 0.05,
        max_depth        = 6,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        reg_alpha        = 0.1,
        reg_lambda       = 1.0,
        random_state     = SEED,
        n_jobs           = 1,
        verbosity        = 0,
    )

XGB_PARAMS = _load_xgb_params()


def train_fold(
    df        : pd.DataFrame,
    train_idx : pd.Index,
    val_idx   : pd.Index,
    fold_num  : int,
) -> dict:
    structured_cols, nlp_cols = get_feature_cols(df)
    feature_cols = [c for c in structured_cols + nlp_cols if c not in LEAKY_FEATURES]

    X_train = df.loc[train_idx, feature_cols].fillna(0).values
    X_val   = df.loc[val_idx,   feature_cols].fillna(0).values
    y_reg_train = df.loc[train_idx, "target_return"].values
    y_reg_val   = df.loc[val_idx,   "target_return"].values

    cls_labels  = build_classifier_labels(df)
    y_cls_train = cls_labels.loc[train_idx].values
    y_cls_val   = cls_labels.loc[val_idx].values

    # ── Regression ─────────────────────────────────────────────────────────────
    reg = XGBRegressor(**XGB_PARAMS)
    reg.fit(X_train, y_reg_train, eval_set=[(X_val, y_reg_val)], verbose=False)
    reg_pred = reg.predict(X_val)

    # ── Classification ─────────────────────────────────────────────────────────
    counts = Counter(y_cls_train)
    total  = len(y_cls_train)
    sample_weights = np.array([total / (3 * counts[y]) for y in y_cls_train])

    cls = XGBClassifier(
        **XGB_PARAMS,
        num_class   = 3,
        objective   = "multi:softprob",
        eval_metric = "mlogloss",
    )
    cls.fit(
        X_train, y_cls_train,
        sample_weight = sample_weights,
        eval_set      = [(X_val, y_cls_val)],
        verbose       = False,
    )
    cls_pred  = cls.predict(X_val)
    cls_probs = cls.predict_proba(X_val)

    # ── Metrics ────────────────────────────────────────────────────────────────
    ic     = information_coefficient(reg_pred, y_reg_val)
    mae    = float(np.mean(np.abs(reg_pred - y_reg_val)))
    acc    = float(np.mean(cls_pred == y_cls_val))
    hit    = compute_hit_rate(reg_pred, y_reg_val)
    ls     = compute_long_short_returns(reg_pred, y_reg_val)

    class_names = {0: "miss", 1: "inline", 2: "beat"}
    per_class   = {}
    for idx, name in class_names.items():
        mask = y_cls_val == idx
        if mask.sum() > 0:
            per_class[f"acc_{name}"] = float(np.mean(cls_pred[mask] == y_cls_val[mask]))
            per_class[f"n_{name}"]   = int(mask.sum())

    confusion = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_cls_val, cls_pred):
        confusion[int(t), int(p)] += 1

    # Feature importance from regression model
    fi = pd.DataFrame({
        "feature"   : feature_cols,
        "importance": reg.feature_importances_,
    }).sort_values("importance", ascending=False)

    logger.info(
        f"  Fold {fold_num} | IC={ic:.4f}  MAE={mae:.4f}  "
        f"acc={acc:.4f}  hit={hit:.4f}  L/S spread={ls['ls_spread']:.4f}%"
    )
    logger.info(f"  Confusion (rows=actual, cols=pred): miss/inline/beat")
    for i, row_label in enumerate(["miss  ", "inline", "beat  "]):
        logger.info(f"    {row_label}  {confusion[i]}")

    return {
        "fold"              : fold_num,
        "n_train"           : len(train_idx),
        "n_val"             : len(val_idx),
        "ic"                : ic,
        "mae"               : mae,
        "cls_acc"           : acc,
        "hit_rate"          : hit,
        "ls_sharpe"         : ls["ls_sharpe"],
        "ls_spread"         : ls["ls_spread"],
        "long_ret"          : ls["long_return"],
        "short_ret"         : ls["short_return"],
        "confusion"         : confusion.tolist(),
        "feature_importance": fi.to_dict("records"),
        **per_class,
    }


def run_xgb_walk_forward(df: pd.DataFrame) -> pd.DataFrame:
    log_pipeline_header(logger, "XGB WALK-FORWARD BASELINE")

    splits      = list(walk_forward_splits(df))
    all_results = []

    for fold_num, (train_idx, val_idx) in enumerate(splits, start=1):
        n_train, n_val = len(train_idx), len(val_idx)
        if n_train < MIN_TRAIN_SAMPLES or n_val < MIN_VAL_SAMPLES:
            logger.info(f"Fold {fold_num}: train={n_train}, val={n_val} — skipping (too small)")
            continue

        logger.info(f"\nFold {fold_num}/{len(splits)} — train={n_train}, val={n_val}")
        result = train_fold(df, train_idx, val_idx, fold_num)
        all_results.append(result)

    if not all_results:
        logger.error("No folds produced results.")
        return pd.DataFrame()

    results_df = pd.DataFrame(all_results)

    # ── Summary ────────────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    for m in ["ic", "mae", "cls_acc", "hit_rate", "ls_sharpe", "ls_spread"]:
        s = results_df[m]
        logger.info(f"  {m:<15}: mean={s.mean():.4f}  std={s.std():.4f}  min={s.min():.4f}  max={s.max():.4f}")

    # ── Aggregate feature importance ───────────────────────────────────────────
    records = []
    for fi_list in results_df["feature_importance"]:
        records.extend(fi_list)
    fi_df = (
        pd.DataFrame(records)
        .groupby("feature")["importance"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )
    logger.info("\nTop 20 features (mean importance across folds):")
    for _, row in fi_df.head(20).iterrows():
        bar = "█" * int(row["importance"] * 400)
        logger.info(f"  {row['feature']:<45} {row['importance']:.4f}  {bar}")

    # Save
    save_path = os.path.join(MODELS_DIR, "xgb_walk_forward_results.csv")
    results_df.drop(columns=["feature_importance", "confusion"], errors="ignore").to_csv(save_path, index=False)
    logger.info(f"\nResults saved: {save_path}")

    return results_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XGBoost walk-forward baseline")
    parser.add_argument("--data", type=str, default=None)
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

    results = run_xgb_walk_forward(df)

    if not results.empty:
        cols = [c for c in ["fold", "n_train", "n_val", "ic", "mae", "cls_acc", "hit_rate", "ls_sharpe", "ls_spread"]
                if c in results.columns]
        print("\nPer-fold results:")
        print(results[cols].to_string(index=False))
