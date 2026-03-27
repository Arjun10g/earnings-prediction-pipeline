"""
evaluate.py
-----------
Model evaluation, XGBoost baseline, and interpretability metrics.

Three responsibilities:
  1. Evaluate trained EarningsModel on a held-out test set
     — IC, Sharpe, MAE, accuracy, per-class breakdown

  2. Run XGBoost baseline on the same feature set
     — direct apples-to-apples comparison

  3. Compute SHAP values for feature attribution
     — which features drove each prediction

Usage:
  from models.evaluate import evaluate_model, run_xgboost_baseline
  results = evaluate_model(model, test_ds, df_test, device)
  xgb_results = run_xgboost_baseline(df, train_idx, test_idx)
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.logger import get_logger, log_pipeline_header
from configs.config   import MODELS_DIR, SEED
from models.dataset   import (
    EarningsDataset,
    get_feature_cols,
    build_datasets,
    walk_forward_splits,
)
from models.architecture import EarningsModel
from models.trainer      import (
    information_coefficient,
    compute_epoch_metrics,
    get_device,
)

logger = get_logger(__name__)


# ── Prediction ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict(
    model  : EarningsModel,
    dataset: EarningsDataset,
    device : str,
    batch_size: int = 256,
) -> dict:
    """
    Runs inference on a dataset.
    Returns dict with reg_pred, cls_pred, cls_probs, cls_true, reg_true.
    """
    model.eval()
    model.to(device)

    loader = DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = 0,
    )

    all_reg_pred  = []
    all_cls_logits = []
    all_reg_true  = []
    all_cls_true  = []

    for batch in loader:
        structured = batch["structured"].to(device)
        nlp        = batch["nlp"].to(device)

        reg_pred, cls_logits = model(structured, nlp)

        all_reg_pred.extend(reg_pred.cpu().numpy())
        all_cls_logits.extend(cls_logits.cpu().numpy())
        all_reg_true.extend(batch["target_reg"].numpy())
        all_cls_true.extend(batch["target_cls"].numpy())

    reg_pred    = np.array(all_reg_pred)
    cls_logits  = np.array(all_cls_logits)
    cls_probs   = torch.softmax(
        torch.tensor(cls_logits), dim=-1
    ).numpy()
    cls_pred    = cls_probs.argmax(axis=-1)

    return {
        "reg_pred"  : reg_pred,
        "cls_pred"  : cls_pred,
        "cls_probs" : cls_probs,
        "reg_true"  : np.array(all_reg_true),
        "cls_true"  : np.array(all_cls_true),
    }


# ── Financial metrics ──────────────────────────────────────────────────────────

def compute_sharpe(
    returns    : np.ndarray,
    annualise  : bool = True,
) -> float:
    """
    Computes annualised Sharpe ratio of a return series.
    Assumes 252 trading days per year, 5-day holding period
    → ~50 periods per year.
    """
    if len(returns) < 2:
        return 0.0
    mean = np.mean(returns)
    std  = np.std(returns, ddof=1)
    if std < 1e-8:
        return 0.0
    sharpe = mean / std
    if annualise:
        sharpe *= np.sqrt(50)   # 252 / 5 holding periods per year
    return float(sharpe)


def compute_hit_rate(
    pred_returns  : np.ndarray,
    actual_returns: np.ndarray,
) -> float:
    """
    Fraction of predictions where the sign of predicted return
    matches the sign of actual return.
    A random model scores ~0.5, meaningful signal is >0.55.
    """
    correct = np.sign(pred_returns) == np.sign(actual_returns)
    return float(np.mean(correct))


def compute_long_short_returns(
    pred_returns  : np.ndarray,
    actual_returns: np.ndarray,
    top_pct       : float = 0.2,
) -> dict:
    """
    Simulates a simple long/short portfolio:
      Long  top_pct of predicted returns
      Short bottom top_pct of predicted returns

    Returns mean long return, mean short return,
    long-short spread, and annualised Sharpe of the spread.
    """
    n         = len(pred_returns)
    n_side    = max(1, int(n * top_pct))

    sorted_idx = np.argsort(pred_returns)
    short_idx  = sorted_idx[:n_side]
    long_idx   = sorted_idx[-n_side:]

    long_ret   = float(np.mean(actual_returns[long_idx]))
    short_ret  = float(np.mean(actual_returns[short_idx]))
    spread     = long_ret - short_ret

    # Sharpe of the spread across the full series
    long_series  = actual_returns[long_idx]
    short_series = actual_returns[short_idx]
    spread_series = long_series - short_series[:len(long_series)]
    sharpe        = compute_sharpe(spread_series)

    return {
        "long_return"  : long_ret,
        "short_return" : short_ret,
        "ls_spread"    : spread,
        "ls_sharpe"    : sharpe,
    }


# ── Full model evaluation ──────────────────────────────────────────────────────

def evaluate_model(
    model    : EarningsModel,
    dataset  : EarningsDataset,
    df_test  : pd.DataFrame,
    device   : str,
    label    : str = "test",
) -> dict:
    """
    Full evaluation of a trained EarningsModel on a held-out set.

    Computes:
      - Information coefficient (Spearman rank correlation)
      - MAE on return prediction
      - Classification accuracy (overall + per class)
      - Hit rate (sign accuracy)
      - Long/short portfolio Sharpe and spread
      - Confusion matrix

    Args:
        model   : trained EarningsModel
        dataset : EarningsDataset for the test set
        df_test : raw DataFrame for the test set (for context)
        device  : compute device
        label   : label for logging ("test", "val", "fold_3", etc.)

    Returns:
        dict of all metrics
    """
    logger.info(f"Evaluating model on {label} set ({len(dataset)} samples)...")

    preds = predict(model, dataset, device)

    reg_pred   = preds["reg_pred"]
    cls_pred   = preds["cls_pred"]
    cls_probs  = preds["cls_probs"]
    reg_true   = preds["reg_true"]
    cls_true   = preds["cls_true"]

    # ── Core metrics ──────────────────────────────────────────────────────────
    ic      = information_coefficient(reg_pred, reg_true)
    mae     = float(np.mean(np.abs(reg_pred - reg_true)))
    acc     = float(np.mean(cls_pred == cls_true))
    hit     = compute_hit_rate(reg_pred, reg_true)

    # ── Long-short portfolio ───────────────────────────────────────────────────
    ls = compute_long_short_returns(reg_pred, reg_true)

    # ── Per-class accuracy ────────────────────────────────────────────────────
    class_names = {0: "miss", 1: "inline", 2: "beat"}
    per_class   = {}
    for cls_idx, name in class_names.items():
        mask = cls_true == cls_idx
        if mask.sum() > 0:
            per_class[f"acc_{name}"] = float(
                np.mean(cls_pred[mask] == cls_true[mask])
            )
            per_class[f"n_{name}"]   = int(mask.sum())

    # ── Confusion matrix ──────────────────────────────────────────────────────
    confusion = np.zeros((3, 3), dtype=int)
    for t, p in zip(cls_true, cls_pred):
        confusion[int(t), int(p)] += 1

    # ── Mean predicted return by predicted class ───────────────────────────────
    for cls_idx, name in class_names.items():
        mask = cls_pred == cls_idx
        if mask.sum() > 0:
            per_class[f"mean_actual_ret_{name}"] = float(
                np.mean(reg_true[mask])
            )

    results = {
        "label"     : label,
        "n_samples" : len(reg_pred),
        "ic"        : ic,
        "mae"       : mae,
        "cls_acc"   : acc,
        "hit_rate"  : hit,
        "ls_sharpe" : ls["ls_sharpe"],
        "ls_spread" : ls["ls_spread"],
        "long_ret"  : ls["long_return"],
        "short_ret" : ls["short_return"],
        "confusion" : confusion.tolist(),
        **per_class,
    }

    # ── Log summary ───────────────────────────────────────────────────────────
    logger.info(f"  {label} results:")
    logger.info(f"    IC           : {ic:.4f}")
    logger.info(f"    MAE          : {mae:.4f}")
    logger.info(f"    Cls accuracy : {acc:.4f}")
    logger.info(f"    Hit rate     : {hit:.4f}")
    logger.info(f"    L/S Sharpe   : {ls['ls_sharpe']:.4f}")
    logger.info(f"    L/S spread   : {ls['ls_spread']:.4f}%")
    logger.info(f"    Confusion matrix (rows=actual, cols=pred):")
    logger.info(f"      {confusion[0]}  [miss]")
    logger.info(f"      {confusion[1]}  [in-line]")
    logger.info(f"      {confusion[2]}  [beat]")

    return results


# ── XGBoost baseline ───────────────────────────────────────────────────────────

def run_xgboost_baseline(
    df         : pd.DataFrame,
    train_idx  : pd.Index,
    test_idx   : pd.Index,
    label      : str = "test",
) -> dict:
    """
    Trains and evaluates an XGBoost model on the same feature set
    as the neural network — direct apples-to-apples comparison.

    Uses the same structured + NLP features but concatenated flat
    (no transformer, no cross-attention — simple additive tree model).

    Two tasks:
      - Regression  : XGBRegressor  → predict 5-day return
      - Classifier  : XGBClassifier → predict beat/in-line/miss

    Returns dict of metrics matching evaluate_model() output format.
    """
    try:
        from xgboost import XGBRegressor, XGBClassifier
    except ImportError:
        logger.error("XGBoost not installed. Run: pip install xgboost")
        return {}

    logger.info(f"Running XGBoost baseline on {label} set...")

    structured_cols, nlp_cols = get_feature_cols(df)
    all_feature_cols          = structured_cols + nlp_cols

    # Build feature matrices
    X_train = df.loc[train_idx, all_feature_cols].fillna(0).values
    X_test  = df.loc[test_idx,  all_feature_cols].fillna(0).values
    y_reg_train = df.loc[train_idx, "target_return"].values
    y_reg_test  = df.loc[test_idx,  "target_return"].values

    # Build classifier labels
    from models.dataset import build_classifier_labels
    cls_labels      = build_classifier_labels(df)
    y_cls_train     = cls_labels.loc[train_idx].values
    y_cls_test      = cls_labels.loc[test_idx].values

    # ── Regression ────────────────────────────────────────────────────────────
    xgb_reg = XGBRegressor(
        n_estimators      = 500,
        learning_rate     = 0.05,
        max_depth         = 6,
        subsample         = 0.8,
        colsample_bytree  = 0.8,
        reg_alpha         = 0.1,
        reg_lambda        = 1.0,
        random_state      = SEED,
        n_jobs            = -1,
        verbosity         = 0,
    )
    xgb_reg.fit(
        X_train, y_reg_train,
        eval_set        = [(X_test, y_reg_test)],
        verbose         = False,
    )
    reg_pred = xgb_reg.predict(X_test)

    # ── Classifier ────────────────────────────────────────────────────────────
    # Compute class weights for imbalanced classes
    from collections import Counter
    counts      = Counter(y_cls_train)
    total       = len(y_cls_train)
    cls_weights = {
        cls: total / (3 * cnt)
        for cls, cnt in counts.items()
    }
    sample_weights = np.array([cls_weights[y] for y in y_cls_train])

    xgb_cls = XGBClassifier(
        n_estimators      = 500,
        learning_rate     = 0.05,
        max_depth         = 6,
        subsample         = 0.8,
        colsample_bytree  = 0.8,
        reg_alpha         = 0.1,
        reg_lambda        = 1.0,
        random_state      = SEED,
        n_jobs            = -1,
        verbosity         = 0,
        num_class         = 3,
        objective         = "multi:softprob",
        eval_metric       = "mlogloss",
    )
    xgb_cls.fit(
        X_train, y_cls_train,
        sample_weight   = sample_weights,
        eval_set        = [(X_test, y_cls_test)],
        verbose         = False,
    )
    cls_pred  = xgb_cls.predict(X_test)
    cls_probs = xgb_cls.predict_proba(X_test)

    # ── Metrics ───────────────────────────────────────────────────────────────
    ic      = information_coefficient(reg_pred, y_reg_test)
    mae     = float(np.mean(np.abs(reg_pred - y_reg_test)))
    acc     = float(np.mean(cls_pred == y_cls_test))
    hit     = compute_hit_rate(reg_pred, y_reg_test)
    ls      = compute_long_short_returns(reg_pred, y_reg_test)

    class_names = {0: "miss", 1: "inline", 2: "beat"}
    per_class   = {}
    for cls_idx, name in class_names.items():
        mask = y_cls_test == cls_idx
        if mask.sum() > 0:
            per_class[f"acc_{name}"] = float(
                np.mean(cls_pred[mask] == y_cls_test[mask])
            )
            per_class[f"n_{name}"]   = int(mask.sum())

    confusion = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_cls_test, cls_pred):
        confusion[int(t), int(p)] += 1

    results = {
        "label"     : f"xgb_{label}",
        "n_samples" : len(reg_pred),
        "ic"        : ic,
        "mae"       : mae,
        "cls_acc"   : acc,
        "hit_rate"  : hit,
        "ls_sharpe" : ls["ls_sharpe"],
        "ls_spread" : ls["ls_spread"],
        "long_ret"  : ls["long_return"],
        "short_ret" : ls["short_return"],
        "confusion" : confusion.tolist(),
        **per_class,
    }

    logger.info(f"  XGBoost baseline ({label}):")
    logger.info(f"    IC           : {ic:.4f}")
    logger.info(f"    MAE          : {mae:.4f}")
    logger.info(f"    Cls accuracy : {acc:.4f}")
    logger.info(f"    Hit rate     : {hit:.4f}")
    logger.info(f"    L/S Sharpe   : {ls['ls_sharpe']:.4f}")
    logger.info(f"    L/S spread   : {ls['ls_spread']:.4f}%")

    # ── Feature importance ─────────────────────────────────────────────────────
    importance_df = pd.DataFrame({
        "feature"   : all_feature_cols,
        "importance": xgb_reg.feature_importances_,
    }).sort_values("importance", ascending=False)

    logger.info("  Top 10 XGBoost features (regression):")
    for _, row in importance_df.head(10).iterrows():
        bar = "█" * int(row["importance"] * 200)
        logger.info(f"    {row['feature']:<40} {row['importance']:.4f}  {bar}")

    results["feature_importance"] = importance_df.to_dict("records")

    return results


# ── SHAP feature attribution ───────────────────────────────────────────────────

def compute_shap_values(
    model        : EarningsModel,
    dataset      : EarningsDataset,
    structured_cols: list[str],
    nlp_cols     : list[str],
    device       : str,
    n_background : int = 100,
    n_explain    : int = 200,
) -> dict:
    """
    Computes SHAP values for the regression head using KernelSHAP.

    KernelSHAP treats the model as a black box — no gradients needed.
    Slower than DeepSHAP but works with any model architecture
    including our cross-attention fusion.

    Args:
        model          : trained EarningsModel
        dataset        : EarningsDataset to explain
        structured_cols: list of structured feature names
        nlp_cols       : list of NLP feature names
        device         : compute device
        n_background   : number of background samples for KernelSHAP
        n_explain      : number of samples to explain

    Returns:
        dict with shap_values array and feature names
    """
    try:
        import shap
    except ImportError:
        logger.warning(
            "SHAP not installed. Run: pip install shap. "
            "Skipping SHAP computation."
        )
        return {}

    logger.info(
        f"Computing SHAP values — "
        f"{n_background} background, {n_explain} explained..."
    )

    all_feature_cols = structured_cols + nlp_cols

    # Extract full feature matrix from dataset
    structured_arr = dataset.structured.numpy()
    nlp_arr        = dataset.nlp.numpy()
    X_all          = np.concatenate([structured_arr, nlp_arr], axis=1)

    X_background = X_all[:n_background]
    X_explain    = X_all[:n_explain]

    # Model wrapper — takes concatenated features, returns reg prediction
    def model_predict(X: np.ndarray) -> np.ndarray:
        model.eval()
        results = []
        batch_size = 64

        for start in range(0, len(X), batch_size):
            batch     = X[start: start + batch_size]
            n_struct  = len(structured_cols)
            s         = torch.tensor(
                batch[:, :n_struct], dtype=torch.float32
            ).to(device)
            n         = torch.tensor(
                batch[:, n_struct:], dtype=torch.float32
            ).to(device)

            with torch.no_grad():
                reg_pred, _ = model(s, n)

            results.extend(reg_pred.cpu().numpy())

        return np.array(results)

    explainer   = shap.KernelExplainer(
        model_predict,
        X_background,
    )
    shap_values = explainer.shap_values(X_explain, nsamples=100)

    # Mean absolute SHAP per feature
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature"    : all_feature_cols,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False)

    logger.info("Top 10 features by mean |SHAP|:")
    for _, row in importance_df.head(10).iterrows():
        bar = "█" * int(row["mean_abs_shap"] * 100)
        logger.info(
            f"  {row['feature']:<40} "
            f"{row['mean_abs_shap']:.4f}  {bar}"
        )

    return {
        "shap_values"     : shap_values,
        "feature_names"   : all_feature_cols,
        "importance_df"   : importance_df,
    }


# ── Walk-forward evaluation ────────────────────────────────────────────────────

def evaluate_walk_forward(
    df         : pd.DataFrame,
    config     : dict = None,
    device     : str  = None,
    run_xgb    : bool = True,
    run_shap   : bool = False,
) -> pd.DataFrame:
    """
    Trains and evaluates across all walk-forward folds.
    Returns a DataFrame with one row per fold per model type
    (transformer vs xgboost baseline).

    This is the primary evaluation entry point — use this to
    get a full picture of model performance across time.
    """
    from models.trainer      import train
    from models.architecture import build_model

    log_pipeline_header(logger, "WALK-FORWARD EVALUATION")

    if device is None:
        device = get_device()

    if config is None:
        from configs.model_config import load_model_config
        config = load_model_config()

    all_results = []
    splits      = list(walk_forward_splits(df))

    if not splits:
        logger.error("No valid walk-forward splits.")
        return pd.DataFrame()

    for fold_num, (train_idx, val_idx) in enumerate(splits, start=1):
        logger.info(f"\n{'='*50}")
        logger.info(f"FOLD {fold_num}/{len(splits)}")
        logger.info(f"{'='*50}")

        # Build datasets
        train_ds, val_ds, _, scaler, structured_cols, nlp_cols = build_datasets(
            df        = df,
            train_idx = train_idx,
            val_idx   = val_idx,
        )

        # ── Transformer ───────────────────────────────────────────────────────
        model = build_model(
            n_structured = len(structured_cols),
            n_nlp        = len(nlp_cols),
            config       = config,
            device       = device,
        )

        train(
            model    = model,
            train_ds = train_ds,
            val_ds   = val_ds,
            config   = config,
            device   = device,
            fold     = fold_num,
        )

        transformer_results = evaluate_model(
            model   = model,
            dataset = val_ds,
            df_test = df.loc[val_idx],
            device  = device,
            label   = f"fold_{fold_num}",
        )
        transformer_results["fold"]       = fold_num
        transformer_results["model_type"] = "transformer"
        all_results.append(transformer_results)

        # ── XGBoost baseline ──────────────────────────────────────────────────
        if run_xgb:
            xgb_results = run_xgboost_baseline(
                df        = df,
                train_idx = train_idx,
                test_idx  = val_idx,
                label     = f"fold_{fold_num}",
            )
            xgb_results["fold"]       = fold_num
            xgb_results["model_type"] = "xgboost"
            all_results.append(xgb_results)

        # ── SHAP (optional — slow) ────────────────────────────────────────────
        if run_shap:
            compute_shap_values(
                model           = model,
                dataset         = val_ds,
                structured_cols = structured_cols,
                nlp_cols        = nlp_cols,
                device          = device,
            )

        # Free memory
        del model
        if device in ("mps", "cuda"):
            try:
                torch.mps.empty_cache() if device == "mps" \
                    else torch.cuda.empty_cache()
            except Exception:
                pass

    results_df = pd.DataFrame(all_results)

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info("\nWALK-FORWARD SUMMARY")
    logger.info("=" * 60)
    for model_type in results_df["model_type"].unique():
        subset = results_df[results_df["model_type"] == model_type]
        logger.info(f"\n{model_type.upper()}")
        logger.info(
            f"  Mean IC      : {subset['ic'].mean():.4f} "
            f"± {subset['ic'].std():.4f}"
        )
        logger.info(
            f"  Mean MAE     : {subset['mae'].mean():.4f}"
        )
        logger.info(
            f"  Mean acc     : {subset['cls_acc'].mean():.4f}"
        )
        logger.info(
            f"  Mean hit rate: {subset['hit_rate'].mean():.4f}"
        )
        logger.info(
            f"  Mean L/S sharpe: {subset['ls_sharpe'].mean():.4f}"
        )

    # Save results
    save_path = os.path.join(MODELS_DIR, "walk_forward_results.csv")
    results_df.to_csv(save_path, index=False)
    logger.info(f"\nResults saved: {save_path}")

    return results_df


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import glob
    import argparse

    parser = argparse.ArgumentParser(description="Model evaluation")
    parser.add_argument("--data",  type=str, default=None)
    parser.add_argument("--no-xgb",  action="store_true")
    parser.add_argument("--shap",    action="store_true")
    parser.add_argument("--device",  type=str, default=None)
    args = parser.parse_args()

    if args.data:
        df = pd.read_parquet(args.data)
    else:
        from configs.config import PROCESSED_DIR
        files = sorted(glob.glob(
            os.path.join(PROCESSED_DIR, "master_*.parquet")
        ))
        if not files:
            logger.error("No master parquet found. Run pipeline.py first.")
            sys.exit(1)
        df = pd.read_parquet(files[-1])
        logger.info(f"Loaded: {files[-1]} ({len(df)} rows)")

    results = evaluate_walk_forward(
        df       = df,
        run_xgb  = not args.no_xgb,
        run_shap = args.shap,
        device   = args.device,
    )

    print(f"\nFinal results shape: {results.shape}")
    if not results.empty:
        cols = [c for c in ["fold", "model_type", "ic", "mae", "cls_acc", "hit_rate", "ls_sharpe"]
                if c in results.columns]
        print(results[cols].to_string(index=False))
    else:
        print("No results — not enough data for walk-forward splits.")