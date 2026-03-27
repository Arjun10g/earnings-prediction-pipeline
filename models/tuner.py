"""
tuner.py
--------
Optuna hyperparameter search with ASHA pruning across
walk-forward CV folds.

Strategy:
  - TPE sampler    — Tree-structured Parzen Estimator, samples
                     intelligently based on prior trial results
  - ASHA pruner    — Async Successive Halving, prunes bad trials
                     early based on intermediate val IC scores
  - Walk-forward   — Each trial is evaluated across all CV folds,
                     final score is mean val IC across folds
  - Best config    — Written to models/best_hparams.json after search

Usage:
  python -m models.tuner               # full tuning run
  python -m models.tuner --trials 10   # quick test run
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners  import SuccessiveHalvingPruner
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    raise ImportError(
        "Optuna not installed. Run: pip install optuna"
    )

from src.utils.logger import get_logger, set_seeds, log_pipeline_header
from configs.config   import MODELS_DIR, SEED, PROCESSED_DIR
from configs.hparams  import (
    HPARAM_SPACE,
    TUNING_N_TRIALS,
    TUNING_TIMEOUT_SEC,
    TUNING_METRIC,
    TUNING_DIRECTION,
    CV_MIN_TRAIN_QUARTERS,
    CV_VAL_SIZE_QUARTERS,
    CV_TYPE,
)
from configs.model_config import save_model_config
from models.dataset import (
    walk_forward_splits,
    build_datasets,
    get_feature_cols,
)
from models.architecture import build_model
from models.trainer      import train, get_device

logger   = get_logger(__name__)
set_seeds(SEED)


# ── Hyperparameter sampling ────────────────────────────────────────────────────

def sample_hparams(trial: optuna.Trial) -> dict:
    """
    Samples one hyperparameter configuration from HPARAM_SPACE
    using the Optuna trial object.

    Reads the type and bounds defined in hparams.py — adding a new
    hyperparameter to the search only requires updating hparams.py.
    """
    config = {}

    for name, spec in HPARAM_SPACE.items():
        t = spec["type"]

        if t == "int":
            config[name] = trial.suggest_int(
                name,
                low  = spec["low"],
                high = spec["high"],
                step = spec.get("step", 1),
            )

        elif t == "float":
            config[name] = trial.suggest_float(
                name,
                low  = spec["low"],
                high = spec["high"],
                step = spec.get("step", None),
                log  = spec.get("log",  False),
            )

        elif t == "choice":
            config[name] = trial.suggest_categorical(
                name,
                choices = spec["values"],
            )

    # Enforce embed_dim % n_attention_heads == 0
    # by rounding n_attention_heads down to nearest divisor
    embed_dim = config.get("embed_dim", 128)
    n_heads   = config.get("n_attention_heads", 4)
    while embed_dim % n_heads != 0 and n_heads > 1:
        n_heads -= 1
    config["n_attention_heads"] = n_heads

    # fusion_hidden_dim must be divisible by 4 for cross-attention heads
    fusion_dim = config.get("fusion_hidden_dim", 256)
    fusion_dim = (fusion_dim // 4) * 4
    config["fusion_hidden_dim"] = fusion_dim

    return config


# ── Single trial ───────────────────────────────────────────────────────────────

def run_trial(
    trial       : optuna.Trial,
    df          : pd.DataFrame,
    device      : str,
    max_epochs  : int = 30,
) -> float:
    """
    Runs one Optuna trial — samples hparams, trains across all
    walk-forward folds, returns mean val IC.

    Intermediate IC scores are reported to Optuna after each fold
    so ASHA can prune unpromising trials early.

    Args:
        trial      : Optuna trial object
        df         : full master DataFrame
        device     : compute device
        max_epochs : cap epochs per fold during tuning
                     (shorter than full training — faster iteration)

    Returns:
        mean val IC across folds (the tuning objective)
    """
    config = sample_hparams(trial)

    # Cap epochs during tuning — full training uses max_epochs from config
    config["max_epochs"]          = max_epochs
    config["early_stop_patience"] = max(5, max_epochs // 5)

    fold_ics   = []
    fold_num   = 0
    splits     = list(walk_forward_splits(df))

    if not splits:
        logger.warning("No valid walk-forward splits found.")
        return 0.0

    for train_idx, val_idx in splits:
        fold_num += 1

        try:
            train_ds, val_ds, _, scaler, structured_cols, nlp_cols = build_datasets(
                df        = df,
                train_idx = train_idx,
                val_idx   = val_idx,
            )

            model = build_model(
                n_structured = len(structured_cols),
                n_nlp        = len(nlp_cols),
                config       = config,
                device       = device,
            )

            best_metrics = train(
                model    = model,
                train_ds = train_ds,
                val_ds   = val_ds,
                config   = config,
                device   = device,
                fold     = fold_num,
                trial_id = trial.number,
            )

            fold_ic = best_metrics.get("val_ic", 0.0)
            fold_ics.append(fold_ic)

            # Report intermediate value to Optuna for ASHA pruning
            trial.report(float(np.mean(fold_ics)), step=fold_num)

            if trial.should_prune():
                logger.info(
                    f"Trial {trial.number} pruned at fold {fold_num} "
                    f"(mean IC={np.mean(fold_ics):.4f})"
                )
                raise optuna.exceptions.TrialPruned()

            logger.info(
                f"Trial {trial.number} | Fold {fold_num} | "
                f"IC={fold_ic:.4f} | mean IC={np.mean(fold_ics):.4f}"
            )

        except optuna.exceptions.TrialPruned:
            raise

        except Exception as e:
            logger.warning(
                f"Trial {trial.number} fold {fold_num} failed: {e}"
            )
            fold_ics.append(0.0)

        finally:
            # Free GPU memory between folds
            if device in ("mps", "cuda"):
                try:
                    del model
                    torch.mps.empty_cache() if device == "mps" else torch.cuda.empty_cache()
                except Exception:
                    pass

    mean_ic = float(np.mean(fold_ics)) if fold_ics else 0.0
    return mean_ic


# ── Study builder ──────────────────────────────────────────────────────────────

def build_study(study_name: str = "earnings_tuning") -> optuna.Study:
    """
    Creates an Optuna study with TPE sampler and ASHA pruner.
    Study is persisted to SQLite so it survives interruptions
    and can be resumed.
    """
    storage_path = os.path.join(MODELS_DIR, "optuna_study.db")
    storage_url  = f"sqlite:///{storage_path}"

    sampler = TPESampler(
        seed               = SEED,
        n_startup_trials   = 10,   # random exploration before TPE kicks in
        multivariate       = True, # consider correlations between hparams
    )

    pruner = SuccessiveHalvingPruner(
        min_resource       = 2,    # minimum folds before pruning
        reduction_factor   = 3,    # keep top 1/3 of trials
        min_early_stopping_rate = 0,
    )

    study = optuna.create_study(
        study_name       = study_name,
        storage          = storage_url,
        sampler          = sampler,
        pruner           = pruner,
        direction        = TUNING_DIRECTION,
        load_if_exists   = True,   # resume if interrupted
    )

    logger.info(
        f"Optuna study: {study_name} | "
        f"storage: {storage_url} | "
        f"existing trials: {len(study.trials)}"
    )
    return study


# ── Results summary ────────────────────────────────────────────────────────────

def log_study_results(study: optuna.Study):
    """Logs a summary of the completed study."""
    completed = [
        t for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    ]
    pruned = [
        t for t in study.trials
        if t.state == optuna.trial.TrialState.PRUNED
    ]

    logger.info("=" * 60)
    logger.info("TUNING COMPLETE")
    logger.info(f"  Total trials    : {len(study.trials)}")
    logger.info(f"  Completed       : {len(completed)}")
    logger.info(f"  Pruned          : {len(pruned)}")

    if not completed:
        logger.info("  No completed trials — cannot report best config.")
        logger.info("=" * 60)
        return

    logger.info(f"  Best IC         : {study.best_value:.5f}")
    logger.info(f"  Best trial      : #{study.best_trial.number}")
    logger.info("  Best hparams:")
    for k, v in study.best_params.items():
        logger.info(f"    {k:<35} {v}")
    logger.info("=" * 60)


# ── Importance analysis ────────────────────────────────────────────────────────

def log_hparam_importance(study: optuna.Study):
    """
    Logs hyperparameter importance scores using Optuna's
    fANOVA-based importance estimator.
    Useful for understanding which hyperparameters actually matter.
    """
    try:
        importance = optuna.importance.get_param_importances(study)
        logger.info("Hyperparameter importance:")
        for param, score in sorted(
            importance.items(), key=lambda x: x[1], reverse=True
        ):
            bar = "█" * int(score * 40)
            logger.info(f"  {param:<35} {score:.4f}  {bar}")
    except Exception as e:
        logger.warning(f"Could not compute hparam importance: {e}")


# ── Load best ─────────────────────────────────────────────────────────────────

def load_best_trial_config() -> dict:
    """
    Loads the best config from a completed Optuna study.
    Falls back to model_config defaults if no study exists.
    """
    from configs.model_config import load_model_config
    storage_path = os.path.join(MODELS_DIR, "optuna_study.db")

    if not os.path.exists(storage_path):
        logger.warning("No Optuna study found — using default config.")
        return load_model_config()

    try:
        study = optuna.load_study(
            study_name = "earnings_tuning",
            storage    = f"sqlite:///{storage_path}",
        )
        return study.best_params
    except Exception as e:
        logger.warning(f"Could not load study: {e} — using default config.")
        from configs.model_config import load_model_config
        return load_model_config()


# ── Master tuner ───────────────────────────────────────────────────────────────

def run_tuning(
    df          : pd.DataFrame,
    n_trials    : int = TUNING_N_TRIALS,
    timeout_sec : int = TUNING_TIMEOUT_SEC,
    max_epochs  : int = 30,
    device      : str = None,
    study_name  : str = "earnings_tuning",
) -> dict:
    """
    Full hyperparameter tuning run.

    Args:
        df          : master DataFrame from pipeline.py
        n_trials    : number of Optuna trials to run
        timeout_sec : max total tuning time in seconds
        max_epochs  : epochs per fold during tuning (keep short)
        device      : compute device (auto-detected if None)
        study_name  : Optuna study name (used for resume)

    Returns:
        best hyperparameter config dict
    """
    log_pipeline_header(logger, "HYPERPARAMETER TUNING")

    if device is None:
        device = get_device()

    logger.info(f"Device   : {device}")
    logger.info(f"Trials   : {n_trials}")
    logger.info(f"Timeout  : {timeout_sec}s")
    logger.info(f"CV type  : {CV_TYPE}")
    logger.info(f"Epochs   : {max_epochs} per fold (tuning mode)")

    study = build_study(study_name)

    # Objective closure — captures df, device, max_epochs
    def objective(trial: optuna.Trial) -> float:
        return run_trial(trial, df, device, max_epochs)

    study.optimize(
        objective,
        n_trials   = n_trials,
        timeout    = timeout_sec,
        gc_after_trial = True,      # free memory after each trial
        show_progress_bar = False,
    )

    log_study_results(study)
    log_hparam_importance(study)

    # Merge best params with fixed defaults for full config
    from configs.model_config import DEFAULT_CONFIG
    best_config = {**DEFAULT_CONFIG, **study.best_params}

    # Save best config
    save_model_config(best_config)
    logger.info("Best config saved to models/best_hparams.json")

    return best_config


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Hyperparameter tuning")
    parser.add_argument(
        "--trials",
        type    = int,
        default = TUNING_N_TRIALS,
        help    = "Number of Optuna trials",
    )
    parser.add_argument(
        "--timeout",
        type    = int,
        default = TUNING_TIMEOUT_SEC,
        help    = "Max tuning time in seconds",
    )
    parser.add_argument(
        "--epochs",
        type    = int,
        default = 30,
        help    = "Max epochs per fold during tuning",
    )
    parser.add_argument(
        "--device",
        type    = str,
        default = None,
        help    = "Compute device (mps/cuda/cpu)",
    )
    parser.add_argument(
        "--data",
        type    = str,
        default = None,
        help    = "Path to master parquet file (uses latest if not set)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Load data
    if args.data:
        df = pd.read_parquet(args.data)
    else:
        import glob
        files = sorted(
            glob.glob(os.path.join(PROCESSED_DIR, "master_*.parquet"))
        )
        if not files:
            logger.error(
                "No master parquet found. Run pipeline.py first."
            )
            sys.exit(1)
        df = pd.read_parquet(files[-1])
        logger.info(f"Loaded: {files[-1]} ({len(df)} rows)")

    best_config = run_tuning(
        df          = df,
        n_trials    = args.trials,
        timeout_sec = args.timeout,
        max_epochs  = args.epochs,
        device      = args.device,
    )

    print("\nBest config:")
    for k, v in best_config.items():
        print(f"  {k:<35} {v}")