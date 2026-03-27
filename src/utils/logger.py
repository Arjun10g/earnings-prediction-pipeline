"""
logger.py
---------
Centralised logging, reproducibility seeding, and snapshot path helper.
Every extractor and training script imports from here.
"""

import os
import random
import logging
import numpy as np
from datetime import datetime
from configs.config import LOG_DIR, SEED


# ── Reproducibility ────────────────────────────────────────────────────────────

def set_seeds(seed: int = SEED):
    """
    Fix all random seeds for full reproducibility.
    Call once at the top of any script that trains or samples.
    """
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            pass  # MPS does not expose a manual seed — torch.manual_seed covers it
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False
    except ImportError:
        pass  # torch not installed in this env — skip silently


# ── Logger factory ─────────────────────────────────────────────────────────────

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Returns a named logger that writes to both console and a daily log file.
    Safe to call multiple times with the same name — handlers are not duplicated.

    Usage:
        logger = get_logger(__name__)
        logger.info("Starting extraction...")
    """
    logger = logging.getLogger(name)

    # Guard against duplicate handlers if called multiple times
    if logger.handlers:
        return logger

    logger.setLevel(level)

    fmt = logging.Formatter(
        fmt     = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt = "%Y-%m-%d %H:%M:%S",
    )

    # ── Console handler ────────────────────────────────────────────────────────
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # ── File handler — one file per calendar day ───────────────────────────────
    os.makedirs(LOG_DIR, exist_ok=True)
    log_filename = f"pipeline_{datetime.today().strftime('%Y%m%d')}.log"
    log_path     = os.path.join(LOG_DIR, log_filename)

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Prevent propagation to the root logger (avoids duplicate output)
    logger.propagate = False

    return logger


# ── Snapshot path helper ───────────────────────────────────────────────────────

def snapshot_path(prefix: str, directory: str) -> str:
    """
    Returns a timestamped parquet file path for raw data snapshots.
    Creates the directory if it does not exist.

    Usage:
        path = snapshot_path("earnings", RAW_DIR)
        df.to_parquet(path, index=False)
    """
    os.makedirs(directory, exist_ok=True)
    ts       = datetime.today().strftime("%Y%m%d_%H%M%S")
    filename = f"{prefix}_{ts}.parquet"
    return os.path.join(directory, filename)


# ── Pipeline run header ────────────────────────────────────────────────────────

def log_pipeline_header(logger: logging.Logger, name: str):
    """
    Logs a consistent header block at the start of any pipeline run.
    Makes log files easy to scan when multiple runs exist in one day.
    """
    width = 60
    logger.info("=" * width)
    logger.info(f"  {name}")
    logger.info(f"  Started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"  Seed    : {SEED}")
    logger.info("=" * width)