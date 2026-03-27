"""
model_config.py
---------------
Holds the best hyperparameter configuration found after tuning.
This file is written programmatically by the tuner after each
walk-forward run and loaded at training and inference time.

During development, sensible defaults are set here manually
so training can run before tuning is complete.
"""

import os
import json
from configs.config import MODELS_DIR

# ── Default config (pre-tuning sensible defaults) ─────────────────────────────
DEFAULT_CONFIG = {

    # Transformer
    "n_transformer_layers"    : 4,
    "n_attention_heads"       : 6,
    "embed_dim"               : 128,
    "ffn_dim_multiplier"      : 4,

    # Fusion
    "fusion_hidden_dim"       : 256,
    "fusion_n_layers"         : 2,

    # Regularization
    "dropout_transformer"     : 0.3,
    "dropout_fusion"          : 0.2,
    "weight_decay"            : 1e-4,

    # Training
    "learning_rate"           : 1e-4,
    "batch_size"              : 64,
    "lr_warmup_steps"         : 500,
    "max_epochs"              : 100,
    "early_stop_patience"     : 10,

    # Loss
    "loss_alpha_final"        : 0.7,
    "loss_alpha_warmup"       : 0.5,
    "loss_alpha_warmup_epochs": 10,

    # NLP
    "pca_components"          : 32,
}

_CONFIG_PATH = os.path.join(MODELS_DIR, "best_hparams.json")


def load_model_config() -> dict:
    """
    Loads the best config from disk if tuning has been run,
    otherwise falls back to DEFAULT_CONFIG.
    """
    if os.path.exists(_CONFIG_PATH):
        with open(_CONFIG_PATH, "r") as f:
            config = json.load(f)
        print(f"[model_config] Loaded tuned config from {_CONFIG_PATH}")
        return config
    print("[model_config] No tuned config found — using defaults.")
    return DEFAULT_CONFIG.copy()


def save_model_config(config: dict):
    """
    Writes the best config to disk after a tuning run.
    Called by the tuner, not manually.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(_CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)
    print(f"[model_config] Best config saved to {_CONFIG_PATH}")