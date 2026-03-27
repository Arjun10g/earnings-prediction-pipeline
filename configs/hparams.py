"""
hparams.py
----------
Defines the hyperparameter search space for walk-forward tuning.
Used by the tuner — never hardcoded values, always ranges/choices.
"""

# ── Search space ───────────────────────────────────────────────────────────────
HPARAM_SPACE = {

    # ── Transformer (structured branch) ───────────────────────────────────────
    "n_transformer_layers" : {
        "type"   : "int",
        "low"    : 2,
        "high"   : 6,
    },
    "n_attention_heads" : {
        "type"   : "choice",
        "values" : [2, 4, 6, 8],
    },
    "embed_dim" : {
        "type"   : "choice",
        "values" : [64, 128, 256],           # embedding dim per feature token
    },
    "ffn_dim_multiplier" : {
        "type"   : "choice",
        "values" : [2, 4],                   # FFN hidden = embed_dim * multiplier
    },

    # ── Fusion layer ──────────────────────────────────────────────────────────
    "fusion_hidden_dim" : {
        "type"   : "choice",
        "values" : [128, 256, 512],
    },
    # fusion_n_layers removed — EarningsModel fusion depth is fixed at 2 layers;
    # the architecture does not expose this as a configurable parameter.

    # ── Regularization ────────────────────────────────────────────────────────
    "dropout_transformer" : {
        "type"   : "float",
        "low"    : 0.1,
        "high"   : 0.5,
        "step"   : 0.05,
    },
    "dropout_fusion" : {
        "type"   : "float",
        "low"    : 0.1,
        "high"   : 0.4,
        "step"   : 0.05,
    },
    "weight_decay" : {
        "type"   : "float",
        "low"    : 1e-5,
        "high"   : 1e-3,
        "log"    : True,                     # log scale — more resolution at low end
    },

    # ── Training ──────────────────────────────────────────────────────────────
    "learning_rate" : {
        "type"   : "float",
        "low"    : 1e-5,
        "high"   : 1e-3,
        "log"    : True,
    },
    "batch_size" : {
        "type"   : "choice",
        "values" : [32, 64, 128],
    },
    "lr_warmup_steps" : {
        "type"   : "int",
        "low"    : 100,
        "high"   : 1000,
        "step"   : 100,
    },

    # ── Loss weighting ────────────────────────────────────────────────────────
    "loss_alpha_final" : {
        "type"   : "float",
        "low"    : 0.5,
        "high"   : 0.9,
        "step"   : 0.05,                     # α * huber + (1-α) * ordinal_ce
    },
    "loss_alpha_warmup_epochs" : {
        "type"   : "int",
        "low"    : 5,
        "high"   : 20,
    },

    # ── NLP / PCA ─────────────────────────────────────────────────────────────
    "pca_components" : {
        "type"   : "choice",
        "values" : [16, 32, 48],
    },
}


# ── Tuning strategy ────────────────────────────────────────────────────────────
TUNING_N_TRIALS         = 50            # Optuna trials per walk-forward fold
TUNING_TIMEOUT_SEC      = 3600          # max 1 hour per fold
TUNING_METRIC           = "val_ic"      # information coefficient on val fold
TUNING_DIRECTION        = "maximize"
TUNING_SAMPLER          = "tpe"         # Tree-structured Parzen Estimator
TUNING_PRUNER           = "asha"        # prune bad trials early based on
                                        # intermediate val scores


# ── Walk-forward CV settings ───────────────────────────────────────────────────
CV_TYPE                 = "expanding"   # expanding window — train set grows each fold
CV_MIN_TRAIN_QUARTERS   = 8            # minimum 2 years before first eval fold
CV_VAL_SIZE_QUARTERS    = 1            # validate on 1 quarter at a time
CV_SLIDING_WINDOW_QTR   = 20           # only used if CV_TYPE = "sliding" (5 years)