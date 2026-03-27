"""
dataset.py
----------
PyTorch Dataset, feature group definitions, walk-forward split
generator, and feature scaling pipeline.

Three responsibilities:
  1. Define exactly which columns belong to structured vs NLP branches
  2. Generate walk-forward train/val/test splits (time-safe, no leakage)
  3. Scale features — fit on train only, apply to val/test
"""

import os
import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from typing import Iterator
from src.utils.logger import get_logger
from configs.config import (
    MODELS_DIR, SEED,
    PCA_COMPONENTS,
)
from configs.hparams import (
    CV_TYPE,
    CV_MIN_TRAIN_QUARTERS,
    CV_VAL_SIZE_QUARTERS,
    CV_SLIDING_WINDOW_QTR,
)

logger = get_logger(__name__)


# ── Feature group definitions ──────────────────────────────────────────────────
# These are the canonical column lists used by both the Dataset and
# the model architecture. Any new feature added to the pipeline must
# be registered here to flow through to the model.

# Metadata columns — never fed to model
META_COLS = [
    "ticker", "earnings_date", "sector", "sub_industry",
    "sector_etf", "headquarters", "exchange", "currency",
    "country", "cik", "date_added", "founded",
]

# Target columns
TARGET_COLS = [
    "target_return",       # regression head — 5-day forward return
    "eps_surprise_pct",    # used to construct classifier label
]

# Structured feature groups
VALUATION_FEATURES = [
    "pe_trailing", "pe_forward", "peg_ratio", "price_to_book",
    "price_to_sales", "ev_to_ebitda", "ev_to_revenue",
    "enterprise_value", "log_market_cap",
]

PROFITABILITY_FEATURES = [
    "roe", "roa", "net_margin", "operating_margin",
    "gross_margin", "ebitda_margin", "fcf_yield",
]

GROWTH_FEATURES = [
    "revenue_growth_yoy", "earnings_growth_yoy",
    "revenue_per_share", "eps_ttm",
    "q_revenue_qoq_pct", "q_revenue_yoy_pct",
    "q_gross_margin", "q_net_margin", "q_rd_intensity",
    "eps_qoq_growth",
]

LIQUIDITY_FEATURES = [
    "current_ratio", "quick_ratio", "debt_to_equity",
    "net_debt_to_cash", "total_debt", "total_cash",
    "free_cashflow", "operating_cashflow",
]

EARNINGS_HISTORY_FEATURES = [
    "eps_estimate", "eps_actual", "eps_surprise_pct",
    "eps_diluted_edgar", "revenue_actual",
    "revenue_yoy_pct", "revenue_qoq_pct",
    "beat_streak",
]

MARKET_STRUCTURE_FEATURES = [
    "market_cap", "beta", "float_shares", "shares_outstanding",
    "short_ratio", "short_pct_float",
    "dividend_yield", "payout_ratio", "dividend_yield_5y_avg",
]

ANALYST_FEATURES = [
    "analyst_count", "analyst_target_mean",
    "analyst_target_high", "analyst_target_low",
    "analyst_rec_mean", "analyst_upside_pct",
    "analyst_target_range_pct",
]

TECHNICAL_FEATURES = [
    "wma_12", "wma_45", "ema_200",
    "pct_above_wma12", "pct_above_wma45", "pct_above_ema200",
    "ma_bullish_alignment",
    "rsi_14", "rsi_oversold", "rsi_overbought",
    "atr_14", "atr_14_pct",
    "macd", "macd_signal", "macd_hist", "macd_crossover",
    "bb_upper", "bb_lower", "bb_mid", "bb_width", "bb_pct",
    "obv", "obv_momentum_20d",
    "hist_vol_20d", "hist_vol_60d",
    "momentum_5d", "momentum_20d", "momentum_60d",
    "52w_high", "52w_low", "pct_from_52w_high", "pct_from_52w_low",
    "volume_sma_20d", "volume_ratio",
]

MACRO_FEATURES = [
    "macro_fed_funds_rate", "macro_yield_2y", "macro_yield_10y",
    "macro_cpi_yoy", "macro_unemployment",
    "macro_yield_curve_slope", "macro_cpi_mom",
]

MARKET_TEMP_FEATURES = [
    "spy_return_5d", "spy_return_20d", "spy_vol_20d",
    "vix_level", "vix_change_5d", "yield_10y",
]

SECTOR_TEMP_FEATURES = [
    f"sector_ret_20d_{etf.lower()}"
    for etf in [
        "xlk", "xlf", "xlv", "xly", "xlp",
        "xle", "xli", "xlb", "xlre", "xlu", "xlc",
    ]
]

INSIDER_FEATURES = [
    "insider_buy_count", "insider_sell_count",
    "insider_net_shares", "has_insider_activity",
]

# All structured features in one list
STRUCTURED_FEATURES = (
    VALUATION_FEATURES +
    PROFITABILITY_FEATURES +
    GROWTH_FEATURES +
    LIQUIDITY_FEATURES +
    EARNINGS_HISTORY_FEATURES +
    MARKET_STRUCTURE_FEATURES +
    ANALYST_FEATURES +
    TECHNICAL_FEATURES +
    MACRO_FEATURES +
    MARKET_TEMP_FEATURES +
    SECTOR_TEMP_FEATURES +
    INSIDER_FEATURES
)

# NLP features
NLP_SENTIMENT_FEATURES = [
    "positive_word_ratio", "negative_word_ratio", "sentiment_word_balance",
    "prep_positive_ratio", "prep_negative_ratio", "prep_sentiment_balance",
    "qa_positive_ratio", "qa_negative_ratio", "mgmt_vs_qa_sentiment",
]

NLP_LINGUISTIC_FEATURES = [
    # Uncertainty / hedging
    "uncertainty_ratio", "hedge_density", "negation_density",
    # Forward-looking language
    "forward_looking_ratio", "prep_forward_ratio",
    # Readability
    "readability_fk_grade", "avg_word_length",
    # Modal verb strength (confident vs tentative)
    "strong_modal_ratio", "weak_modal_ratio", "modal_confidence_ratio",
    # Deflection (evasiveness in Q&A)
    "deflection_density",
    # Loughran-McDonald categories
    "litigious_density", "constraining_density",
    # Contrast / adversative language
    "contrast_density",
    # Thematic signals
    "ai_innovation_density", "supply_chain_density", "ma_density",
    "restructure_density", "shareholder_return_density",
    "competition_density", "mgmt_accountability_density",
    # Financial specificity
    "dollar_count", "percentage_count", "large_number_count",
    "quarter_ref_count", "fiscal_year_ref_count", "basis_point_count",
    "numeric_density",
    # Sentence-level stats — prepared remarks
    "sent_count", "avg_sent_len", "sent_len_variance",
    "long_sent_ratio", "max_sent_len",
    # Sentence-level stats — Q&A
    "qa_avg_sent_len", "qa_sent_len_variance", "qa_long_sent_ratio",
    # Lexical diversity
    "type_token_ratio", "prep_type_token_ratio", "qa_type_token_ratio",
    # Pronoun analysis
    "pronoun_we_ratio", "pronoun_i_ratio", "we_vs_i_ratio",
    # Section-specific readability
    "qa_readability_fk_grade", "prep_avg_word_length", "qa_avg_word_length",
]

NLP_GUIDANCE_FEATURES = [
    "guidance_raise_count", "guidance_lower_count",
    "guidance_maintain_count", "guidance_net_signal",
]

NLP_STRUCTURAL_FEATURES = [
    "transcript_length", "prepared_length", "qa_length",
    "prepared_qa_ratio", "analyst_question_count",
    "deflection_count", "deflection_rate",
    "prepared_word_count", "qa_word_count", "speaker_turns",
]

NLP_MENTION_FEATURES = [
    "revenue_mentions", "margin_mentions", "guidance_mentions",
    "growth_mentions", "cost_mentions", "cash_mentions",
    "ebitda_mentions", "capex_mentions", "buyback_mentions",
    "debt_mentions", "rd_mentions",
]

NLP_TONE_SHIFT_FEATURES = [
    "tone_shift_positive", "tone_shift_negative",
    "tone_shift_balance", "tone_shift_uncertainty",
    "tone_shift_forward", "tone_shift_guidance",
    # New shift features (added in nlp_features.py expansion)
    "tone_shift_strong_modal", "tone_shift_weak_modal",
    "tone_shift_litigious", "tone_shift_deflection",
    "tone_shift_numeric", "tone_shift_readability", "tone_shift_ttr",
]

NLP_EMBEDDING_FEATURES = [
    f"embed_pca_{i}" for i in range(PCA_COMPONENTS)
]

NLP_FEATURES = (
    NLP_SENTIMENT_FEATURES +
    NLP_LINGUISTIC_FEATURES +
    NLP_GUIDANCE_FEATURES +
    NLP_STRUCTURAL_FEATURES +
    NLP_MENTION_FEATURES +
    NLP_TONE_SHIFT_FEATURES +
    NLP_EMBEDDING_FEATURES +
    ["has_transcript"]
)

# Missing indicator features — added dynamically, pattern-matched at runtime
# These are appended to structured features in get_feature_cols()


def get_feature_cols(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """
    Returns (structured_cols, nlp_cols) filtered to columns that
    actually exist in the DataFrame. Missing indicator columns
    (_missing suffix) are appended to structured_cols automatically.
    """
    structured = [c for c in STRUCTURED_FEATURES if c in df.columns]
    nlp        = [c for c in NLP_FEATURES        if c in df.columns]

    # Append any _missing indicator columns to structured branch
    missing_indicators = [
        c for c in df.columns
        if c.endswith("_missing") and c not in structured
    ]
    structured += missing_indicators

    return structured, nlp


# ── Classifier label construction ─────────────────────────────────────────────

def build_classifier_labels(df: pd.DataFrame) -> pd.Series:
    """
    Constructs ordinal classifier labels from EPS surprise:
      2 = beat       (eps_surprise_pct > 2%)
      1 = in-line    (-2% <= eps_surprise_pct <= 2%)
      0 = miss       (eps_surprise_pct < -2%)

    Thresholds of ±2% are common in sell-side practice —
    anything within 2% is considered in-line.
    Returns a Series of int labels aligned to df index.
    """
    surprise = df["eps_surprise_pct"]
    labels   = pd.Series(index=df.index, dtype=int)
    labels[surprise >  2.0] = 2   # beat
    labels[surprise <= 2.0] = 1   # in-line
    labels[surprise < -2.0] = 0   # miss
    labels[surprise.isna()] = 1   # default to in-line if missing
    return labels


# ── Walk-forward split generator ──────────────────────────────────────────────

def get_quarter(date: pd.Timestamp) -> int:
    """Returns a unique quarter index: year * 4 + (quarter - 1)."""
    return date.year * 4 + (date.quarter - 1)


def walk_forward_splits(
    df          : pd.DataFrame,
    cv_type     : str = CV_TYPE,
    min_train_q : int = CV_MIN_TRAIN_QUARTERS,
    val_size_q  : int = CV_VAL_SIZE_QUARTERS,
    slide_window: int = CV_SLIDING_WINDOW_QTR,
) -> Iterator[tuple[pd.Index, pd.Index]]:
    """
    Generates (train_idx, val_idx) index pairs for walk-forward CV.

    Expanding window:
      Fold 1: train Q1-Q8  → val Q9
      Fold 2: train Q1-Q9  → val Q10
      ...

    Sliding window:
      Fold 1: train Q1-Q20  → val Q21
      Fold 2: train Q2-Q21  → val Q22
      ...

    Yields index pairs — never row numbers, always df.index values
    so they survive any upstream filtering.
    """
    df     = df.copy()
    df["_quarter"] = df["earnings_date"].apply(get_quarter)

    quarters = sorted(df["_quarter"].unique())
    n_q      = len(quarters)

    if n_q <= min_train_q:
        logger.warning(
            f"Not enough quarters ({n_q}) for walk-forward CV. "
            f"Need >{min_train_q}."
        )
        return

    fold = 0
    for i in range(min_train_q, n_q, val_size_q):
        val_quarters = quarters[i: i + val_size_q]
        if not val_quarters:
            break

        if cv_type == "expanding":
            train_quarters = quarters[:i]
        else:
            # Sliding window
            start_idx      = max(0, i - slide_window)
            train_quarters = quarters[start_idx:i]

        if len(train_quarters) < min_train_q:
            continue

        train_idx = df[df["_quarter"].isin(train_quarters)].index
        val_idx   = df[df["_quarter"].isin(val_quarters)].index

        if len(train_idx) == 0 or len(val_idx) == 0:
            continue

        fold += 1
        logger.info(
            f"Fold {fold}: train {len(train_idx)} rows "
            f"({quarters[0]}→{train_quarters[-1]}) | "
            f"val {len(val_idx)} rows ({val_quarters[0]}→{val_quarters[-1]})"
        )
        yield train_idx, val_idx


# ── Feature scaler ─────────────────────────────────────────────────────────────

class FeatureScaler:
    """
    Z-score scaler for structured and NLP features.
    Fit on training data only — applied to val/test.

    Skips binary/flag columns (only 0/1 values) — these don't
    need scaling and scaling can distort their meaning.
    Persists to disk between retraining cycles.
    """

    def __init__(self):
        self.structured_scaler = StandardScaler()
        self.nlp_scaler        = StandardScaler()
        self.structured_cols   : list[str] = []
        self.nlp_cols          : list[str] = []
        self.skip_cols         : list[str] = []
        self.fitted            = False
        self._save_path        = os.path.join(MODELS_DIR, "feature_scaler.pkl")

    def _identify_binary_cols(
        self,
        df  : pd.DataFrame,
        cols: list[str],
    ) -> tuple[list[str], list[str]]:
        """
        Splits cols into scale_cols (continuous) and skip_cols (binary/flag).
        A column is considered binary if it contains only 0, 1, or NaN.
        """
        scale, skip = [], []
        for col in cols:
            if col not in df.columns:
                continue
            unique = df[col].dropna().unique()
            if set(unique).issubset({0, 1, 0.0, 1.0}):
                skip.append(col)
            else:
                scale.append(col)
        return scale, skip

    def fit(
        self,
        df             : pd.DataFrame,
        structured_cols: list[str],
        nlp_cols       : list[str],
    ):
        """
        Fits scalers on training data.
        Must be called with training fold data only — never full dataset.
        """
        s_scale, s_skip = self._identify_binary_cols(df, structured_cols)
        n_scale, n_skip = self._identify_binary_cols(df, nlp_cols)

        self.structured_cols = s_scale
        self.nlp_cols        = n_scale
        self.skip_cols       = s_skip + n_skip

        if s_scale:
            self.structured_scaler.fit(df[s_scale].fillna(0))
        if n_scale:
            self.nlp_scaler.fit(df[n_scale].fillna(0))

        self.fitted = True
        logger.info(
            f"FeatureScaler fitted — "
            f"{len(s_scale)} structured, {len(n_scale)} NLP cols scaled, "
            f"{len(self.skip_cols)} binary cols skipped."
        )
        self._save()

    def transform(
        self,
        df             : pd.DataFrame,
        structured_cols: list[str],
        nlp_cols       : list[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Transforms features into scaled numpy arrays.
        Returns (structured_array, nlp_array).
        Binary cols are passed through unscaled.
        Missing cols are zero-filled.
        """
        if not self.fitted:
            raise RuntimeError("FeatureScaler must be fitted before transform.")

        # ── Structured ────────────────────────────────────────────────────────
        s_out = np.zeros((len(df), len(structured_cols)), dtype=np.float32)
        for j, col in enumerate(structured_cols):
            if col in df.columns:
                s_out[:, j] = df[col].fillna(0).values.astype(np.float32)

        # Apply scaler to continuous structured cols
        if self.structured_cols:
            scale_idx = [
                i for i, c in enumerate(structured_cols)
                if c in self.structured_cols
            ]
            if scale_idx:
                s_out[:, scale_idx] = self.structured_scaler.transform(
                    s_out[:, scale_idx]
                ).astype(np.float32)

        # ── NLP ───────────────────────────────────────────────────────────────
        n_out = np.zeros((len(df), len(nlp_cols)), dtype=np.float32)
        for j, col in enumerate(nlp_cols):
            if col in df.columns:
                n_out[:, j] = df[col].fillna(0).values.astype(np.float32)

        # Apply scaler to continuous NLP cols
        if self.nlp_cols:
            scale_idx = [
                i for i, c in enumerate(nlp_cols)
                if c in self.nlp_cols
            ]
            if scale_idx:
                n_out[:, scale_idx] = self.nlp_scaler.transform(
                    n_out[:, scale_idx]
                ).astype(np.float32)

        return s_out, n_out

    def fit_transform(
        self,
        df             : pd.DataFrame,
        structured_cols: list[str],
        nlp_cols       : list[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        self.fit(df, structured_cols, nlp_cols)
        return self.transform(df, structured_cols, nlp_cols)

    def _save(self):
        os.makedirs(MODELS_DIR, exist_ok=True)
        with open(self._save_path, "wb") as f:
            pickle.dump(self.__dict__, f)
        logger.info(f"FeatureScaler saved: {self._save_path}")

    @classmethod
    def load(cls) -> "FeatureScaler":
        """Loads a previously fitted scaler from disk."""
        obj       = cls()
        save_path = os.path.join(MODELS_DIR, "feature_scaler.pkl")

        if not os.path.exists(save_path):
            raise FileNotFoundError(
                f"No scaler found at {save_path}. "
                "Fit the scaler on training data first."
            )
        with open(save_path, "rb") as f:
            state = pickle.load(f)
        obj.__dict__.update(state)
        logger.info(f"FeatureScaler loaded: {save_path}")
        return obj


# ── PyTorch Dataset ────────────────────────────────────────────────────────────

class EarningsDataset(Dataset):
    """
    PyTorch Dataset for earnings prediction.

    Each item returns:
        structured  : FloatTensor (n_structured_features,)
        nlp         : FloatTensor (n_nlp_features,)
        target_reg  : FloatTensor scalar — 5-day return
        target_cls  : LongTensor  scalar — 0/1/2 (miss/in-line/beat)
        weight      : FloatTensor scalar — sample weight (1.0 default)
    """

    def __init__(
        self,
        df             : pd.DataFrame,
        structured_arr : np.ndarray,
        nlp_arr        : np.ndarray,
        cls_labels     : np.ndarray,
    ):
        self.structured  = torch.from_numpy(structured_arr).float()
        self.nlp         = torch.from_numpy(nlp_arr).float()
        self.target_reg  = torch.from_numpy(
            df["target_return"].values.astype(np.float32)
        ).float()
        self.target_cls  = torch.from_numpy(
            cls_labels.astype(np.int64)
        ).long()
        self.weights     = torch.ones(len(df), dtype=torch.float32)

    def __len__(self):
        return len(self.target_reg)

    def __getitem__(self, idx):
        return {
            "structured" : self.structured[idx],
            "nlp"        : self.nlp[idx],
            "target_reg" : self.target_reg[idx],
            "target_cls" : self.target_cls[idx],
            "weight"     : self.weights[idx],
        }


# ── Dataset builder ────────────────────────────────────────────────────────────

def build_datasets(
    df          : pd.DataFrame,
    train_idx   : pd.Index,
    val_idx     : pd.Index,
    test_idx    : pd.Index = None,
) -> tuple:
    """
    Builds train/val/(optional test) EarningsDatasets for one fold.

    Steps:
      1. Identify feature columns present in df
      2. Build classifier labels
      3. Fit scaler on train, apply to all splits
      4. Return (train_ds, val_ds, test_ds, scaler, structured_cols, nlp_cols)

    test_idx is optional — pass None during CV, pass final holdout for
    the last walk-forward fold.
    """
    structured_cols, nlp_cols = get_feature_cols(df)

    # Use .loc to extract sub-DataFrames then reset_index so that
    # build_classifier_labels and numpy array indexing are always positional.
    train_df = df.loc[train_idx].reset_index(drop=True)
    val_df   = df.loc[val_idx].reset_index(drop=True)

    train_cls = build_classifier_labels(train_df).values
    val_cls   = build_classifier_labels(val_df).values

    scaler    = FeatureScaler()
    s_train, n_train = scaler.fit_transform(train_df, structured_cols, nlp_cols)
    s_val,   n_val   = scaler.transform(val_df,   structured_cols, nlp_cols)

    train_ds = EarningsDataset(train_df, s_train, n_train, train_cls)
    val_ds   = EarningsDataset(val_df,   s_val,   n_val,   val_cls)

    test_ds = None
    if test_idx is not None:
        test_df   = df.loc[test_idx].reset_index(drop=True)
        test_cls  = build_classifier_labels(test_df).values
        s_test, n_test = scaler.transform(test_df, structured_cols, nlp_cols)
        test_ds   = EarningsDataset(test_df, s_test, n_test, test_cls)

    logger.info(
        f"Datasets built — train: {len(train_ds)}, "
        f"val: {len(val_ds)}"
        + (f", test: {len(test_ds)}" if test_ds else "")
        + f" | structured: {len(structured_cols)}, nlp: {len(nlp_cols)}"
    )

    return train_ds, val_ds, test_ds, scaler, structured_cols, nlp_cols