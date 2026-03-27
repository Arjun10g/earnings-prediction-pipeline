"""
pipeline.py
-----------
Master data extraction and feature engineering orchestrator.

Runs all extractors in dependency order, merges results into
one master DataFrame, handles missing data, and saves a
versioned parquet snapshot.

Run modes:
  python pipeline.py              → full S&P 500 run
  python pipeline.py --test       → 5-ticker smoke test
  python pipeline.py --tickers AAPL MSFT GOOGL → specific tickers
"""

import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv

# ── Load .env before any config imports ───────────────────────────────────────
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

# ── Path setup ─────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import (
    RAW_DIR, PROCESSED_DIR, SECTOR_ETFS,
    MAX_MISSING_RATIO, MISSING_FLAG_THRESHOLD, SEED,
)
from src.utils.logger import get_logger, log_pipeline_header, set_seeds
from src.extractors.universe       import build_universe, load_latest_universe
from src.extractors.earnings       import build_earnings_dataset, load_latest_earnings
from src.extractors.price_features import (
    build_price_features, load_latest_price_features,
    fetch_market_temperature, fetch_sector_temperature,
)
from src.extractors.fundamentals   import build_fundamentals_dataset, load_latest_fundamentals
from src.extractors.transcripts    import build_transcript_dataset, load_latest_transcripts
from src.extractors.nlp_features   import (
    build_nlp_features, load_latest_nlp_features, EmbeddingCompressor,
)

logger = get_logger(__name__)
set_seeds(SEED)

TEST_TICKERS = ["AAPL", "MSFT", "GOOGL", "JPM", "XOM"]


# ── Missing data handlers ──────────────────────────────────────────────────────

def add_missing_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    For any numeric feature with >MISSING_FLAG_THRESHOLD missingness,
    adds a binary _missing indicator column alongside it.
    Lets the model learn that missingness itself is sometimes informative.
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().mean() > MISSING_FLAG_THRESHOLD:
            df[f"{col}_missing"] = df[col].isna().astype(int)
    return df


def impute_features(
    df      : pd.DataFrame,
    universe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Layered imputation strategy:
      1. market_cap — sector median first, then global median
      2. Fundamentals — sector + cap bucket median, then global median
      3. Price-derived indicators — sector + cap bucket median
      4. Earnings history cols — forward fill within ticker
      5. Global median catch-all for any remaining nulls
    """
    df = df.copy()

    # ── Step 1: market_cap first (needed to build cap bucket) ─────────────────
    if "market_cap" in df.columns:
        if "sector" in df.columns:
            sector_med = df.groupby("sector")["market_cap"].transform("median")
            df["market_cap"] = df["market_cap"].fillna(sector_med)
        df["market_cap"] = df["market_cap"].fillna(df["market_cap"].median())

    if "log_market_cap" in df.columns:
        df["log_market_cap"] = df["log_market_cap"].fillna(
            df["market_cap"].apply(
                lambda x: float(np.log(x)) if pd.notna(x) and x > 0 else np.nan
            )
        )

    # ── Step 2: cap bucket for grouped imputation ──────────────────────────────
    if "market_cap" in df.columns:
        df["_cap_bucket"] = pd.cut(
            df["market_cap"].apply(
                lambda x: float(np.log(x)) if pd.notna(x) and x > 0 else np.nan
            ),
            bins   = [-np.inf, 22, 24, np.inf],
            labels = ["small", "mid", "large"],
        )
    else:
        df["_cap_bucket"] = "unknown"

    # ── Step 3: sector + cap bucket imputation ─────────────────────────────────
    group_cols = [c for c in ["sector", "_cap_bucket"] if c in df.columns]

    impute_cols = [
        # Valuation
        "pe_trailing", "pe_forward", "peg_ratio", "price_to_book",
        "price_to_sales", "ev_to_ebitda", "ev_to_revenue",
        # Profitability
        "roe", "roa", "net_margin", "operating_margin",
        "gross_margin", "ebitda_margin",
        # Growth
        "revenue_growth_yoy", "earnings_growth_yoy",
        # Liquidity
        "current_ratio", "quick_ratio", "debt_to_equity",
        "fcf_yield", "net_debt_to_cash",
        # Market structure
        "short_ratio", "short_pct_float",
        "dividend_yield", "payout_ratio",
        # Analyst
        "analyst_count", "analyst_rec_mean", "analyst_upside_pct",
        # Price-derived
        "rsi_14", "atr_14", "atr_14_pct",
        "hist_vol_20d", "hist_vol_60d",
        "macd", "macd_signal", "macd_hist",
        "bb_width", "bb_pct",
    ]

    for col in impute_cols:
        if col not in df.columns:
            continue
        if group_cols:
            group_med = df.groupby(group_cols)[col].transform("median")
            df[col]   = df[col].fillna(group_med)
        df[col] = df[col].fillna(df[col].median())

    # ── Step 4: forward fill earnings history within ticker ───────────────────
    ff_cols = [
        "eps_surprise_pct", "revenue_yoy_pct",
        "beat_streak", "eps_diluted_edgar",
    ]
    for col in ff_cols:
        if col in df.columns:
            df[col] = df.groupby("ticker")[col].ffill()

    # ── Step 5: global median catch-all ───────────────────────────────────────
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    non_indicator = [c for c in numeric_cols if not c.endswith("_missing")]
    for col in non_indicator:
        if df[col].isna().any():
            med = df[col].median()
            if pd.notna(med):
                df[col] = df[col].fillna(med)

    df = df.drop(columns=["_cap_bucket"], errors="ignore")
    return df


def drop_high_missing_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drops rows where more than MAX_MISSING_RATIO of structured
    features are missing after imputation.
    A heavily imputed row adds more noise than signal.
    """
    numeric_cols  = df.select_dtypes(include=[np.number]).columns
    non_indicator = [c for c in numeric_cols if not c.endswith("_missing")]
    missing_ratio = df[non_indicator].isna().mean(axis=1)
    n_before      = len(df)
    df            = df[missing_ratio <= MAX_MISSING_RATIO].reset_index(drop=True)
    n_dropped     = n_before - len(df)
    if n_dropped:
        logger.info(
            f"Dropped {n_dropped} rows exceeding "
            f"{MAX_MISSING_RATIO*100:.0f}% missing threshold."
        )
    return df


def handle_missing_data(
    df      : pd.DataFrame,
    universe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Full missing data pipeline in order:
      1. Add _missing indicator flags
      2. Impute via sector/cap bucket medians + global fallback
      3. Drop rows exceeding missing threshold
    """
    logger.info("Running missing data pipeline...")
    df = add_missing_indicators(df)
    df = impute_features(df, universe)
    df = drop_high_missing_rows(df)
    logger.info("Missing data pipeline complete.")
    return df


# Columns that are structurally always-null — never carry signal
_DEAD_COLUMNS = ["eps_ttm", "peg_ratio"]

# Winsorize bounds: (lower_pct, upper_pct) applied per column
_WINSOR_BOUNDS: dict[str, tuple[float, float]] = {
    "eps_surprise_pct" : (0.5, 99.5),   # ±~500% outliers from near-zero estimates
    "target_return"    : (0.5, 99.5),   # extreme ±40%+ one-day gaps
    "revenue_yoy_pct"  : (1.0, 99.0),
    "revenue_qoq_pct"  : (1.0, 99.0),
}


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Post-imputation cleanup:
      1. Drop always-null columns that carry no signal
      2. Winsorize extreme outliers in key numeric columns
    """
    df = df.copy()

    # Drop dead columns (and their _missing indicators if present)
    drop_cols = []
    for col in _DEAD_COLUMNS:
        if col in df.columns:
            drop_cols.append(col)
        if f"{col}_missing" in df.columns:
            drop_cols.append(f"{col}_missing")
    if drop_cols:
        df = df.drop(columns=drop_cols)
        logger.info(f"Dropped always-null columns: {drop_cols}")

    # Winsorize
    for col, (lo, hi) in _WINSOR_BOUNDS.items():
        if col not in df.columns:
            continue
        lo_val = np.nanpercentile(df[col].dropna(), lo)
        hi_val = np.nanpercentile(df[col].dropna(), hi)
        before_outliers = ((df[col] < lo_val) | (df[col] > hi_val)).sum()
        df[col] = df[col].clip(lo_val, hi_val)
        if before_outliers:
            logger.info(
                f"Winsorized {col} [{lo_val:.2f}, {hi_val:.2f}] "
                f"— clipped {before_outliers} values"
            )

    return df


# ── Merge helpers ──────────────────────────────────────────────────────────────

def merge_on_earnings_spine(
    spine : pd.DataFrame,
    right : pd.DataFrame,
    label : str,
) -> pd.DataFrame:
    """
    Left-merges a feature DataFrame onto the earnings spine
    by (ticker, earnings_date). Logs row counts before and after
    to catch unexpected fanout or data loss.
    """
    exclude = {"ticker", "earnings_date"}
    cols    = ["ticker", "earnings_date"] + [
        c for c in right.columns if c not in exclude
    ]
    before  = len(spine)
    merged  = spine.merge(right[cols], on=["ticker", "earnings_date"], how="left")
    after   = len(merged)

    if after != before:
        logger.warning(
            f"{label} merge changed row count: {before} → {after}. "
            "Check for duplicate (ticker, earnings_date) keys."
        )
    else:
        logger.info(f"{label} merged — {after} rows, {merged.shape[1]} cols.")

    return merged


def snap_time_series_features(
    spine      : pd.DataFrame,
    ts_df      : pd.DataFrame,
    label      : str,
    date_col   : str = "earnings_date",
) -> pd.DataFrame:
    """
    Snaps a date-indexed time series DataFrame onto the earnings spine
    using merge_asof (backward — closest prior date).
    Used for market temperature and sector temperature.
    """
    ts_reset = ts_df.reset_index()
    # After reset_index the date column keeps the index name (e.g. "Date" from
    # yfinance) rather than "index" — rename whichever the first column is.
    ts_reset = ts_reset.rename(columns={ts_reset.columns[0]: date_col})
    ts_reset[date_col] = pd.to_datetime(ts_reset[date_col]).dt.as_unit("us")

    spine = spine.copy()
    spine[date_col] = pd.to_datetime(spine[date_col]).dt.as_unit("us")

    merged = pd.merge_asof(
        spine.sort_values(date_col),
        ts_reset.sort_values(date_col),
        on        = date_col,
        direction = "backward",
    )
    logger.info(f"{label} snapped — {merged.shape[1]} cols.")
    return merged


# ── Master pipeline ────────────────────────────────────────────────────────────

def run_pipeline(
    tickers      : list[str] = None,
    rebuild_all  : bool = False,
    use_finbert  : bool = True,
) -> pd.DataFrame:
    """
    Full data extraction and feature engineering pipeline.

    Args:
        tickers     : if provided, restricts to these tickers (test mode)
        rebuild_all : if True, re-fetches all data ignoring snapshots
        use_finbert : if False, skips FinBERT encoding (fast testing)

    Returns:
        master DataFrame with one row per earnings event,
        all features attached, missing data handled.
    """
    log_pipeline_header(logger, "MASTER PIPELINE")
    logger.info(f"Mode     : {'FULL' if not tickers else f'SAMPLE ({tickers})'}")
    logger.info(f"FinBERT  : {use_finbert}")
    logger.info(f"Rebuild  : {rebuild_all}")

    # ── 1. Universe ────────────────────────────────────────────────────────────
    logger.info("[1/7] Universe...")
    if rebuild_all:
        universe = build_universe()
    else:
        universe = load_latest_universe()
        if universe.empty:
            universe = build_universe()

    if tickers and not universe.empty and "ticker" in universe.columns:
        universe = universe[
            universe["ticker"].isin(tickers)
        ].reset_index(drop=True)

    if universe.empty:
        logger.error("Universe is empty. Aborting.")
        return pd.DataFrame()

    logger.info(f"Universe: {len(universe)} tickers.")

    # ── 2. Earnings spine ──────────────────────────────────────────────────────
    logger.info("[2/7] Earnings...")
    if rebuild_all:
        earnings_df = build_earnings_dataset(universe)
    else:
        earnings_df = load_latest_earnings()
        if earnings_df.empty:
            earnings_df = build_earnings_dataset(universe)

    if tickers:
        earnings_df = earnings_df[
            earnings_df["ticker"].isin(tickers)
        ].reset_index(drop=True)

    if earnings_df.empty:
        logger.error("No earnings data. Aborting.")
        return pd.DataFrame()

    logger.info(f"Earnings: {len(earnings_df)} events.")

    # ── 3. Price features ──────────────────────────────────────────────────────
    logger.info("[3/7] Price features...")
    if rebuild_all:
        price_df = build_price_features(universe, earnings_df)
    else:
        price_df = load_latest_price_features()
        if price_df.empty:
            price_df = build_price_features(universe, earnings_df)

    if tickers:
        price_df = price_df[
            price_df["ticker"].isin(tickers)
        ].reset_index(drop=True)

    # ── 4. Fundamentals ────────────────────────────────────────────────────────
    logger.info("[4/7] Fundamentals...")
    if rebuild_all:
        fundamentals_df = build_fundamentals_dataset(universe, earnings_df)
    else:
        fundamentals_df = load_latest_fundamentals()
        if fundamentals_df.empty:
            fundamentals_df = build_fundamentals_dataset(universe, earnings_df)

    if tickers:
        fundamentals_df = fundamentals_df[
            fundamentals_df["ticker"].isin(tickers)
        ].reset_index(drop=True)

    # ── 5. Market + sector temperature ────────────────────────────────────────
    logger.info("[5/7] Market + sector temperature...")
    market_temp_df = fetch_market_temperature()
    sector_temp_df = fetch_sector_temperature()

    # ── 6. Transcripts ─────────────────────────────────────────────────────────
    logger.info("[6/7] Transcripts...")
    if rebuild_all:
        transcripts_df = build_transcript_dataset(universe, earnings_df)
    else:
        transcripts_df = load_latest_transcripts(include_text=True)
        if transcripts_df.empty:
            transcripts_df = build_transcript_dataset(universe, earnings_df)

    if tickers:
        transcripts_df = transcripts_df[
            transcripts_df["ticker"].isin(tickers)
        ].reset_index(drop=True)

    # ── 7. NLP features ────────────────────────────────────────────────────────
    logger.info("[7/7] NLP features...")
    nlp_df, compressor = build_nlp_features(
        transcripts_df,
        is_train    = True,
        use_finbert = use_finbert,
    )

    if tickers:
        nlp_df = nlp_df[
            nlp_df["ticker"].isin(tickers)
        ].reset_index(drop=True)

    # ── Merge all onto earnings spine ──────────────────────────────────────────
    logger.info("Merging all feature layers onto earnings spine...")

    master = earnings_df.copy()
    master["earnings_date"] = pd.to_datetime(master["earnings_date"])

    master = merge_on_earnings_spine(master, price_df,       "price_features")
    master = merge_on_earnings_spine(master, fundamentals_df,"fundamentals")
    master = merge_on_earnings_spine(master, nlp_df,         "nlp_features")

    # Snap time-series features
    if not market_temp_df.empty:
        master = snap_time_series_features(
            master, market_temp_df, "market_temperature"
        )
    if not sector_temp_df.empty:
        master = snap_time_series_features(
            master, sector_temp_df, "sector_temperature"
        )

    # Attach sector ETF column for each ticker's sector
    if "sector" in master.columns:
        master["sector_etf"] = master["sector"].map(SECTOR_ETFS)
    else:
        logger.warning("sector column missing — sector_etf not attached.")

    logger.info(
        f"Merged master: {len(master)} rows, {master.shape[1]} columns."
    )

    # ── Missing data ───────────────────────────────────────────────────────────
    master = handle_missing_data(master, universe)

    # ── Drop dead columns + winsorize outliers ─────────────────────────────────
    master = clean_features(master)

    # ── Drop rows with no target ───────────────────────────────────────────────
    before = len(master)
    if "target_return" not in master.columns:
        logger.warning("target_return column missing — no target-based row drop.")
        dropped = 0
    else:
        master  = master.dropna(subset=["target_return"]).reset_index(drop=True)
        dropped = before - len(master)
    if dropped:
        logger.info(
            f"Dropped {dropped} rows with no target_return "
            "(boundary of price history)."
        )

    # ── Save final snapshot ────────────────────────────────────────────────────
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    ts         = datetime.today().strftime("%Y%m%d_%H%M%S")
    final_path = os.path.join(PROCESSED_DIR, f"master_{ts}.parquet")
    master.to_parquet(final_path, index=False)

    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info(f"  Rows           : {len(master)}")
    logger.info(f"  Columns        : {master.shape[1]}")
    logger.info(f"  Tickers        : {master['ticker'].nunique()}")
    logger.info(f"  Date range     : {master['earnings_date'].min().date()} → {master['earnings_date'].max().date()}")
    logger.info(f"  Transcript cov : {master['has_transcript'].mean()*100:.1f}%")
    logger.info(f"  Saved to       : {final_path}")
    logger.info("=" * 60)

    return master


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Earnings prediction data pipeline"
    )
    parser.add_argument(
        "--test",
        action  = "store_true",
        help    = "Run on 5-ticker sample only",
    )
    parser.add_argument(
        "--tickers",
        nargs   = "+",
        default = None,
        help    = "Run on specific tickers e.g. --tickers AAPL MSFT",
    )
    parser.add_argument(
        "--rebuild",
        action  = "store_true",
        help    = "Force re-fetch all data, ignore snapshots",
    )
    parser.add_argument(
        "--no-finbert",
        action  = "store_true",
        help    = "Skip FinBERT encoding (fast test mode)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args    = parse_args()
    tickers = TEST_TICKERS if args.test else args.tickers

    master = run_pipeline(
        tickers     = tickers,
        rebuild_all = args.rebuild,
        use_finbert = not args.no_finbert,
    )

    if not master.empty:
        print(f"\nMaster dataset shape: {master.shape}")
        print(master[["ticker", "earnings_date", "target_return"]].head(10))