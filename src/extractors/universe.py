"""
universe.py
-----------
Fetches the S&P 500 constituent list and enriches each ticker
with sector, industry, and market metadata from yfinance.

Output: DataFrame with one row per ticker, used as the master
universe that all other extractors iterate over.
"""

import time
import pandas as pd
import yfinance as yf
from src.utils.logger import get_logger, log_pipeline_header, snapshot_path
from configs.config import MIN_MARKET_CAP, RAW_DIR

logger = get_logger(__name__)


# ── Wikipedia scrape ───────────────────────────────────────────────────────────

def get_sp500_tickers() -> pd.DataFrame:
    """
    Scrapes the current S&P 500 constituent table from Wikipedia.
    Returns a DataFrame with ticker, name, sector, sub_industry, cik.

    Note: yfinance uses dashes not dots — BRK.B becomes BRK-B.
    """
    logger.info("Fetching S&P 500 universe from Wikipedia...")

    import requests, io
    url      = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers  = {"User-Agent": "Mozilla/5.0 (compatible; earnings-pipeline/1.0)"}
    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()
    tables   = pd.read_html(io.StringIO(response.text))
    df     = tables[0]

    df = df.rename(columns={
        "Symbol"              : "ticker",
        "Security"            : "name",
        "GICS Sector"         : "sector",
        "GICS Sub-Industry"   : "sub_industry",
        "Headquarters Location": "headquarters",
        "Date added"          : "date_added",
        "CIK"                 : "cik",
        "Founded"             : "founded",
    })

    # Normalise ticker format for yfinance
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)

    logger.info(f"Found {len(df)} tickers in S&P 500.")
    return df[["ticker", "name", "sector", "sub_industry", "headquarters", "cik"]]


# ── yfinance enrichment ────────────────────────────────────────────────────────

YFINANCE_META_FIELDS = {
    "marketCap"           : "market_cap",
    "beta"                : "beta",
    "floatShares"         : "float_shares",
    "sharesOutstanding"   : "shares_outstanding",
    "shortRatio"          : "short_ratio",
    "shortPercentOfFloat" : "short_pct_float",
    "exchange"            : "exchange",
    "currency"            : "currency",
    "country"             : "country",
    "industry"            : "industry",
    "fullTimeEmployees"   : "employees",
}


def enrich_ticker(ticker: str) -> dict:
    """
    Pulls metadata for a single ticker from yfinance .info.
    Returns a flat dict. On failure returns a dict with just the ticker.
    """
    try:
        info   = yf.Ticker(ticker).info
        record = {"ticker": ticker}

        for yf_key, col_name in YFINANCE_META_FIELDS.items():
            record[col_name] = info.get(yf_key, None)

        # Derived
        market_cap = record.get("market_cap")
        if market_cap and market_cap > 0:
            import numpy as np
            record["log_market_cap"] = float(np.log(market_cap))

        return record

    except Exception as e:
        logger.warning(f"{ticker}: enrichment failed — {e}")
        return {"ticker": ticker}


def enrich_universe(tickers: list[str], pause: float = 0.3) -> pd.DataFrame:
    """
    Enriches a list of tickers with yfinance metadata.
    Filters out tickers below MIN_MARKET_CAP.
    """
    records = []
    total   = len(tickers)

    for i, ticker in enumerate(tickers):
        record = enrich_ticker(ticker)

        market_cap = record.get("market_cap")
        if market_cap and market_cap < MIN_MARKET_CAP:
            logger.info(f"[{i+1}/{total}] {ticker} skipped — market cap ${market_cap:,.0f} below threshold.")
            time.sleep(pause)
            continue

        logger.info(f"[{i+1}/{total}] {ticker} enriched — market cap ${market_cap:,.0f}" if market_cap else f"[{i+1}/{total}] {ticker} enriched.")
        records.append(record)
        time.sleep(pause)

    return pd.DataFrame(records)


# ── Master universe builder ────────────────────────────────────────────────────

def build_universe(save_snapshot: bool = True) -> pd.DataFrame:
    """
    Full universe pipeline:
      1. Scrape S&P 500 tickers from Wikipedia
      2. Enrich each with yfinance metadata
      3. Merge and filter by market cap
      4. Save versioned snapshot to data/raw/

    Returns:
        DataFrame with one row per ticker, all metadata attached.
    """
    log_pipeline_header(logger, "Universe Builder")

    # Step 1 — tickers from Wikipedia
    wiki_df  = get_sp500_tickers()
    tickers  = wiki_df["ticker"].tolist()

    # Step 2 — yfinance enrichment
    enrich_df = enrich_universe(tickers)

    if enrich_df.empty:
        logger.error("Enrichment returned no data. Check yfinance connectivity.")
        return pd.DataFrame()

    # Step 3 — merge
    universe = wiki_df.merge(enrich_df, on="ticker", how="inner")
    logger.info(f"Universe complete: {len(universe)} tickers after market cap filter.")

    # Step 4 — snapshot
    if save_snapshot:
        path = snapshot_path("universe", RAW_DIR)
        universe.to_parquet(path, index=False)
        logger.info(f"Universe snapshot saved: {path}")

    return universe


# ── Loader — use saved snapshot instead of re-fetching ────────────────────────

def load_latest_universe() -> pd.DataFrame:
    """
    Loads the most recent universe snapshot from data/raw/.
    Use this in downstream extractors to avoid re-fetching on every run.
    """
    import os
    import glob

    pattern = os.path.join(RAW_DIR, "universe_*.parquet")
    files   = sorted(glob.glob(pattern))

    if not files:
        logger.warning("No universe snapshot found — running build_universe().")
        return build_universe()

    latest = files[-1]
    logger.info(f"Loading universe from snapshot: {latest}")
    return pd.read_parquet(latest)