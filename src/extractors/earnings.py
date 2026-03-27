"""
earnings.py
-----------
Fetches earnings dates, EPS actuals vs estimates, revenue surprise,
EPS diluted from SEC EDGAR, and guidance flags per ticker.

One row per earnings event — this is the spine that all other
extractors join onto by (ticker, earnings_date).
"""

import time
import requests
import pandas as pd
import yfinance as yf
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from src.utils.logger import get_logger, log_pipeline_header, snapshot_path
from configs.config import START_DATE, END_DATE, RAW_DIR

logger = get_logger(__name__)

EDGAR_HEADERS    = {"User-Agent": "earnings-pipeline research@example.com"}
EDGAR_FACTS_URL  = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"


# ── yfinance earnings history ──────────────────────────────────────────────────

def fetch_earnings_yfinance(ticker: str) -> pd.DataFrame:
    """
    Fetches quarterly earnings history from yfinance using get_earnings_dates,
    which returns up to 10+ years of history (vs earnings_history's 4 quarters).
    Returns columns: ticker, earnings_date, eps_estimate, eps_actual,
                     eps_surprise_pct.
    """
    try:
        # get_earnings_dates(limit=N) returns up to N rows — 20 quarters = ~5 years
        hist = yf.Ticker(ticker).get_earnings_dates(limit=20)

        if hist is None or hist.empty:
            logger.warning(f"{ticker}: no earnings dates in yfinance.")
            return pd.DataFrame()

        df = hist.reset_index().rename(columns={
            "Earnings Date"  : "earnings_date",
            "EPS Estimate"   : "eps_estimate",
            "Reported EPS"   : "eps_actual",
            "Surprise(%)"    : "eps_surprise_pct",
        })

        df["ticker"]        = ticker
        df["earnings_date"] = pd.to_datetime(df["earnings_date"]).dt.tz_localize(None)

        # Drop future dates with no actual EPS reported yet
        df = df[df["eps_actual"].notna()]

        df = df[df["earnings_date"] >= START_DATE]
        df = df[df["earnings_date"] <= END_DATE]

        return df[[
            "ticker", "earnings_date",
            "eps_estimate", "eps_actual", "eps_surprise_pct"
        ]].reset_index(drop=True)

    except Exception as e:
        logger.warning(f"{ticker}: yfinance earnings fetch failed — {e}")
        return pd.DataFrame()


# ── yfinance revenue ───────────────────────────────────────────────────────────

def fetch_revenue_yfinance(ticker: str) -> pd.DataFrame:
    """
    Fetches quarterly revenue and computes YoY growth from
    yfinance quarterly income statement.
    Returns columns: ticker, earnings_date, revenue_actual, revenue_yoy_pct.
    """
    try:
        financials = yf.Ticker(ticker).quarterly_income_stmt

        if financials is None or financials.empty:
            return pd.DataFrame()

        if "Total Revenue" not in financials.index:
            return pd.DataFrame()

        rev = financials.loc["Total Revenue"].reset_index()
        rev.columns = ["earnings_date", "revenue_actual"]
        rev["ticker"]          = ticker
        rev["earnings_date"]   = pd.to_datetime(rev["earnings_date"])

        # YoY: compare to same quarter prior year (4 periods back)
        rev = rev.sort_values("earnings_date").reset_index(drop=True)
        rev["revenue_yoy_pct"] = rev["revenue_actual"].pct_change(4) * 100
        rev["revenue_qoq_pct"] = rev["revenue_actual"].pct_change(1) * 100

        return rev[[
            "ticker", "earnings_date",
            "revenue_actual", "revenue_yoy_pct", "revenue_qoq_pct"
        ]]

    except Exception as e:
        logger.warning(f"{ticker}: revenue fetch failed — {e}")
        return pd.DataFrame()


# ── SEC EDGAR EPS diluted ──────────────────────────────────────────────────────

def fetch_eps_edgar(ticker: str, cik: str) -> pd.DataFrame:
    """
    Pulls EPS diluted from SEC EDGAR XBRL company facts.
    Used as a supplement / fallback to yfinance EPS data.
    CIK is zero-padded to 10 digits automatically.
    Returns columns: ticker, earnings_date, eps_diluted_edgar.
    """
    try:
        cik_padded = str(cik).zfill(10)
        url        = EDGAR_FACTS_URL.format(cik=cik_padded)
        resp       = requests.get(url, headers=EDGAR_HEADERS, timeout=15)

        if resp.status_code != 200:
            logger.warning(f"{ticker}: EDGAR returned {resp.status_code}.")
            return pd.DataFrame()

        facts   = resp.json()
        us_gaap = facts.get("facts", {}).get("us-gaap", {})

        # Try both field names — companies report differently
        eps_data = (
            us_gaap.get("EarningsPerShareDiluted") or
            us_gaap.get("EarningsPerShareBasicAndDiluted")
        )

        if not eps_data:
            logger.warning(f"{ticker}: no EPS diluted in EDGAR facts.")
            return pd.DataFrame()

        units = eps_data.get("units", {}).get("USD/shares", [])
        if not units:
            return pd.DataFrame()

        df = pd.DataFrame(units)
        df = df[df["form"].isin(["10-Q", "10-K"])].copy()
        df = df.rename(columns={
            "end" : "earnings_date",
            "val" : "eps_diluted_edgar",
        })

        df["ticker"]        = ticker
        df["earnings_date"] = pd.to_datetime(df["earnings_date"])
        df = df[df["earnings_date"] >= START_DATE]
        df = df[df["earnings_date"] <= END_DATE]

        return (
            df[["ticker", "earnings_date", "eps_diluted_edgar"]]
            .drop_duplicates("earnings_date")
            .sort_values("earnings_date")
            .reset_index(drop=True)
        )

    except Exception as e:
        logger.warning(f"{ticker}: EDGAR EPS fetch failed — {e}")
        return pd.DataFrame()


# ── Earnings beat streak ───────────────────────────────────────────────────────

def compute_beat_streak(earnings_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each earnings event, computes how many consecutive prior quarters
    the company beat EPS estimates. Requires eps_surprise_pct column.

    Adds column: beat_streak (int — 0 means current or prior was a miss).
    """
    if earnings_df.empty:
        return earnings_df.copy()

    df     = earnings_df.copy().sort_values(["ticker", "earnings_date"])
    streaks = []

    for _, group in df.groupby("ticker"):
        group      = group.sort_values("earnings_date").reset_index(drop=True)
        streak_col = []

        for i in range(len(group)):
            streak = 0
            for j in range(i - 1, -1, -1):
                surprise = group.loc[j, "eps_surprise_pct"]
                if pd.notna(surprise) and surprise > 0:
                    streak += 1
                else:
                    break
            streak_col.append(streak)

        group["beat_streak"] = streak_col
        streaks.append(group)

    return pd.concat(streaks, ignore_index=True)


# ── Guidance flag ──────────────────────────────────────────────────────────────

GUIDANCE_RAISE_KW    = [
    "raised", "raising", "increased guidance", "above guidance",
    "raised outlook", "raising guidance", "raise guidance",
]
GUIDANCE_LOWER_KW    = [
    "lowered", "reducing guidance", "below guidance", "cut guidance",
    "withdrew guidance", "withdrawing guidance", "reducing our outlook",
]
GUIDANCE_MAINTAIN_KW = [
    "reaffirm", "reaffirms", "maintained", "maintaining", "on track",
    "in line with", "consistent with our", "unchanged guidance",
]


def extract_guidance_flag(text: str) -> Optional[int]:
    """
    Rule-based guidance direction flag from transcript or press release text.
    Returns:
         1 = raised
         0 = maintained
        -1 = lowered
        None = not determinable
    """
    if not text:
        return None

    text_lower = text.lower()

    if any(kw in text_lower for kw in GUIDANCE_RAISE_KW):
        return 1
    if any(kw in text_lower for kw in GUIDANCE_LOWER_KW):
        return -1
    if any(kw in text_lower for kw in GUIDANCE_MAINTAIN_KW):
        return 0

    return None


# ── Master earnings builder ────────────────────────────────────────────────────

def build_earnings_dataset(
    universe     : pd.DataFrame,
    save_snapshot: bool = True,
    pause        : float = 0.0,
    max_workers  : int  = 6,
) -> pd.DataFrame:
    """
    For every ticker in universe:
      1. Fetch earnings dates + EPS surprise from yfinance
      2. Fetch quarterly revenue from yfinance
      3. Supplement EPS with SEC EDGAR where CIK is available
      4. Compute beat streak across quarters
      5. Merge into one row per earnings event

    Returns:
        DataFrame with one row per (ticker, earnings_date) — the spine
        that price_features, fundamentals, and transcripts join onto.
    """
    log_pipeline_header(logger, "Earnings Dataset Builder")

    total      = len(universe)
    univ_rows  = [(row["ticker"], row) for _, row in universe.iterrows()]

    def _process_ticker(args):
        ticker, row = args
        cik = row.get("cik", None)

        earnings_df = fetch_earnings_yfinance(ticker)
        if earnings_df.empty:
            return None

        revenue_df = fetch_revenue_yfinance(ticker)
        if not revenue_df.empty:
            earnings_df["earnings_date"] = earnings_df["earnings_date"].astype("datetime64[us]")
            revenue_df["earnings_date"]  = revenue_df["earnings_date"].astype("datetime64[us]")
            earnings_df = pd.merge_asof(
                earnings_df.sort_values("earnings_date"),
                revenue_df.sort_values("earnings_date"),
                on        = "earnings_date",
                by        = "ticker",
                direction = "nearest",
                tolerance = pd.Timedelta("45D"),
            )

        if pd.notna(cik):
            edgar_df = fetch_eps_edgar(ticker, str(int(cik)))
            if not edgar_df.empty:
                earnings_df["earnings_date"] = earnings_df["earnings_date"].astype("datetime64[us]")
                edgar_df["earnings_date"]    = edgar_df["earnings_date"].astype("datetime64[us]")
                earnings_df = pd.merge_asof(
                    earnings_df.sort_values("earnings_date"),
                    edgar_df.sort_values("earnings_date"),
                    on        = "earnings_date",
                    by        = "ticker",
                    direction = "nearest",
                    tolerance = pd.Timedelta("45D"),
                )

        earnings_df["sector"]         = row.get("sector")
        earnings_df["sub_industry"]   = row.get("sub_industry")
        earnings_df["market_cap"]     = row.get("market_cap")
        earnings_df["log_market_cap"] = row.get("log_market_cap")

        return earnings_df

    all_records = []
    completed   = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_process_ticker, args): args[0]
            for args in univ_rows
        }
        for fut in as_completed(futures):
            ticker = futures[fut]
            completed += 1
            try:
                df = fut.result()
                if df is not None:
                    all_records.append(df)
                logger.info(f"[{completed}/{total}] {ticker}")
            except Exception as e:
                logger.warning(f"[{completed}/{total}] {ticker} failed: {e}")

    if not all_records:
        logger.error("No earnings data collected across any ticker.")
        return pd.DataFrame()

    # ── Step 5: Combine and compute beat streak ────────────────────────────────
    combined = pd.concat(all_records, ignore_index=True)
    if combined.empty:
        return combined
    combined = combined.sort_values(["ticker", "earnings_date"]).reset_index(drop=True)
    combined = compute_beat_streak(combined)

    logger.info(
        f"Earnings dataset complete: {len(combined)} events "
        f"across {combined['ticker'].nunique()} tickers."
    )

    # ── Snapshot ───────────────────────────────────────────────────────────────
    if save_snapshot:
        path = snapshot_path("earnings", RAW_DIR)
        combined.to_parquet(path, index=False)
        logger.info(f"Earnings snapshot saved: {path}")

    return combined


# ── Loader ─────────────────────────────────────────────────────────────────────

def load_latest_earnings() -> pd.DataFrame:
    """
    Loads the most recent earnings snapshot from data/raw/.
    Use in downstream extractors to avoid re-fetching.
    """
    import os
    import glob

    pattern = os.path.join(RAW_DIR, "earnings_*.parquet")
    files   = sorted(glob.glob(pattern))

    if not files:
        logger.warning("No earnings snapshot found. Run build_earnings_dataset() first.")
        return pd.DataFrame()

    latest = files[-1]
    logger.info(f"Loading earnings from snapshot: {latest}")
    return pd.read_parquet(latest)