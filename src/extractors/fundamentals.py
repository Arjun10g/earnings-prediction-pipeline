"""
fundamentals.py
---------------
Fetches valuation, profitability, growth, liquidity, and macro features.

Sources:
  - yfinance .info          → static fundamentals snapshot
  - yfinance quarterly stmts → income statement + balance sheet
  - FRED API                → macro time series
  - SEC EDGAR form 4        → insider transactions
  - SEC EDGAR form 13F      → institutional ownership

One row per (ticker, earnings_date) — merges onto the earnings spine.
"""

import time
import threading
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from fredapi import Fred
from concurrent.futures import ThreadPoolExecutor, as_completed
from src.utils.logger import get_logger, log_pipeline_header, snapshot_path
from configs.config import (
    START_DATE, END_DATE, RAW_DIR,
    FRED_API_KEY, FRED_SERIES,
)

logger = get_logger(__name__)

EDGAR_HEADERS   = {"User-Agent": "earnings-pipeline research@example.com"}

# Shared rate limiter — 5 req/s, burst of 5 (EDGAR allows 10 req/s)
_EDGAR_LIMITER  = None
_LIMITER_LOCK   = threading.Lock()

def _get_limiter():
    global _EDGAR_LIMITER
    if _EDGAR_LIMITER is None:
        with _LIMITER_LOCK:
            if _EDGAR_LIMITER is None:
                from src.extractors.transcripts import _TokenBucket
                _EDGAR_LIMITER = _TokenBucket(rate=5, capacity=5)
    return _EDGAR_LIMITER
EDGAR_SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik}.json"
EDGAR_FORM4     = "https://efts.sec.gov/LATEST/search-index?q=%22form+4%22&dateRange=custom&startdt={start}&enddt={end}&entity={ticker}&forms=4"


# ── yfinance static fundamentals ──────────────────────────────────────────────

YFINANCE_FUNDAMENTAL_FIELDS = {
    # Valuation
    "trailingPE"                    : "pe_trailing",
    "forwardPE"                     : "pe_forward",
    "pegRatio"                      : "peg_ratio",
    "priceToBook"                   : "price_to_book",
    "priceToSalesTrailing12Months"  : "price_to_sales",
    "enterpriseToEbitda"            : "ev_to_ebitda",
    "enterpriseToRevenue"           : "ev_to_revenue",
    "enterpriseValue"               : "enterprise_value",

    # Profitability
    "returnOnEquity"                : "roe",
    "returnOnAssets"                : "roa",
    "profitMargins"                 : "net_margin",
    "operatingMargins"              : "operating_margin",
    "grossMargins"                  : "gross_margin",
    "ebitdaMargins"                 : "ebitda_margin",

    # Growth
    "revenueGrowth"                 : "revenue_growth_yoy",
    "earningsGrowth"                : "earnings_growth_yoy",
    "revenuePerShare"               : "revenue_per_share",
    "earningsPerShare"              : "eps_ttm",

    # Liquidity and leverage
    "currentRatio"                  : "current_ratio",
    "quickRatio"                    : "quick_ratio",
    "debtToEquity"                  : "debt_to_equity",
    "totalDebt"                     : "total_debt",
    "totalCash"                     : "total_cash",
    "freeCashflow"                  : "free_cashflow",
    "operatingCashflow"             : "operating_cashflow",

    # Market structure
    "marketCap"                     : "market_cap",
    "beta"                          : "beta",
    "shortRatio"                    : "short_ratio",
    "shortPercentOfFloat"           : "short_pct_float",
    "sharesOutstanding"             : "shares_outstanding",
    "floatShares"                   : "float_shares",
    "impliedSharesOutstanding"      : "shares_implied",

    # Dividends
    "dividendYield"                 : "dividend_yield",
    "payoutRatio"                   : "payout_ratio",
    "fiveYearAvgDividendYield"      : "dividend_yield_5y_avg",

    # Analyst coverage
    "numberOfAnalystOpinions"       : "analyst_count",
    "targetMeanPrice"               : "analyst_target_mean",
    "targetHighPrice"               : "analyst_target_high",
    "targetLowPrice"                : "analyst_target_low",
    "recommendationMean"            : "analyst_rec_mean",
}


def fetch_yfinance_fundamentals(ticker: str) -> dict:
    """
    Pulls all mapped fields from yfinance .info for a given ticker.
    Adds derived features: log_market_cap, analyst_upside_pct,
    analyst_target_range_pct.
    Returns a flat dict — one row worth of features.
    """
    try:
        info   = yf.Ticker(ticker).info
        record = {"ticker": ticker}

        for yf_key, col_name in YFINANCE_FUNDAMENTAL_FIELDS.items():
            record[col_name] = info.get(yf_key, None)

        # Derived — log market cap
        market_cap = record.get("market_cap")
        if market_cap and market_cap > 0:
            record["log_market_cap"] = float(np.log(market_cap))

        # Derived — analyst upside/downside vs current price
        current_price = (
            info.get("currentPrice") or
            info.get("regularMarketPrice")
        )
        target_mean = record.get("analyst_target_mean")
        target_high = record.get("analyst_target_high")
        target_low  = record.get("analyst_target_low")

        if current_price and current_price > 0:
            if target_mean:
                record["analyst_upside_pct"] = (
                    (target_mean - current_price) / current_price * 100
                )
            if target_high and target_low:
                record["analyst_target_range_pct"] = (
                    (target_high - target_low) / current_price * 100
                )

        # Derived — debt/cash ratio
        total_debt = record.get("total_debt")
        total_cash = record.get("total_cash")
        if total_debt and total_cash and total_cash > 0:
            record["net_debt_to_cash"] = total_debt / total_cash

        # Derived — free cash flow yield
        fcf = record.get("free_cashflow")
        if fcf and market_cap and market_cap > 0:
            record["fcf_yield"] = fcf / market_cap * 100

        return record

    except Exception as e:
        logger.warning(f"{ticker}: yfinance fundamentals failed — {e}")
        return {"ticker": ticker}


# ── yfinance quarterly financials ─────────────────────────────────────────────

def fetch_quarterly_financials(ticker: str) -> pd.DataFrame:
    """
    Pulls quarterly income statement and balance sheet metrics.
    Returns a DataFrame indexed by quarter end date with one row per quarter.
    """
    try:
        tkr     = yf.Ticker(ticker)
        income  = tkr.quarterly_income_stmt
        balance = tkr.quarterly_balance_sheet

        if income is None or income.empty:
            return pd.DataFrame()

        records = []

        for col in income.columns:
            row = {"ticker": ticker, "period_date": col}

            # Income statement fields
            income_fields = {
                "Total Revenue"         : "q_revenue",
                "Net Income"            : "q_net_income",
                "Operating Income"      : "q_operating_income",
                "Gross Profit"          : "q_gross_profit",
                "EBITDA"                : "q_ebitda",
                "Basic EPS"             : "q_eps_basic",
                "Diluted EPS"           : "q_eps_diluted",
                "Interest Expense"      : "q_interest_expense",
                "Research And Development": "q_rd_expense",
            }
            for field, col_name in income_fields.items():
                row[col_name] = (
                    income.at[field, col]
                    if field in income.index else None
                )

            # Balance sheet fields
            if balance is not None and not balance.empty and col in balance.columns:
                balance_fields = {
                    "Total Assets"                          : "q_total_assets",
                    "Total Liabilities Net Minority Interest": "q_total_liabilities",
                    "Stockholders Equity"                   : "q_equity",
                    "Total Debt"                            : "q_total_debt",
                    "Cash And Cash Equivalents"             : "q_cash",
                    "Inventory"                             : "q_inventory",
                    "Accounts Receivable"                   : "q_accounts_receivable",
                }
                for field, col_name in balance_fields.items():
                    row[col_name] = (
                        balance.at[field, col]
                        if field in balance.index else None
                    )

            # Derived quarterly ratios
            if row.get("q_revenue") and row.get("q_revenue") > 0:
                if row.get("q_gross_profit"):
                    row["q_gross_margin"] = (
                        row["q_gross_profit"] / row["q_revenue"] * 100
                    )
                if row.get("q_net_income"):
                    row["q_net_margin"] = (
                        row["q_net_income"] / row["q_revenue"] * 100
                    )
                if row.get("q_rd_expense"):
                    row["q_rd_intensity"] = (
                        abs(row["q_rd_expense"]) / row["q_revenue"] * 100
                    )

            records.append(row)

        df = pd.DataFrame(records)
        df["period_date"] = pd.to_datetime(df["period_date"])
        df = df.sort_values("period_date").reset_index(drop=True)

        # QoQ revenue growth
        df["q_revenue_qoq_pct"] = df["q_revenue"].pct_change(1) * 100
        df["q_revenue_yoy_pct"] = df["q_revenue"].pct_change(4) * 100

        return df

    except Exception as e:
        logger.warning(f"{ticker}: quarterly financials failed — {e}")
        return pd.DataFrame()


# ── FRED macro features ────────────────────────────────────────────────────────

def build_macro_features(
    start: str = START_DATE,
    end  : str = END_DATE,
) -> pd.DataFrame:
    """
    Fetches all FRED series defined in config.
    Returns a daily date-indexed DataFrame, forward-filled for weekends.
    Adds yield curve slope (10Y - 2Y) as derived feature.
    """
    logger.info("Fetching macro features from FRED...")

    if not FRED_API_KEY:
        logger.warning(
            "FRED_API_KEY not set. Skipping macro features. "
            "Set it in pipeline/.env as FRED_API_KEY=your_key"
        )
        return pd.DataFrame()

    fred   = Fred(api_key=FRED_API_KEY)
    frames = {}

    for col_name, series_id in FRED_SERIES.items():
        try:
            series = fred.get_series(
                series_id,
                observation_start = start,
                observation_end   = end,
            )
            frames[col_name] = series
            logger.info(f"  FRED: {series_id} ({col_name}) — {len(series)} obs.")
            time.sleep(0.2)
        except Exception as e:
            logger.warning(f"  FRED {series_id} failed — {e}")

    if not frames:
        return pd.DataFrame()

    df = pd.DataFrame(frames)
    df = df.reindex(
        pd.date_range(start, end, freq="D")
    ).ffill()

    # Derived — yield curve slope (2s10s spread)
    if "yield_10y" in df.columns and "yield_2y" in df.columns:
        df["yield_curve_slope"] = df["yield_10y"] - df["yield_2y"]

    # Derived — CPI month-over-month change
    if "cpi_yoy" in df.columns:
        df["cpi_mom"] = df["cpi_yoy"].pct_change() * 100

    logger.info(
        f"Macro features complete: {df.shape[1]} series, "
        f"{len(df)} daily observations."
    )
    return df


# ── SEC EDGAR insider transactions ────────────────────────────────────────────

EDGAR_FORM4_BATCH = (
    "https://efts.sec.gov/LATEST/search-index?q=%22form+4%22"
    "&dateRange=custom&startdt={start}&enddt={end}"
    "&entity={ticker}&forms=4&hits.hits._source=period_of_report,shares"
    "&hits.hits.total=1000"
)

_INSIDER_DEFAULT = {
    "insider_buy_count"   : 0,
    "insider_sell_count"  : 0,
    "insider_net_shares"  : 0,
    "has_insider_activity": 0,
}


def fetch_insider_activity_batch(
    ticker        : str,
    earnings_dates: list,
    lookback_days : int = 90,
) -> dict[pd.Timestamp, dict]:
    """
    Fetches ALL Form 4 filings for a ticker over the full date range in ONE
    EDGAR request, then slices locally per earnings date.
    Returns a dict mapping earnings_date -> insider feature dict.
    """
    if not earnings_dates:
        return {}

    try:
        start = (
            min(earnings_dates) - pd.Timedelta(days=lookback_days)
        ).strftime("%Y-%m-%d")
        end   = max(earnings_dates).strftime("%Y-%m-%d")

        url  = EDGAR_FORM4_BATCH.format(
            start=start, end=end, ticker=ticker
        )
        _get_limiter().acquire()
        resp = requests.get(url, headers=EDGAR_HEADERS, timeout=15)
        if not resp.text.strip():
            return {d: dict(_INSIDER_DEFAULT) for d in earnings_dates}
        hits = resp.json().get("hits", {}).get("hits", [])

        if not hits:
            return {d: dict(_INSIDER_DEFAULT) for d in earnings_dates}

        # Parse all transactions into a DataFrame for fast slicing
        rows = []
        for hit in hits:
            src    = hit.get("_source", {})
            src_str = str(src).lower()
            try:
                period = pd.Timestamp(src.get("period_of_report", ""))
            except Exception:
                continue
            shares = float(src.get("shares", 0) or 0)
            is_buy  = "purchase" in src_str
            is_sell = "sale" in src_str and not is_buy
            rows.append({"date": period, "shares": shares,
                         "is_buy": is_buy, "is_sell": is_sell})

        txn_df = pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["date", "shares", "is_buy", "is_sell"]
        )

        result = {}
        for edate in earnings_dates:
            window_start = edate - pd.Timedelta(days=lookback_days)
            if txn_df.empty:
                result[edate] = dict(_INSIDER_DEFAULT)
                continue
            mask  = (txn_df["date"] >= window_start) & (txn_df["date"] <= edate)
            chunk = txn_df[mask]
            buys  = chunk[chunk["is_buy"]]
            sells = chunk[chunk["is_sell"]]
            result[edate] = {
                "insider_buy_count"   : int(len(buys)),
                "insider_sell_count"  : int(len(sells)),
                "insider_net_shares"  : float(
                    buys["shares"].sum() - sells["shares"].sum()
                ),
                "has_insider_activity": int(len(buys) + len(sells) > 0),
            }
        return result

    except Exception as e:
        logger.warning(f"{ticker}: insider batch fetch failed — {e}")
        return {d: dict(_INSIDER_DEFAULT) for d in earnings_dates}


# ── Master fundamentals builder ────────────────────────────────────────────────

def build_fundamentals_dataset(
    universe     : pd.DataFrame,
    earnings_df  : pd.DataFrame,
    save_snapshot: bool = True,
    pause        : float = 0.4,
) -> pd.DataFrame:
    """
    For each earnings event:
      1. Snap most recent yfinance .info fundamentals
      2. Snap most recent quarterly financials as of earnings date
      3. Snap macro features as of earnings date
      4. Fetch insider activity in 90 days prior

    Returns one row per (ticker, earnings_date) with all fundamental
    features attached — ready to merge onto the earnings spine.
    """
    log_pipeline_header(logger, "Fundamentals Dataset Builder")

    # Build macro features once — date-indexed, reused for all tickers
    macro_df = build_macro_features()

    all_records = []
    total       = len(universe)
    universe_rows = list(universe.iterrows())

    def _process_ticker(args):
        i, urow = args
        ticker = urow["ticker"]
        cik    = urow.get("cik", None)

        static   = fetch_yfinance_fundamentals(ticker)
        qrtly_df = fetch_quarterly_financials(ticker)

        t_earnings = earnings_df[
            earnings_df["ticker"] == ticker
        ].sort_values("earnings_date")

        if t_earnings.empty:
            return []

        # Batch insider fetch — one EDGAR call per ticker
        edates = [pd.Timestamp(r["earnings_date"]) for _, r in t_earnings.iterrows()]
        insider_map = (
            fetch_insider_activity_batch(ticker, edates)
            if pd.notna(cik) else {}
        )

        records = []
        for _, erow in t_earnings.iterrows():
            edate  = pd.Timestamp(erow["earnings_date"])
            record = {"ticker": ticker, "earnings_date": edate}

            record.update({k: v for k, v in static.items() if k != "ticker"})

            if not qrtly_df.empty:
                prior_q = qrtly_df[qrtly_df["period_date"] <= edate]
                if not prior_q.empty:
                    latest_q = prior_q.iloc[-1].to_dict()
                    record.update({
                        k: v for k, v in latest_q.items()
                        if k not in ("ticker", "period_date")
                    })
                    if len(prior_q) >= 2:
                        prev_eps = prior_q.iloc[-2].get("q_eps_diluted")
                        curr_eps = prior_q.iloc[-1].get("q_eps_diluted")
                        if prev_eps and curr_eps and prev_eps != 0:
                            record["eps_qoq_growth"] = (
                                (curr_eps - prev_eps) / abs(prev_eps) * 100
                            )

            if not macro_df.empty:
                prior_macro = macro_df[macro_df.index <= edate]
                if not prior_macro.empty:
                    record.update({
                        f"macro_{k}": v
                        for k, v in prior_macro.iloc[-1].to_dict().items()
                    })

            record.update(insider_map.get(edate, dict(_INSIDER_DEFAULT)))
            records.append(record)

        return records

    completed = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(_process_ticker, (i, urow)): urow["ticker"]
            for i, (_, urow) in enumerate(universe_rows, 1)
        }
        for fut in as_completed(futures):
            ticker = futures[fut]
            completed += 1
            try:
                rows = fut.result()
                all_records.extend(rows)
                logger.info(f"[{completed}/{total}] {ticker} — {len(rows)} events")
            except Exception as e:
                logger.warning(f"[{completed}/{total}] {ticker} failed: {e}")

    if not all_records:
        logger.error("No fundamental data collected.")
        return pd.DataFrame()

    result = pd.DataFrame(all_records)
    result = result.sort_values(
        ["ticker", "earnings_date"]
    ).reset_index(drop=True)

    logger.info(
        f"Fundamentals complete: {len(result)} rows, "
        f"{result.shape[1]} columns."
    )

    if save_snapshot:
        path = snapshot_path("fundamentals", RAW_DIR)
        result.to_parquet(path, index=False)
        logger.info(f"Fundamentals snapshot saved: {path}")

    return result


# ── Loader ─────────────────────────────────────────────────────────────────────

def load_latest_fundamentals() -> pd.DataFrame:
    """
    Loads the most recent fundamentals snapshot from data/raw/.
    """
    import os
    import glob

    pattern = os.path.join(RAW_DIR, "fundamentals_*.parquet")
    files   = sorted(glob.glob(pattern))

    if not files:
        logger.warning("No fundamentals snapshot found.")
        return pd.DataFrame()

    latest = files[-1]
    logger.info(f"Loading fundamentals from snapshot: {latest}")
    return pd.read_parquet(latest)