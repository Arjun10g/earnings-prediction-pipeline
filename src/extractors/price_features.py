"""
price_features.py
-----------------
Fetches OHLCV data and computes all technical indicators per ticker.
Uses the `ta` library (replaces pandas-ta for Python 3.11+ compatibility).

Indicators computed:
  - WMA 12, WMA 45, EMA 200
  - Price location relative to each MA
  - MA alignment regime flag
  - RSI 14
  - ATR 14 (absolute + % of price)
  - MACD (line, signal, histogram)
  - Bollinger Bands (upper, lower, width, %B)
  - OBV
  - Historical volatility (20d, 60d annualised)
  - Price momentum (20d, 60d)
  - 52-week high/low position

Target variable:
  - 5-day forward return from earnings close
"""

import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import ta
import yfinance as yf
from src.utils.logger import get_logger, log_pipeline_header, snapshot_path
from configs.config import (
    START_DATE, END_DATE, RAW_DIR,
    WMA_SHORT, WMA_LONG, EMA_TREND,
    RSI_PERIOD, ATR_PERIOD,
    MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    BB_PERIOD, BB_STD,
    FORWARD_DAYS,
    SECTOR_ETFS, MARKET_PROXIES,
)

logger = get_logger(__name__)


# ── Raw OHLCV ──────────────────────────────────────────────────────────────────

def fetch_ohlcv(
    ticker : str,
    start  : str = START_DATE,
    end    : str = END_DATE,
) -> pd.DataFrame:
    """
    Downloads adjusted OHLCV from yfinance.
    Returns a DataFrame indexed by date with lowercase column names.
    Returns empty DataFrame on failure.
    """
    try:
        df = yf.download(
            ticker,
            start             = start,
            end               = end,
            auto_adjust       = True,
            progress          = False,
            multi_level_index = False,
        )

        if df is None or df.empty:
            logger.warning(f"{ticker}: empty OHLCV returned.")
            return pd.DataFrame()

        df.index   = pd.to_datetime(df.index)
        df.columns = [c.lower() for c in df.columns]
        df["ticker"] = ticker
        return df

    except Exception as e:
        logger.warning(f"{ticker}: OHLCV fetch failed — {e}")
        return pd.DataFrame()


# ── WMA helper (ta library does not include WMA) ───────────────────────────────

def weighted_moving_average(series: pd.Series, period: int) -> pd.Series:
    """
    Computes Weighted Moving Average manually.
    Weights increase linearly — most recent bar has weight=period.
    """
    weights = np.arange(1, period + 1, dtype=float)

    return series.rolling(period).apply(
        lambda x: np.dot(x, weights) / weights.sum(),
        raw=True,
    )


# ── Technical indicators ───────────────────────────────────────────────────────

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes all technical indicators on a OHLCV DataFrame.
    Expects columns: open, high, low, close, volume.
    Returns the same DataFrame with indicator columns appended.
    """
    if df.empty:
        return df.copy()

    df = df.copy().sort_index()

    close  = df["close"]
    high   = df["high"]
    low    = df["low"]
    volume = df["volume"]

    # ── Moving averages ────────────────────────────────────────────────────────
    df[f"wma_{WMA_SHORT}"] = weighted_moving_average(close, WMA_SHORT)
    df[f"wma_{WMA_LONG}"]  = weighted_moving_average(close, WMA_LONG)
    df[f"ema_{EMA_TREND}"] = ta.trend.ema_indicator(close, window=EMA_TREND)

    # Price location relative to each MA (+ = above, - = below)
    df[f"pct_above_wma{WMA_SHORT}"] = (
        (close - df[f"wma_{WMA_SHORT}"]) / df[f"wma_{WMA_SHORT}"] * 100
    )
    df[f"pct_above_wma{WMA_LONG}"] = (
        (close - df[f"wma_{WMA_LONG}"]) / df[f"wma_{WMA_LONG}"] * 100
    )
    df[f"pct_above_ema{EMA_TREND}"] = (
        (close - df[f"ema_{EMA_TREND}"]) / df[f"ema_{EMA_TREND}"] * 100
    )

    # MA bullish alignment: WMA12 > WMA45 > EMA200
    df["ma_bullish_alignment"] = (
        (df[f"wma_{WMA_SHORT}"] > df[f"wma_{WMA_LONG}"]) &
        (df[f"wma_{WMA_LONG}"]  > df[f"ema_{EMA_TREND}"])
    ).astype(int)

    # ── RSI ────────────────────────────────────────────────────────────────────
    df[f"rsi_{RSI_PERIOD}"] = ta.momentum.rsi(close, window=RSI_PERIOD)

    # RSI regime flags
    df["rsi_oversold"]  = (df[f"rsi_{RSI_PERIOD}"] < 30).astype(int)
    df["rsi_overbought"] = (df[f"rsi_{RSI_PERIOD}"] > 70).astype(int)

    # ── ATR ────────────────────────────────────────────────────────────────────
    df["atr_14"]     = ta.volatility.average_true_range(
        high, low, close, window=ATR_PERIOD
    )
    df["atr_14_pct"] = df["atr_14"] / close * 100   # normalised by price

    # ── MACD ───────────────────────────────────────────────────────────────────
    macd_ind            = ta.trend.MACD(
        close,
        window_slow   = MACD_SLOW,
        window_fast   = MACD_FAST,
        window_sign   = MACD_SIGNAL,
    )
    df["macd"]          = macd_ind.macd()
    df["macd_signal"]   = macd_ind.macd_signal()
    df["macd_hist"]     = macd_ind.macd_diff()
    df["macd_crossover"] = (
        (df["macd"] > df["macd_signal"]) &
        (df["macd"].shift(1) <= df["macd_signal"].shift(1))
    ).astype(int)

    # ── Bollinger Bands ────────────────────────────────────────────────────────
    bb_ind          = ta.volatility.BollingerBands(
        close,
        window    = BB_PERIOD,
        window_dev= BB_STD,
    )
    df["bb_upper"]  = bb_ind.bollinger_hband()
    df["bb_lower"]  = bb_ind.bollinger_lband()
    df["bb_mid"]    = bb_ind.bollinger_mavg()
    df["bb_width"]  = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"] * 100
    df["bb_pct"]    = bb_ind.bollinger_pband()   # %B — 0=lower band, 1=upper

    # ── OBV ────────────────────────────────────────────────────────────────────
    df["obv"] = ta.volume.on_balance_volume(close, volume)

    # OBV 20-day momentum (trend in volume flow)
    df["obv_momentum_20d"] = df["obv"].pct_change(20) * 100

    # ── Historical volatility ──────────────────────────────────────────────────
    log_ret             = np.log(close / close.shift(1))
    df["hist_vol_20d"]  = log_ret.rolling(20).std()  * np.sqrt(252) * 100
    df["hist_vol_60d"]  = log_ret.rolling(60).std()  * np.sqrt(252) * 100

    # ── Price momentum ─────────────────────────────────────────────────────────
    df["momentum_20d"]  = close.pct_change(20)  * 100
    df["momentum_60d"]  = close.pct_change(60)  * 100
    df["momentum_5d"]   = close.pct_change(5)   * 100

    # ── 52-week high / low position ────────────────────────────────────────────
    df["52w_high"]          = close.rolling(252).max()
    df["52w_low"]           = close.rolling(252).min()
    df["pct_from_52w_high"] = (close - df["52w_high"]) / df["52w_high"] * 100
    df["pct_from_52w_low"]  = (close - df["52w_low"])  / df["52w_low"]  * 100

    # ── Volume features ────────────────────────────────────────────────────────
    df["volume_sma_20d"]    = volume.rolling(20).mean()
    df["volume_ratio"]      = volume / df["volume_sma_20d"]  # relative volume

    return df


# ── Target variable ────────────────────────────────────────────────────────────

def compute_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes the 5-day forward return from earnings close.
    target_return = (close[t+5] - close[t]) / close[t] * 100

    Last FORWARD_DAYS rows will have NaN targets — expected and handled
    downstream by dropping rows with no target.
    """
    df = df.copy().sort_index()
    df["close_forward"] = df["close"].shift(-FORWARD_DAYS)
    df["target_return"] = (
        (df["close_forward"] - df["close"]) / df["close"] * 100
    )
    return df


# ── Snapshot features at earnings date ────────────────────────────────────────

def snapshot_at_earnings(
    ohlcv_df      : pd.DataFrame,
    earnings_dates: pd.Series,
    ticker        : str,
) -> pd.DataFrame:
    """
    For each earnings date, snaps the feature row from the OHLCV DataFrame.
    Uses the closest prior trading day if exact date is not a trading day
    (e.g. earnings released on a weekend or holiday).
    """
    if ohlcv_df.empty or not isinstance(ohlcv_df.index, pd.DatetimeIndex):
        return pd.DataFrame()

    ohlcv_df = ohlcv_df.sort_index()
    records  = []

    for date in earnings_dates:
        prior = ohlcv_df[ohlcv_df.index <= pd.Timestamp(date)]

        if prior.empty:
            logger.warning(f"{ticker}: no price data before {date} — skipping.")
            continue

        row                  = prior.iloc[-1].copy()
        row["earnings_date"] = pd.Timestamp(date)
        row["ticker"]        = ticker
        records.append(row)

    if not records:
        return pd.DataFrame()

    return pd.DataFrame(records).reset_index(drop=True)


# ── Market temperature ─────────────────────────────────────────────────────────

def fetch_market_temperature(
    start: str = START_DATE,
    end  : str = END_DATE,
) -> pd.DataFrame:
    """
    Fetches SPY, VIX, and 10Y yield.
    Returns a date-indexed DataFrame of market temperature signals.
    """
    logger.info("Fetching market temperature signals...")
    frames = {}

    for name, ticker in MARKET_PROXIES.items():
        df = fetch_ohlcv(ticker, start=start, end=end)
        if df.empty:
            continue

        if name == "spy":
            frames["spy_return_5d"]  = df["close"].pct_change(5)  * 100
            frames["spy_return_20d"] = df["close"].pct_change(20) * 100
            frames["spy_vol_20d"]    = (
                np.log(df["close"] / df["close"].shift(1))
                .rolling(20).std() * np.sqrt(252) * 100
            )
        elif name == "vix":
            frames["vix_level"]      = df["close"]
            frames["vix_change_5d"]  = df["close"].pct_change(5) * 100
        elif name == "tnx":
            frames["yield_10y"]      = df["close"]

        time.sleep(0.3)

    if not frames:
        logger.warning("No market temperature data fetched.")
        return pd.DataFrame()

    return pd.DataFrame(frames).ffill()


# ── Sector temperature ─────────────────────────────────────────────────────────

def fetch_sector_temperature(
    start: str = START_DATE,
    end  : str = END_DATE,
) -> pd.DataFrame:
    """
    Fetches all sector ETFs and computes 20-day rolling return per sector.
    Returns a date-indexed DataFrame — one column per sector ETF.
    """
    logger.info("Fetching sector temperature signals...")
    frames = {}

    for sector, etf in SECTOR_ETFS.items():
        df = fetch_ohlcv(etf, start=start, end=end)
        if df.empty:
            continue

        col            = f"sector_ret_20d_{etf.lower()}"
        frames[col]    = df["close"].pct_change(20) * 100
        time.sleep(0.2)

    if not frames:
        logger.warning("No sector temperature data fetched.")
        return pd.DataFrame()

    return pd.DataFrame(frames).ffill()


# ── Master price feature builder ───────────────────────────────────────────────

def build_price_features(
    universe     : pd.DataFrame,
    earnings_df  : pd.DataFrame,
    save_snapshot: bool = True,
    pause        : float = 0.0,
    max_workers  : int  = 8,
) -> pd.DataFrame:
    """
    For each ticker in universe:
      1. Fetch OHLCV
      2. Compute all technical indicators
      3. Compute target variable (5-day forward return)
      4. Snap feature row at each earnings date

    Returns one row per earnings event with all price features attached.
    """
    log_pipeline_header(logger, "Price Feature Builder")

    total       = len(universe)
    ticker_rows = [(row["ticker"], row) for _, row in universe.iterrows()]

    def _process_ticker(args):
        ticker, row = args
        ohlcv = fetch_ohlcv(ticker)
        if ohlcv.empty:
            return None

        ohlcv = compute_indicators(ohlcv)
        ohlcv = compute_target(ohlcv)

        ticker_dates = earnings_df[
            earnings_df["ticker"] == ticker
        ]["earnings_date"]

        if ticker_dates.empty:
            return None

        snap = snapshot_at_earnings(ohlcv, ticker_dates, ticker)
        return snap if not snap.empty else None

    all_records = []
    completed   = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_process_ticker, args): args[0]
            for args in ticker_rows
        }
        for fut in as_completed(futures):
            ticker = futures[fut]
            completed += 1
            try:
                snap = fut.result()
                if snap is not None:
                    all_records.append(snap)
                logger.info(f"[{completed}/{total}] {ticker}")
            except Exception as e:
                logger.warning(f"[{completed}/{total}] {ticker} failed: {e}")

    if not all_records:
        logger.error("No price features collected.")
        return pd.DataFrame()

    result = pd.concat(all_records, ignore_index=True)
    result = result.sort_values(
        ["ticker", "earnings_date"]
    ).reset_index(drop=True)

    logger.info(
        f"Price features complete: {len(result)} rows, "
        f"{result.shape[1]} columns."
    )

    if save_snapshot:
        path = snapshot_path("price_features", RAW_DIR)
        result.to_parquet(path, index=False)
        logger.info(f"Price features snapshot saved: {path}")

    return result


# ── Loader ─────────────────────────────────────────────────────────────────────

def load_latest_price_features() -> pd.DataFrame:
    """
    Loads the most recent price features snapshot from data/raw/.
    """
    import os
    import glob

    pattern = os.path.join(RAW_DIR, "price_features_*.parquet")
    files   = sorted(glob.glob(pattern))

    if not files:
        logger.warning("No price features snapshot found.")
        return pd.DataFrame()

    latest = files[-1]
    logger.info(f"Loading price features from snapshot: {latest}")
    return pd.read_parquet(latest)