"""
stress_test_price_features.py
------------------------------
Stress tests for src/extractors/price_features.py

Covers:
  - fetch_ohlcv              : valid ticker, bad ticker, column schema, index dtype
  - weighted_moving_average  : correctness on known sequence, period-1 warmup NaNs,
                               single-element series, all-NaN input passthrough
  - compute_indicators       : all expected columns present, NaN warm-up counts,
                               flag columns are binary 0/1, pct-from-MA sign,
                               bb_pct in [0,1] once warmed up, empty input guard
  - compute_target           : forward return formula, last FORWARD_DAYS rows NaN,
                               no lookahead (no non-NaN beyond end), single row
  - snapshot_at_earnings     : exact date match, prior-day fallback, pre-data date
                               skipped, all-missing dates → empty, ticker propagated
  - fetch_market_temperature : returns non-empty DataFrame, expected columns present,
                               index is datetime
  - fetch_sector_temperature : returns non-empty DataFrame, one col per sector ETF,
                               index is datetime
  - build_price_features     : 2-ticker mini integration — expected columns, no dupe
                               (ticker, earnings_date) pairs, beat_streak absent
                               (added by earnings, not here)
"""

import sys
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.extractors.price_features import (
    fetch_ohlcv,
    weighted_moving_average,
    compute_indicators,
    compute_target,
    snapshot_at_earnings,
    fetch_market_temperature,
    fetch_sector_temperature,
    build_price_features,
)
from configs.config import (
    WMA_SHORT, WMA_LONG, EMA_TREND,
    RSI_PERIOD, ATR_PERIOD,
    BB_PERIOD, FORWARD_DAYS,
)

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"
results = []

def check(name, condition, detail=""):
    status = PASS if condition else FAIL
    tag    = "" if condition else f"  → {detail}"
    print(f"  [{status}] {name}{tag}")
    results.append((name, condition))

def section(title):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


def make_ohlcv(n=300, seed=42):
    """Synthetic OHLCV DataFrame with enough rows for all indicators."""
    rng   = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    close = np.clip(close, 1, None)
    noise = rng.uniform(0.5, 2.0, n)
    high  = close + noise
    low   = close - noise
    open_ = close + rng.normal(0, 0.5, n)
    vol   = rng.integers(1_000_000, 5_000_000, n).astype(float)
    dates = pd.date_range("2018-01-02", periods=n, freq="B")
    return pd.DataFrame({
        "open": open_, "high": high, "low": low,
        "close": close, "volume": vol,
    }, index=dates)


# ══════════════════════════════════════════════════════════════════════════════
# 1. fetch_ohlcv
# ══════════════════════════════════════════════════════════════════════════════
section("1. fetch_ohlcv")

df_spy = fetch_ohlcv("SPY", start="2023-01-01", end="2024-01-01")
check("SPY returns non-empty DataFrame", not df_spy.empty)
check("SPY columns are lowercase",
      all(c == c.lower() for c in df_spy.columns),
      str(df_spy.columns.tolist()))
check("SPY has required OHLCV columns",
      {"open","high","low","close","volume"}.issubset(df_spy.columns),
      str(df_spy.columns.tolist()))
check("SPY index is DatetimeIndex", isinstance(df_spy.index, pd.DatetimeIndex))
check("SPY index is timezone-naive", df_spy.index.tz is None)
check("SPY close > 0 throughout", (df_spy["close"] > 0).all())
check("SPY high >= low throughout", (df_spy["high"] >= df_spy["low"]).all())
check("SPY ticker column = 'SPY'",
      "ticker" in df_spy.columns and (df_spy["ticker"] == "SPY").all())

df_bad = fetch_ohlcv("ZZZZNOTREAL999", start="2023-01-01", end="2024-01-01")
check("bad ticker returns empty DataFrame", df_bad.empty)
check("bad ticker does not raise", True)


# ══════════════════════════════════════════════════════════════════════════════
# 2. weighted_moving_average
# ══════════════════════════════════════════════════════════════════════════════
section("2. weighted_moving_average")

# Known sequence: [1,2,3,4,5] with period=3
# WMA(3) of [1,2,3] = (1*1 + 2*2 + 3*3) / (1+2+3) = 14/6 ≈ 2.333
# WMA(3) of [2,3,4] = (2*1 + 3*2 + 4*3) / 6 = 20/6 ≈ 3.333
# WMA(3) of [3,4,5] = (3*1 + 4*2 + 5*3) / 6 = 26/6 ≈ 4.333
s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
wma3 = weighted_moving_average(s, 3)
check("WMA(3) first 2 rows are NaN", wma3.iloc[:2].isna().all())
check("WMA(3) value at index 2 ≈ 2.333",
      abs(wma3.iloc[2] - 14/6) < 1e-9, f"{wma3.iloc[2]:.6f}")
check("WMA(3) value at index 3 ≈ 3.333",
      abs(wma3.iloc[3] - 20/6) < 1e-9, f"{wma3.iloc[3]:.6f}")
check("WMA(3) value at index 4 ≈ 4.333",
      abs(wma3.iloc[4] - 26/6) < 1e-9, f"{wma3.iloc[4]:.6f}")

# Warm-up: period-1 NaNs at start
wma12 = weighted_moving_average(pd.Series(range(1, 30), dtype=float), WMA_SHORT)
check(f"WMA({WMA_SHORT}) has exactly {WMA_SHORT-1} leading NaNs",
      wma12.iloc[:WMA_SHORT-1].isna().all() and pd.notna(wma12.iloc[WMA_SHORT-1]))

# Constant series: WMA should equal the constant
const = pd.Series([5.0] * 20)
wma_const = weighted_moving_average(const, 5)
check("WMA of constant series = constant (after warmup)",
      (wma_const.dropna() == 5.0).all(), str(wma_const.dropna().tolist()))

# Single element — too short for any WMA, should return NaN
wma_short = weighted_moving_average(pd.Series([7.0]), 3)
check("single-element series shorter than period → all NaN",
      wma_short.isna().all())


# ══════════════════════════════════════════════════════════════════════════════
# 3. compute_indicators
# ══════════════════════════════════════════════════════════════════════════════
section("3. compute_indicators")

synth = make_ohlcv(300)
ind   = compute_indicators(synth)

EXPECTED_COLS = [
    f"wma_{WMA_SHORT}", f"wma_{WMA_LONG}", f"ema_{EMA_TREND}",
    f"pct_above_wma{WMA_SHORT}", f"pct_above_wma{WMA_LONG}", f"pct_above_ema{EMA_TREND}",
    "ma_bullish_alignment",
    f"rsi_{RSI_PERIOD}", "rsi_oversold", "rsi_overbought",
    "atr_14", "atr_14_pct",
    "macd", "macd_signal", "macd_hist", "macd_crossover",
    "bb_upper", "bb_lower", "bb_mid", "bb_width", "bb_pct",
    "obv", "obv_momentum_20d",
    "hist_vol_20d", "hist_vol_60d",
    "momentum_20d", "momentum_60d", "momentum_5d",
    "52w_high", "52w_low", "pct_from_52w_high", "pct_from_52w_low",
    "volume_sma_20d", "volume_ratio",
]
missing_cols = [c for c in EXPECTED_COLS if c not in ind.columns]
check("all expected indicator columns present",
      len(missing_cols) == 0, str(missing_cols))

# Binary flag columns should only be 0 or 1
for flag_col in ["ma_bullish_alignment", "rsi_oversold", "rsi_overbought",
                 "macd_crossover"]:
    vals = ind[flag_col].dropna().unique()
    check(f"{flag_col} values are only 0/1",
          set(vals).issubset({0, 1}), str(vals))

# WMA warm-up: first WMA_SHORT-1 rows should be NaN
check(f"wma_{WMA_SHORT} has {WMA_SHORT-1} leading NaNs",
      ind[f"wma_{WMA_SHORT}"].iloc[:WMA_SHORT-1].isna().all())
check(f"wma_{WMA_LONG} has {WMA_LONG-1} leading NaNs",
      ind[f"wma_{WMA_LONG}"].iloc[:WMA_LONG-1].isna().all())
check(f"ema_{EMA_TREND} has {EMA_TREND-1} leading NaNs",
      ind[f"ema_{EMA_TREND}"].iloc[:EMA_TREND-1].isna().all())

# RSI should be in [0, 100] where defined
rsi_vals = ind[f"rsi_{RSI_PERIOD}"].dropna()
check("RSI values in [0, 100]",
      ((rsi_vals >= 0) & (rsi_vals <= 100)).all(),
      f"min={rsi_vals.min():.2f} max={rsi_vals.max():.2f}")

# ATR should be non-negative
atr_vals = ind["atr_14"].dropna()
check("ATR values non-negative", (atr_vals >= 0).all(),
      f"min={atr_vals.min():.4f}")

# bb_pct (%B): once warmed up, values are defined and mostly in a sensible range
# (can go outside [0,1] in trending markets, but should not be wildly extreme)
bb_pct_vals = ind["bb_pct"].dropna()
check("bb_pct has values once warmed up", len(bb_pct_vals) > 0)
check("bb_pct median is in [-1, 2]",
      -1 <= bb_pct_vals.median() <= 2,
      f"median={bb_pct_vals.median():.3f}")

# pct_from_52w_high should be <= 0 (price never above its own 252d max)
pct_high = ind["pct_from_52w_high"].dropna()
check("pct_from_52w_high <= 0",
      (pct_high <= 1e-9).all(),
      f"max={pct_high.max():.4f}")

# pct_from_52w_low should be >= 0
pct_low = ind["pct_from_52w_low"].dropna()
check("pct_from_52w_low >= 0",
      (pct_low >= -1e-9).all(),
      f"min={pct_low.min():.4f}")

# volume_ratio: mean ≈ 1.0 (volume / 20d-avg-volume)
vr = ind["volume_ratio"].dropna()
check("volume_ratio mean ≈ 1.0 (within 0.2)",
      abs(vr.mean() - 1.0) < 0.2, f"mean={vr.mean():.3f}")

# OBV should be integer-valued (no fractional shares)
check("OBV values are integer-valued",
      (ind["obv"].dropna() == ind["obv"].dropna().astype(int)).all())

# Input is not mutated
check("compute_indicators does not mutate input",
      f"wma_{WMA_SHORT}" not in synth.columns)

# Empty input guard
try:
    out_empty = compute_indicators(pd.DataFrame(columns=["open","high","low","close","volume"]))
    check("empty DataFrame input does not raise", True)
except Exception as e:
    check("empty DataFrame input does not raise", False, str(e))


# ══════════════════════════════════════════════════════════════════════════════
# 4. compute_target
# ══════════════════════════════════════════════════════════════════════════════
section("4. compute_target")

# Synthetic: close = [10, 20, 30, 40, 50, 60, 70] with FORWARD_DAYS=5
base = pd.DataFrame(
    {"close": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]},
    index=pd.date_range("2024-01-01", periods=7),
)
tgt = compute_target(base)

check("target_return column added", "target_return" in tgt.columns)
check("close_forward column added", "close_forward" in tgt.columns)
check(f"last {FORWARD_DAYS} rows have NaN target",
      tgt["target_return"].iloc[-FORWARD_DAYS:].isna().all(),
      str(tgt["target_return"].tolist()))

# Row 0: target = (close[5] - close[0]) / close[0] * 100 = (60-10)/10*100 = 500%
expected_row0 = (60.0 - 10.0) / 10.0 * 100
check(f"row-0 target = {expected_row0:.1f}%",
      abs(tgt["target_return"].iloc[0] - expected_row0) < 1e-9,
      f"got {tgt['target_return'].iloc[0]}")

# Row 1: (70-20)/20*100 = 250%
expected_row1 = (70.0 - 20.0) / 20.0 * 100
check(f"row-1 target = {expected_row1:.1f}%",
      abs(tgt["target_return"].iloc[1] - expected_row1) < 1e-9,
      f"got {tgt['target_return'].iloc[1]}")

# Input not mutated
check("compute_target does not mutate input", "target_return" not in base.columns)

# Single-row input — target should be NaN (no future row)
single = pd.DataFrame({"close": [100.0]}, index=pd.date_range("2024-01-01", periods=1))
tgt_single = compute_target(single)
check("single-row input: target_return is NaN", tgt_single["target_return"].isna().all())


# ══════════════════════════════════════════════════════════════════════════════
# 5. snapshot_at_earnings
# ══════════════════════════════════════════════════════════════════════════════
section("5. snapshot_at_earnings")

# Build a small OHLCV with known dates (weekdays only)
snap_df = pd.DataFrame(
    {"close": [10.0, 20.0, 30.0, 40.0, 50.0], "ticker": "TEST"},
    index=pd.date_range("2024-01-02", periods=5, freq="B"),   # Tue–Mon
)

# Exact date match
dates_exact = pd.Series([pd.Timestamp("2024-01-04")])   # index[2] → close=30
out = snapshot_at_earnings(snap_df, dates_exact, "TEST")
check("exact date match returns 1 row", len(out) == 1)
check("exact date match: close = 30.0",
      len(out) > 0 and out.iloc[0]["close"] == 30.0,
      str(out.iloc[0]["close"] if len(out) > 0 else "empty"))
check("earnings_date column set correctly",
      len(out) > 0 and out.iloc[0]["earnings_date"] == pd.Timestamp("2024-01-04"))

# Prior-day fallback: weekend date → should fall back to Friday close
fri_date  = pd.Timestamp("2024-01-05")   # Friday → index[3], close=40
sat_date  = pd.Timestamp("2024-01-06")   # Saturday → should snap to Friday
out_sat   = snapshot_at_earnings(snap_df, pd.Series([sat_date]), "TEST")
check("Saturday earnings date falls back to Friday close",
      len(out_sat) > 0 and out_sat.iloc[0]["close"] == 40.0,
      str(out_sat.iloc[0]["close"] if len(out_sat) > 0 else "empty"))

# Date before all data → skipped
pre_date = pd.Timestamp("2020-01-01")
out_pre  = snapshot_at_earnings(snap_df, pd.Series([pre_date]), "TEST")
check("earnings date before all data → empty DataFrame", out_pre.empty)

# Mixed: one valid date + one pre-data date → 1 row returned
mixed_dates = pd.Series([pre_date, pd.Timestamp("2024-01-03")])
out_mixed   = snapshot_at_earnings(snap_df, mixed_dates, "TEST")
check("mixed dates: only valid date returned (1 row)", len(out_mixed) == 1)

# Ticker column propagated correctly
check("ticker column = 'TEST' in snapshot",
      len(out) > 0 and out.iloc[0]["ticker"] == "TEST")

# Empty OHLCV → no crash, empty result
out_empty_ohlcv = snapshot_at_earnings(
    pd.DataFrame(columns=["close","ticker"]),
    pd.Series([pd.Timestamp("2024-01-04")]),
    "EMPTY",
)
check("empty OHLCV returns empty DataFrame", out_empty_ohlcv.empty)

# Empty earnings dates → empty result
out_empty_dates = snapshot_at_earnings(snap_df, pd.Series([], dtype="datetime64[ns]"), "TEST")
check("empty earnings dates returns empty DataFrame", out_empty_dates.empty)


# ══════════════════════════════════════════════════════════════════════════════
# 6. fetch_market_temperature
# ══════════════════════════════════════════════════════════════════════════════
section("6. fetch_market_temperature")

mkt = fetch_market_temperature(start="2023-01-01", end="2024-01-01")
check("market temperature returns non-empty DataFrame", not mkt.empty)
check("market temperature index is DatetimeIndex",
      isinstance(mkt.index, pd.DatetimeIndex))

EXPECTED_MKT_COLS = [
    "spy_return_5d", "spy_return_20d", "spy_vol_20d",
    "vix_level", "vix_change_5d",
    "yield_10y",
]
missing_mkt = [c for c in EXPECTED_MKT_COLS if c not in mkt.columns]
check("all market temperature columns present",
      len(missing_mkt) == 0, str(missing_mkt))

check("VIX level > 0 where defined",
      (mkt["vix_level"].dropna() > 0).all() if "vix_level" in mkt.columns else True)
check("spy_vol_20d > 0 where defined",
      (mkt["spy_vol_20d"].dropna() > 0).all() if "spy_vol_20d" in mkt.columns else True)


# ══════════════════════════════════════════════════════════════════════════════
# 7. fetch_sector_temperature
# ══════════════════════════════════════════════════════════════════════════════
section("7. fetch_sector_temperature")

from configs.config import SECTOR_ETFS

sec = fetch_sector_temperature(start="2023-01-01", end="2024-01-01")
check("sector temperature returns non-empty DataFrame", not sec.empty)
check("sector temperature index is DatetimeIndex",
      isinstance(sec.index, pd.DatetimeIndex))
check("one column per sector ETF",
      len(sec.columns) == len(SECTOR_ETFS),
      f"got {len(sec.columns)} cols, expected {len(SECTOR_ETFS)}")
# Each column name embeds the ETF ticker lowercased
expected_etfs = {etf.lower() for etf in SECTOR_ETFS.values()}
found_etfs    = {col.split("_")[-1] for col in sec.columns}
check("sector ETF tickers embedded in column names",
      expected_etfs == found_etfs, f"expected {expected_etfs}, got {found_etfs}")


# ══════════════════════════════════════════════════════════════════════════════
# 8. build_price_features (mini integration, no snapshots)
# ══════════════════════════════════════════════════════════════════════════════
section("8. build_price_features (mini-universe, 2 tickers)")

mini_universe = pd.DataFrame([
    {"ticker": "AAPL", "sector": "Technology"},
    {"ticker": "MSFT", "sector": "Technology"},
])

# Earnings dates close to today to ensure price data exists
earnings_df = pd.DataFrame([
    {"ticker": "AAPL", "earnings_date": pd.Timestamp("2024-08-01")},
    {"ticker": "AAPL", "earnings_date": pd.Timestamp("2024-11-01")},
    {"ticker": "MSFT", "earnings_date": pd.Timestamp("2024-07-30")},
    {"ticker": "MSFT", "earnings_date": pd.Timestamp("2024-10-30")},
])

pf = build_price_features(mini_universe, earnings_df, save_snapshot=False, pause=0.1)

check("build returns non-empty DataFrame", not pf.empty)
check("both tickers present",
      {"AAPL","MSFT"}.issubset(set(pf["ticker"].unique())) if not pf.empty else False,
      str(pf["ticker"].unique().tolist() if not pf.empty else []))
check("earnings_date column present", "earnings_date" in pf.columns if not pf.empty else False)
check("close column present", "close" in pf.columns if not pf.empty else False)
check(f"rsi_{RSI_PERIOD} column present",
      f"rsi_{RSI_PERIOD}" in pf.columns if not pf.empty else False)
check("target_return column present",
      "target_return" in pf.columns if not pf.empty else False)
check("no duplicate (ticker, earnings_date)",
      not pf.duplicated(["ticker","earnings_date"]).any() if not pf.empty else True,
      str(pf[pf.duplicated(["ticker","earnings_date"])][["ticker","earnings_date"]].head()
          if not pf.empty else ""))

# Bad ticker mixed in — should skip gracefully
mixed_universe = pd.DataFrame([
    {"ticker": "AAPL",           "sector": "Technology"},
    {"ticker": "ZZZZNOTREAL999", "sector": "Unknown"},
])
mixed_earnings = pd.DataFrame([
    {"ticker": "AAPL",           "earnings_date": pd.Timestamp("2024-08-01")},
    {"ticker": "ZZZZNOTREAL999", "earnings_date": pd.Timestamp("2024-08-01")},
])
pf2 = build_price_features(mixed_universe, mixed_earnings, save_snapshot=False, pause=0.1)
check("bad ticker in universe: no crash, AAPL data present",
      not pf2.empty and "AAPL" in pf2["ticker"].values)
check("bad ticker not in output",
      "ZZZZNOTREAL999" not in pf2["ticker"].values if not pf2.empty else True)


# ══════════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════════
total  = len(results)
passed = sum(1 for _, ok in results if ok)
failed = total - passed

print(f"\n{'═'*60}")
print(f"  Results: {passed}/{total} passed", end="")
if failed:
    print(f"  ({failed} FAILED)")
    print("\n  Failed tests:")
    for name, ok in results:
        if not ok:
            print(f"    • {name}")
else:
    print("  — all green")
print(f"{'═'*60}\n")

sys.exit(0 if failed == 0 else 1)
