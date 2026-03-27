"""
stress_test_pipeline.py
------------------------
Stress tests for pipeline.py (pure logic functions — no live API calls).

Covers:
  - add_missing_indicators  : correct indicator columns added, threshold
                              respected, input df not mutated (copy fix)
  - impute_features         : market_cap sector median then global,
                              cap bucket created and dropped, forward fill,
                              global median catch-all
  - drop_high_missing_rows  : rows above threshold dropped, rows at/below kept,
                              indicator columns excluded from ratio
  - handle_missing_data     : end-to-end composition (add + impute + drop)
  - merge_on_earnings_spine : left join by (ticker, earnings_date), no fanout
                              on clean data, row count warning on dupes
  - snap_time_series_features : merge_asof backward snap, named DatetimeIndex
                               (yfinance-style "Date") rename handled correctly
  - run_pipeline (mocked)   : smoke test with all extractors mocked, confirms
                               full pipeline returns non-empty DataFrame with
                               expected column families present
"""

import sys
import os
import unittest.mock as mock
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Load .env before importing pipeline (pipeline.py does load_dotenv at import)
env_path = os.path.join(ROOT, ".env")
if os.path.exists(env_path):
    with open(env_path) as _f:
        for _line in _f:
            _line = _line.strip()
            if "=" in _line and not _line.startswith("#"):
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k, _v)

from pipeline import (
    add_missing_indicators,
    impute_features,
    drop_high_missing_rows,
    handle_missing_data,
    merge_on_earnings_spine,
    snap_time_series_features,
)
from configs.config import MAX_MISSING_RATIO, MISSING_FLAG_THRESHOLD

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


# ─────────────────────────────────────────────────────────────────────────────
# Test fixtures
# ─────────────────────────────────────────────────────────────────────────────

def make_df(n=10, nan_pct=0.0, seed=42):
    """Creates a simple numeric DataFrame for testing."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "ticker"        : ["AAPL"] * (n // 2) + ["MSFT"] * (n - n // 2),
        "earnings_date" : pd.date_range("2024-01-01", periods=n, freq="QE"),
        "market_cap"    : rng.uniform(1e10, 5e11, n),
        "pe_trailing"   : rng.uniform(10, 40, n),
        "rsi_14"        : rng.uniform(30, 70, n),
        "sector"        : ["Technology"] * n,
    })
    if nan_pct > 0:
        n_nan = max(1, int(n * nan_pct))
        for col in ["pe_trailing", "rsi_14"]:
            idx = rng.choice(n, n_nan, replace=False)
            df.loc[idx, col] = np.nan
    return df


def make_universe():
    return pd.DataFrame([
        {"ticker": "AAPL", "sector": "Technology"},
        {"ticker": "MSFT", "sector": "Technology"},
    ])


# ══════════════════════════════════════════════════════════════════════════════
# 1. add_missing_indicators
# ══════════════════════════════════════════════════════════════════════════════
section("1. add_missing_indicators")

# Column with > threshold missingness should get an indicator
high_nan_pct = MISSING_FLAG_THRESHOLD + 0.10   # definitely above threshold
df_high = make_df(n=20, nan_pct=high_nan_pct)
original_cols = set(df_high.columns)
result_df = add_missing_indicators(df_high)

check("indicator column added for high-missing col",
      "pe_trailing_missing" in result_df.columns,
      str(result_df.columns.tolist()))
check("indicator values are 0 or 1",
      result_df["pe_trailing_missing"].isin([0, 1]).all())
check("indicator=1 where col is NaN",
      (result_df.loc[result_df["pe_trailing"].isna(), "pe_trailing_missing"] == 1).all())
check("indicator=0 where col is not NaN",
      (result_df.loc[result_df["pe_trailing"].notna(), "pe_trailing_missing"] == 0).all())

# Column with < threshold missingness should NOT get indicator
df_low = make_df(n=100, nan_pct=0.0)  # 0% missing — well below threshold
df_low.loc[0, "pe_trailing"] = np.nan  # 1% — below 5% threshold
result_low = add_missing_indicators(df_low)
check("no indicator for low-missing col (< threshold)",
      "pe_trailing_missing" not in result_low.columns)

# Bug fix verification: original df must NOT be mutated
df_orig = make_df(n=20, nan_pct=high_nan_pct)
cols_before = set(df_orig.columns)
_ = add_missing_indicators(df_orig)
check("input df not mutated (copy fix)",
      set(df_orig.columns) == cols_before,
      f"gained: {set(df_orig.columns) - cols_before}")

check("returns DataFrame", isinstance(result_df, pd.DataFrame))
check("non-indicator cols preserved",
      original_cols.issubset(set(result_df.columns)))


# ══════════════════════════════════════════════════════════════════════════════
# 2. impute_features
# ══════════════════════════════════════════════════════════════════════════════
section("2. impute_features")

universe = make_universe()

# market_cap: sector median fill
df_mc = make_df(n=10, nan_pct=0.0)
df_mc.loc[0, "market_cap"] = np.nan
result_mc = impute_features(df_mc, universe)
check("market_cap NaN filled after impute",
      result_mc["market_cap"].isna().sum() == 0,
      str(result_mc["market_cap"].isna().sum()))

# log_market_cap: computed from market_cap if missing
df_log = make_df(n=6)
df_log["log_market_cap"] = np.nan
result_log = impute_features(df_log, universe)
check("log_market_cap filled from market_cap",
      result_log["log_market_cap"].notna().all())
# Spot-check: log_market_cap ≈ log(market_cap)
for _, row in result_log.iterrows():
    if pd.notna(row["market_cap"]) and row["market_cap"] > 0:
        expected = float(np.log(row["market_cap"]))
        check("log_market_cap = log(market_cap) for one row",
              abs(row["log_market_cap"] - expected) < 1e-9,
              f"got {row['log_market_cap']:.4f}, exp {expected:.4f}")
        break

# _cap_bucket is added then removed
df_cb = make_df(n=6)
result_cb = impute_features(df_cb, universe)
check("_cap_bucket col dropped after impute",
      "_cap_bucket" not in result_cb.columns)

# pe_trailing: group median → global median fill
df_pe = make_df(n=10, nan_pct=0.0)
df_pe["pe_trailing"] = np.nan  # all NaN — global median is NaN → stays NaN
# Only one row NaN: should be filled by group/global
df_pe2 = make_df(n=10, nan_pct=0.0)
df_pe2.loc[0, "pe_trailing"] = np.nan
result_pe = impute_features(df_pe2, universe)
check("pe_trailing NaN filled",
      result_pe["pe_trailing"].isna().sum() == 0)

# Forward fill earnings cols within ticker
df_ff = pd.DataFrame({
    "ticker"          : ["AAPL", "AAPL", "AAPL", "MSFT", "MSFT"],
    "earnings_date"   : pd.date_range("2024-01-01", periods=5, freq="QE"),
    "eps_surprise_pct": [5.0, np.nan, np.nan, 3.0, np.nan],
    "market_cap"      : [3e11, 3e11, 3e11, 2e11, 2e11],
    "sector"          : ["Technology"] * 5,
})
result_ff = impute_features(df_ff, universe)
check("eps_surprise_pct forward filled within AAPL",
      result_ff.loc[
          result_ff["ticker"] == "AAPL", "eps_surprise_pct"
      ].isna().sum() == 0)
check("eps_surprise_pct forward filled within MSFT",
      result_ff.loc[
          result_ff["ticker"] == "MSFT", "eps_surprise_pct"
      ].isna().sum() == 0)

# Returns a copy — original not modified
df_orig2 = make_df(n=6)
df_orig2.loc[0, "pe_trailing"] = np.nan
nan_count_before = df_orig2["pe_trailing"].isna().sum()
_ = impute_features(df_orig2, universe)
check("impute_features returns copy, original unchanged",
      df_orig2["pe_trailing"].isna().sum() == nan_count_before)


# ══════════════════════════════════════════════════════════════════════════════
# 3. drop_high_missing_rows
# ══════════════════════════════════════════════════════════════════════════════
section("3. drop_high_missing_rows")

# Row with > MAX_MISSING_RATIO of numeric cols NaN → dropped
n_cols = 10
df_drop = pd.DataFrame(
    np.ones((5, n_cols)) * 1.5,
    columns=[f"f{i}" for i in range(n_cols)],
)
# Row 0: set > 40% of columns to NaN
n_to_nan = int(n_cols * (MAX_MISSING_RATIO + 0.1)) + 1
df_drop.loc[0, [f"f{i}" for i in range(n_to_nan)]] = np.nan

result_drop = drop_high_missing_rows(df_drop)
check(f"row with >{MAX_MISSING_RATIO*100:.0f}% missing dropped",
      len(result_drop) == 4, str(len(result_drop)))

# Row with <= threshold: kept
df_keep = pd.DataFrame(
    np.ones((3, n_cols)) * 2.0,
    columns=[f"f{i}" for i in range(n_cols)],
)
df_keep.loc[0, "f0"] = np.nan   # 10% — below 40% threshold
result_keep = drop_high_missing_rows(df_keep)
check("row with <=threshold missing kept", len(result_keep) == 3, str(len(result_keep)))

# _missing indicator columns excluded from ratio computation
df_ind = pd.DataFrame(
    np.ones((3, 5)) * 1.0,
    columns=[f"f{i}" for i in range(5)],
)
# Add several _missing indicator columns — should not count toward ratio
for i in range(10):
    df_ind[f"f{i}_missing"] = 1
result_ind = drop_high_missing_rows(df_ind)
check("_missing indicator cols excluded from missing ratio",
      len(result_ind) == 3, str(len(result_ind)))

# Empty DataFrame: no crash
empty_result = drop_high_missing_rows(pd.DataFrame())
check("empty DataFrame: no crash", isinstance(empty_result, pd.DataFrame))


# ══════════════════════════════════════════════════════════════════════════════
# 4. handle_missing_data (composition)
# ══════════════════════════════════════════════════════════════════════════════
section("4. handle_missing_data")

df_hmd = make_df(n=20, nan_pct=0.15)
result_hmd = handle_missing_data(df_hmd, universe)

check("handle_missing_data returns DataFrame",
      isinstance(result_hmd, pd.DataFrame))
check("no NaN in numeric columns after handle",
      result_hmd.select_dtypes(include=[np.number]).isna().any().sum() == 0)
check("original df not mutated by handle_missing_data",
      df_hmd.columns.tolist() == make_df(n=20, nan_pct=0.15).columns.tolist())


# ══════════════════════════════════════════════════════════════════════════════
# 5. merge_on_earnings_spine
# ══════════════════════════════════════════════════════════════════════════════
section("5. merge_on_earnings_spine")

spine = pd.DataFrame({
    "ticker"       : ["AAPL", "AAPL", "MSFT"],
    "earnings_date": pd.to_datetime(["2024-01-01", "2024-04-01", "2024-01-15"]),
    "eps_actual"   : [2.0, 2.1, 3.0],
})
right = pd.DataFrame({
    "ticker"       : ["AAPL", "AAPL", "MSFT"],
    "earnings_date": pd.to_datetime(["2024-01-01", "2024-04-01", "2024-01-15"]),
    "pe_trailing"  : [28.0, 29.0, 32.0],
    "rsi_14"       : [55.0, 58.0, 48.0],
})
merged = merge_on_earnings_spine(spine, right, "test")

check("row count preserved on clean merge", len(merged) == len(spine), str(len(merged)))
check("pe_trailing column attached", "pe_trailing" in merged.columns)
check("rsi_14 column attached", "rsi_14" in merged.columns)
check("eps_actual (spine) preserved", "eps_actual" in merged.columns)
check("no NaN in merged pe_trailing", merged["pe_trailing"].isna().sum() == 0)

# Missing ticker in right: should produce NaN (left join)
right_partial = right[right["ticker"] == "AAPL"].copy()
merged_partial = merge_on_earnings_spine(spine, right_partial, "partial")
check("missing ticker in right gives NaN (left join)",
      merged_partial.loc[
          merged_partial["ticker"] == "MSFT", "pe_trailing"
      ].isna().all())
check("present tickers not affected by partial right",
      merged_partial.loc[
          merged_partial["ticker"] == "AAPL", "pe_trailing"
      ].notna().all())

# Duplicate keys in right (should warn — row count changes)
right_dupe = pd.concat([right, right.iloc[:1]], ignore_index=True)
merged_dupe = merge_on_earnings_spine(spine, right_dupe, "dupe_test")
check("duplicate right key causes row expansion (expected behaviour)",
      len(merged_dupe) > len(spine))

# Exclude overlap cols: right's 'ticker' and 'earnings_date' not duplicated
check("no duplicate ticker column in output",
      merged.columns.tolist().count("ticker") == 1)
check("no duplicate earnings_date column in output",
      merged.columns.tolist().count("earnings_date") == 1)


# ══════════════════════════════════════════════════════════════════════════════
# 6. snap_time_series_features
# ══════════════════════════════════════════════════════════════════════════════
section("6. snap_time_series_features")

# Simulate a yfinance-style date-indexed DataFrame with named index ("Date")
dates = pd.date_range("2023-01-01", "2024-12-31", freq="B")
ts_df_named = pd.DataFrame(
    {"spy_return": np.linspace(0, 30, len(dates)),
     "vix":        np.linspace(20, 15, len(dates))},
    index=dates,
)
ts_df_named.index.name = "Date"   # yfinance sets this

spine2 = pd.DataFrame({
    "ticker"       : ["AAPL", "AAPL", "MSFT"],
    "earnings_date": pd.to_datetime(["2023-07-01", "2024-01-15", "2023-11-01"]),
    "eps_actual"   : [2.0, 2.5, 3.0],
})

# Test Bug Fix #2: named index correctly renamed
snapped_named = snap_time_series_features(spine2, ts_df_named, "market_temp")

check("snap returns DataFrame", isinstance(snapped_named, pd.DataFrame))
check("row count preserved after snap", len(snapped_named) == len(spine2),
      str(len(snapped_named)))
check("spy_return column present after snap",
      "spy_return" in snapped_named.columns,
      str(snapped_named.columns.tolist()))
check("vix column present after snap", "vix" in snapped_named.columns)
check("no NaN in spy_return (backward snap always finds a match for dates within range)",
      snapped_named["spy_return"].isna().sum() == 0,
      str(snapped_named["spy_return"].tolist()))

# Named index handled correctly — values should be numeric (not NaN due to bad rename)
check("snap values are numeric (not all NaN from bad rename)",
      snapped_named["spy_return"].notna().all())

# Test with unnamed index
ts_df_unnamed = ts_df_named.copy()
ts_df_unnamed.index.name = None
snapped_unnamed = snap_time_series_features(spine2, ts_df_unnamed, "market_temp_unnamed")
check("unnamed index also snaps correctly",
      snapped_unnamed["spy_return"].notna().all())

# Earnings date before all ts dates → NaN (no prior rows)
spine_early = pd.DataFrame({
    "ticker"       : ["AAPL"],
    "earnings_date": pd.to_datetime(["2020-01-01"]),
})
snapped_early = snap_time_series_features(spine_early, ts_df_named, "early")
check("date before ts range → NaN (no backward match)",
      snapped_early["spy_return"].isna().all())

# Backward-only snap: earnings_date exactly on a ts date → that day's value
exact_date = dates[100]
spine_exact = pd.DataFrame({
    "ticker"       : ["AAPL"],
    "earnings_date": [exact_date],
})
snapped_exact = snap_time_series_features(spine_exact, ts_df_named, "exact")
expected_val  = ts_df_named.loc[exact_date, "spy_return"]
check("exact date match snaps to that day's value",
      abs(snapped_exact["spy_return"].iloc[0] - expected_val) < 1e-9,
      f"got {snapped_exact['spy_return'].iloc[0]:.4f}, exp {expected_val:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# 7. run_pipeline — mocked integration smoke test
# ══════════════════════════════════════════════════════════════════════════════
section("7. run_pipeline (mocked extractors)")

import pipeline as pipe_module

# Build minimal mock outputs that mirror what each extractor produces
MOCK_TICKERS   = ["AAPL", "MSFT"]
MOCK_DATES     = [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-04-01")]

mock_universe = pd.DataFrame([
    {"ticker": "AAPL", "cik": 320193, "sector": "Technology",
     "market_cap": 3e12, "name": "Apple Inc."},
    {"ticker": "MSFT", "cik": 789019, "sector": "Technology",
     "market_cap": 3e12, "name": "Microsoft Corp."},
])

mock_earnings = pd.DataFrame([
    {"ticker": "AAPL", "earnings_date": pd.Timestamp("2025-01-01"),
     "eps_actual": 2.1, "eps_estimate": 2.0, "eps_surprise_pct": 5.0},
    {"ticker": "AAPL", "earnings_date": pd.Timestamp("2025-04-01"),
     "eps_actual": 2.3, "eps_estimate": 2.2, "eps_surprise_pct": 4.5},
    {"ticker": "MSFT", "earnings_date": pd.Timestamp("2025-01-01"),
     "eps_actual": 3.1, "eps_estimate": 3.0, "eps_surprise_pct": 3.3},
    {"ticker": "MSFT", "earnings_date": pd.Timestamp("2025-04-01"),
     "eps_actual": 3.4, "eps_estimate": 3.3, "eps_surprise_pct": 3.0},
])

mock_price = pd.DataFrame([
    {"ticker": "AAPL", "earnings_date": pd.Timestamp("2025-01-01"),
     "rsi_14": 55.0, "atr_14": 2.1, "hist_vol_20d": 0.18, "target_return": 3.2},
    {"ticker": "AAPL", "earnings_date": pd.Timestamp("2025-04-01"),
     "rsi_14": 52.0, "atr_14": 2.0, "hist_vol_20d": 0.17, "target_return": 1.1},
    {"ticker": "MSFT", "earnings_date": pd.Timestamp("2025-01-01"),
     "rsi_14": 60.0, "atr_14": 3.0, "hist_vol_20d": 0.15, "target_return": 2.0},
    {"ticker": "MSFT", "earnings_date": pd.Timestamp("2025-04-01"),
     "rsi_14": 58.0, "atr_14": 2.9, "hist_vol_20d": 0.16, "target_return": -0.5},
])

mock_fundamentals = pd.DataFrame([
    {"ticker": "AAPL", "earnings_date": pd.Timestamp("2025-01-01"),
     "pe_trailing": 28.0, "market_cap": 3e12, "sector": "Technology",
     "net_margin": 0.25},
    {"ticker": "AAPL", "earnings_date": pd.Timestamp("2025-04-01"),
     "pe_trailing": 29.0, "market_cap": 3e12, "sector": "Technology",
     "net_margin": 0.26},
    {"ticker": "MSFT", "earnings_date": pd.Timestamp("2025-01-01"),
     "pe_trailing": 32.0, "market_cap": 3e12, "sector": "Technology",
     "net_margin": 0.35},
    {"ticker": "MSFT", "earnings_date": pd.Timestamp("2025-04-01"),
     "pe_trailing": 33.0, "market_cap": 3e12, "sector": "Technology",
     "net_margin": 0.36},
])

mock_transcripts = pd.DataFrame([
    {"ticker": "AAPL", "earnings_date": pd.Timestamp("2025-01-01"),
     "has_transcript": 1, "transcript_raw": "Revenue grew. Q&A session.",
     "prepared_remarks": "Revenue grew.",
     "qa_section": "Q&A session."},
    {"ticker": "AAPL", "earnings_date": pd.Timestamp("2025-04-01"),
     "has_transcript": 0, "transcript_raw": "",
     "prepared_remarks": "", "qa_section": ""},
    {"ticker": "MSFT", "earnings_date": pd.Timestamp("2025-01-01"),
     "has_transcript": 1, "transcript_raw": "Strong results. Q&A.",
     "prepared_remarks": "Strong results.",
     "qa_section": "Q&A."},
    {"ticker": "MSFT", "earnings_date": pd.Timestamp("2025-04-01"),
     "has_transcript": 0, "transcript_raw": "",
     "prepared_remarks": "", "qa_section": ""},
])

# Market temperature — date-indexed with named index (yfinance style)
mt_dates = pd.date_range("2024-01-01", "2025-12-31", freq="B")
mock_market_temp = pd.DataFrame(
    {"spy_return_20d": np.zeros(len(mt_dates)),
     "vix": np.ones(len(mt_dates)) * 18.0},
    index=mt_dates,
)
mock_market_temp.index.name = "Date"

mock_sector_temp = pd.DataFrame(
    {"XLK_return_20d": np.zeros(len(mt_dates))},
    index=mt_dates,
)
mock_sector_temp.index.name = "Date"

with mock.patch("pipeline.load_latest_universe",   return_value=mock_universe), \
     mock.patch("pipeline.load_latest_earnings",   return_value=mock_earnings), \
     mock.patch("pipeline.load_latest_price_features",  return_value=mock_price), \
     mock.patch("pipeline.load_latest_fundamentals",    return_value=mock_fundamentals), \
     mock.patch("pipeline.load_latest_transcripts",     return_value=mock_transcripts), \
     mock.patch("pipeline.fetch_market_temperature",    return_value=mock_market_temp), \
     mock.patch("pipeline.fetch_sector_temperature",    return_value=mock_sector_temp):

    master = pipe_module.run_pipeline(
        tickers     = MOCK_TICKERS,
        rebuild_all = False,
        use_finbert = False,
    )

check("run_pipeline returns DataFrame", isinstance(master, pd.DataFrame))
check("run_pipeline returns non-empty result", not master.empty,
      str(master.shape if isinstance(master, pd.DataFrame) else "not df"))

if not master.empty:
    check("both tickers present",
          {"AAPL", "MSFT"}.issubset(set(master["ticker"].unique())))
    check("target_return column present", "target_return" in master.columns)
    check("rsi_14 (price) column present", "rsi_14" in master.columns)
    check("pe_trailing (fundamentals) column present",
          "pe_trailing" in master.columns)
    check("has_transcript (NLP) column present",
          "has_transcript" in master.columns)
    check("sector_etf column attached (sector column present)",
          "sector_etf" in master.columns,
          str(master.columns.tolist()[:10]))
    check("earnings_date is datetime",
          pd.api.types.is_datetime64_any_dtype(master["earnings_date"]))
    if "target_return" in master.columns:
        check("no NaN in target_return",
              master["target_return"].isna().sum() == 0,
              str(master["target_return"].isna().sum()))
    check("PCA embed columns present",
          any(c.startswith("embed_pca_") for c in master.columns))
    check("NLP tone shift columns present",
          any(c.startswith("tone_shift_") for c in master.columns))
    check("market temp snapped (spy_return_20d)",
          "spy_return_20d" in master.columns)

# ── Guard: run_pipeline on empty universe → returns empty DataFrame ───────
# Mock both loader and builder to prevent real network calls
with mock.patch("pipeline.load_latest_universe", return_value=pd.DataFrame()), \
     mock.patch("pipeline.build_universe",        return_value=pd.DataFrame()):
    empty_master = pipe_module.run_pipeline(
        tickers=["ZZZZNOTREAL"],
        rebuild_all=False,
        use_finbert=False,
    )
check("empty universe → empty DataFrame returned",
      isinstance(empty_master, pd.DataFrame) and empty_master.empty)

# ── Guard: missing target_return column → no KeyError ──────────────────
mock_earnings_no_target = mock_earnings.copy()   # target_return lives in price only
mock_price_no_target    = mock_price.drop(columns=["target_return"])
with mock.patch("pipeline.load_latest_universe",        return_value=mock_universe),       \
     mock.patch("pipeline.build_universe",               return_value=mock_universe),       \
     mock.patch("pipeline.load_latest_earnings",         return_value=mock_earnings_no_target), \
     mock.patch("pipeline.build_earnings_dataset",       return_value=mock_earnings_no_target), \
     mock.patch("pipeline.load_latest_price_features",   return_value=mock_price_no_target),  \
     mock.patch("pipeline.build_price_features",         return_value=mock_price_no_target),  \
     mock.patch("pipeline.load_latest_fundamentals",     return_value=mock_fundamentals),    \
     mock.patch("pipeline.build_fundamentals_dataset",   return_value=mock_fundamentals),    \
     mock.patch("pipeline.load_latest_transcripts",      return_value=mock_transcripts),     \
     mock.patch("pipeline.build_transcript_dataset",     return_value=mock_transcripts),     \
     mock.patch("pipeline.fetch_market_temperature",     return_value=mock_market_temp),     \
     mock.patch("pipeline.fetch_sector_temperature",     return_value=mock_sector_temp):
    try:
        master_nt = pipe_module.run_pipeline(
            tickers=MOCK_TICKERS, rebuild_all=False, use_finbert=False
        )
        check("missing target_return: no KeyError (bug fix)",
              isinstance(master_nt, pd.DataFrame))
    except KeyError as e:
        check("missing target_return: no KeyError (bug fix)", False, str(e))

# ── Guard: missing sector column → no KeyError ──────────────────────────
mock_fund_no_sector = mock_fundamentals.drop(columns=["sector"])
with mock.patch("pipeline.load_latest_universe",        return_value=mock_universe),       \
     mock.patch("pipeline.build_universe",               return_value=mock_universe),       \
     mock.patch("pipeline.load_latest_earnings",         return_value=mock_earnings),       \
     mock.patch("pipeline.build_earnings_dataset",       return_value=mock_earnings),       \
     mock.patch("pipeline.load_latest_price_features",   return_value=mock_price),          \
     mock.patch("pipeline.build_price_features",         return_value=mock_price),          \
     mock.patch("pipeline.load_latest_fundamentals",     return_value=mock_fund_no_sector), \
     mock.patch("pipeline.build_fundamentals_dataset",   return_value=mock_fund_no_sector), \
     mock.patch("pipeline.load_latest_transcripts",      return_value=mock_transcripts),    \
     mock.patch("pipeline.build_transcript_dataset",     return_value=mock_transcripts),    \
     mock.patch("pipeline.fetch_market_temperature",     return_value=mock_market_temp),    \
     mock.patch("pipeline.fetch_sector_temperature",     return_value=mock_sector_temp):
    try:
        master_ns = pipe_module.run_pipeline(
            tickers=MOCK_TICKERS, rebuild_all=False, use_finbert=False
        )
        check("missing sector col: no KeyError (bug fix)",
              isinstance(master_ns, pd.DataFrame))
    except KeyError as e:
        check("missing sector col: no KeyError (bug fix)", False, str(e))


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
