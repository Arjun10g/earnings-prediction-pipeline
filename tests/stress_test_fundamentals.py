"""
stress_test_fundamentals.py
----------------------------
Stress tests for src/extractors/fundamentals.py

Covers:
  - fetch_yfinance_fundamentals : valid ticker schema, all mapped fields present,
                                  derived fields (log_market_cap, analyst_upside_pct,
                                  net_debt_to_cash, fcf_yield), bad ticker graceful
  - fetch_quarterly_financials  : valid ticker schema, period_date dtype + order,
                                  derived margins, QoQ/YoY growth, bad ticker empty
  - build_macro_features        : FRED series present, derived features
                                  (yield_curve_slope, cpi_mom), index is DatetimeIndex,
                                  ffill fills weekend gaps, no-API-key path
  - fetch_insider_activity      : return dict schema, all values int-typed,
                                  default on bad CIK, has_insider_activity is 0/1
  - build_fundamentals_dataset  : 2-ticker mini integration, one row per earnings event,
                                  macro columns prefixed with 'macro_', bad ticker skip
"""

import sys
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Load FRED key from .env before importing module (which reads it at import time)
env_path = os.path.join(ROOT, ".env")
if os.path.exists(env_path):
    with open(env_path) as _f:
        for _line in _f:
            _line = _line.strip()
            if "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k, _v)

from src.extractors.fundamentals import (
    YFINANCE_FUNDAMENTAL_FIELDS,
    fetch_yfinance_fundamentals,
    fetch_quarterly_financials,
    build_macro_features,
    fetch_insider_activity,
    build_fundamentals_dataset,
)
from configs.config import FRED_SERIES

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


# ══════════════════════════════════════════════════════════════════════════════
# 1. fetch_yfinance_fundamentals
# ══════════════════════════════════════════════════════════════════════════════
section("1. fetch_yfinance_fundamentals")

rec = fetch_yfinance_fundamentals("AAPL")

check("AAPL returns a non-empty dict", bool(rec))
check("ticker key = 'AAPL'", rec.get("ticker") == "AAPL")

# All mapped column names should be present as keys
mapped_cols = list(YFINANCE_FUNDAMENTAL_FIELDS.values())
missing_mapped = [c for c in mapped_cols if c not in rec]
check("all mapped field keys present in result",
      len(missing_mapped) == 0, str(missing_mapped))

# Derived: log_market_cap
check("log_market_cap present and positive",
      "log_market_cap" in rec and rec["log_market_cap"] > 0,
      str(rec.get("log_market_cap")))
mc = rec.get("market_cap")
if mc and mc > 0:
    expected_log_mc = float(np.log(mc))
    check("log_market_cap = log(market_cap)",
          abs(rec["log_market_cap"] - expected_log_mc) < 1e-9,
          f"got {rec['log_market_cap']:.4f}, expected {expected_log_mc:.4f}")

# Derived: analyst_upside_pct — present when target mean and price exist
if rec.get("analyst_target_mean") and rec.get("market_cap"):
    check("analyst_upside_pct present",
          "analyst_upside_pct" in rec, str(list(rec.keys())))

# Derived: net_debt_to_cash — present when debt > 0 and cash > 0
td = rec.get("total_debt")
tc = rec.get("total_cash")
if td and tc and tc > 0:
    check("net_debt_to_cash = total_debt / total_cash",
          abs(rec["net_debt_to_cash"] - td / tc) < 1e-9,
          f"got {rec.get('net_debt_to_cash')}")

# Derived: fcf_yield — present when FCF and market_cap exist
fcf = rec.get("free_cashflow")
if fcf and mc and mc > 0:
    expected_fcf_yield = fcf / mc * 100
    check("fcf_yield = FCF / market_cap * 100",
          abs(rec["fcf_yield"] - expected_fcf_yield) < 1e-9,
          f"got {rec.get('fcf_yield')}")

# Numeric sanity: PE ratios > 0 where present, margins in (-100, 100)
pe = rec.get("pe_trailing")
if pe is not None:
    check("trailing PE > 0 for AAPL", pe > 0, str(pe))

net_margin = rec.get("net_margin")
if net_margin is not None:
    check("net_margin in plausible range (-1, 1)",
          -1 < net_margin < 1, str(net_margin))

# Bad ticker: must return dict with at least {"ticker": ...} and not raise
rec_bad = fetch_yfinance_fundamentals("ZZZZNOTREAL999")
check("bad ticker returns dict (not raises)", isinstance(rec_bad, dict))
check("bad ticker dict has ticker key", rec_bad.get("ticker") == "ZZZZNOTREAL999")


# ══════════════════════════════════════════════════════════════════════════════
# 2. fetch_quarterly_financials
# ══════════════════════════════════════════════════════════════════════════════
section("2. fetch_quarterly_financials")

qf = fetch_quarterly_financials("MSFT")

check("MSFT returns non-empty DataFrame", not qf.empty)
check("ticker column = 'MSFT'",
      "ticker" in qf.columns and (qf["ticker"] == "MSFT").all())
check("period_date column is datetime",
      pd.api.types.is_datetime64_any_dtype(qf["period_date"]) if not qf.empty else True)
check("rows sorted ascending by period_date",
      qf["period_date"].is_monotonic_increasing if not qf.empty else True)

# Core income statement columns should be present
EXPECTED_Q_COLS = [
    "q_revenue", "q_net_income", "q_operating_income", "q_gross_profit",
    "q_eps_basic", "q_eps_diluted",
]
missing_q = [c for c in EXPECTED_Q_COLS if c not in qf.columns]
check("core quarterly income columns present",
      len(missing_q) == 0, str(missing_q))

# Revenue should be positive for MSFT
q_rev = qf["q_revenue"].dropna()
check("q_revenue > 0 throughout", (q_rev > 0).all() if len(q_rev) > 0 else True,
      str(q_rev.min()))

# QoQ growth: first row is NaN (no prior quarter)
check("q_revenue_qoq_pct: first row is NaN",
      pd.isna(qf["q_revenue_qoq_pct"].iloc[0]) if not qf.empty else True)

# YoY growth: first 4 rows are NaN
check("q_revenue_yoy_pct: first 4 rows are NaN",
      qf["q_revenue_yoy_pct"].iloc[:4].isna().all() if len(qf) >= 4 else True)

# Derived margins: gross margin should be in (0, 100) for MSFT
if "q_gross_margin" in qf.columns:
    gm_vals = qf["q_gross_margin"].dropna()
    check("q_gross_margin in (0, 100) for MSFT",
          ((gm_vals > 0) & (gm_vals < 100)).all() if len(gm_vals) > 0 else True,
          f"range: {gm_vals.min():.1f}–{gm_vals.max():.1f}")

# Balance sheet columns present where the quarter matches
BS_COLS = ["q_total_assets", "q_total_debt", "q_cash"]
for col in BS_COLS:
    check(f"{col} present in output", col in qf.columns)

# Bad ticker
qf_bad = fetch_quarterly_financials("ZZZZNOTREAL999")
check("bad ticker returns empty DataFrame", qf_bad.empty)


# ══════════════════════════════════════════════════════════════════════════════
# 3. build_macro_features
# ══════════════════════════════════════════════════════════════════════════════
section("3. build_macro_features")

macro = build_macro_features(start="2022-01-01", end="2023-01-01")

check("macro returns non-empty DataFrame", not macro.empty)
check("macro index is DatetimeIndex",
      isinstance(macro.index, pd.DatetimeIndex))

# All configured FRED series names should be columns
missing_macro = [c for c in FRED_SERIES.keys() if c not in macro.columns]
check("all FRED series present as columns",
      len(missing_macro) == 0, str(missing_macro))

# Derived: yield_curve_slope
check("yield_curve_slope column present",
      "yield_curve_slope" in macro.columns)
if "yield_curve_slope" in macro.columns and "yield_10y" in macro.columns and "yield_2y" in macro.columns:
    slope = macro["yield_curve_slope"].dropna()
    expected = (macro["yield_10y"] - macro["yield_2y"]).dropna()
    check("yield_curve_slope = yield_10y - yield_2y",
          (abs(slope - expected) < 1e-9).all() if len(slope) > 0 else True)

# Derived: cpi_mom
check("cpi_mom column present", "cpi_mom" in macro.columns)

# ffill: no NaNs after ffill on weekends (date range is daily, FRED is monthly/weekly)
# At least 90% of rows should be non-NaN for fed_funds_rate (monthly, so ffill fills)
ffill_ratio = macro["fed_funds_rate"].notna().mean()
check("fed_funds_rate mostly filled after ffill (>90%)",
      ffill_ratio > 0.9, f"fill ratio = {ffill_ratio:.2%}")

# Sanity: fed funds rate in plausible range for 2022
ffr = macro["fed_funds_rate"].dropna()
check("fed_funds_rate in [0, 20] range",
      ((ffr >= 0) & (ffr <= 20)).all() if len(ffr) > 0 else True,
      f"range: {ffr.min():.2f}–{ffr.max():.2f}")

# No-API-key path: patch env var and call
import unittest.mock as mock
with mock.patch("src.extractors.fundamentals.FRED_API_KEY", ""):
    macro_empty = build_macro_features()
check("empty FRED_API_KEY returns empty DataFrame", macro_empty.empty)


# ══════════════════════════════════════════════════════════════════════════════
# 4. fetch_insider_activity
# ══════════════════════════════════════════════════════════════════════════════
section("4. fetch_insider_activity")

INSIDER_KEYS = ["insider_buy_count", "insider_sell_count",
                "insider_net_shares", "has_insider_activity"]

edate = pd.Timestamp("2024-08-01")
ins = fetch_insider_activity("AAPL", "320193", edate)

check("returns a dict", isinstance(ins, dict))
check("all expected keys present",
      all(k in ins for k in INSIDER_KEYS), str(list(ins.keys())))
check("has_insider_activity is 0 or 1",
      ins.get("has_insider_activity") in (0, 1),
      str(ins.get("has_insider_activity")))
check("buy_count >= 0", ins.get("insider_buy_count", -1) >= 0)
check("sell_count >= 0", ins.get("insider_sell_count", -1) >= 0)

# has_insider_activity consistency
total_activity = ins["insider_buy_count"] + ins["insider_sell_count"]
check("has_insider_activity consistent with counts",
      ins["has_insider_activity"] == int(total_activity > 0),
      f"total={total_activity}, flag={ins['has_insider_activity']}")

# Bad CIK: should return the default dict (not raise)
ins_bad = fetch_insider_activity("FAKE", "0000000001", edate)
check("bad CIK returns default dict (no raise)", isinstance(ins_bad, dict))
check("bad CIK has all keys",
      all(k in ins_bad for k in INSIDER_KEYS), str(list(ins_bad.keys())))

# lookback_days respected: very short lookback should return 0 activity
ins_zero = fetch_insider_activity("AAPL", "320193", pd.Timestamp("2000-01-01"), lookback_days=1)
check("pre-data lookback returns 0 activity",
      ins_zero.get("has_insider_activity") == 0)


# ══════════════════════════════════════════════════════════════════════════════
# 5. build_fundamentals_dataset (mini integration)
# ══════════════════════════════════════════════════════════════════════════════
section("5. build_fundamentals_dataset (mini-universe, 2 tickers)")

mini_universe = pd.DataFrame([
    {"ticker": "AAPL", "cik": 320193},
    {"ticker": "MSFT", "cik": 789019},
])
mini_earnings = pd.DataFrame([
    {"ticker": "AAPL", "earnings_date": pd.Timestamp("2025-08-01")},
    {"ticker": "AAPL", "earnings_date": pd.Timestamp("2025-11-01")},
    {"ticker": "MSFT", "earnings_date": pd.Timestamp("2025-07-30")},
    {"ticker": "MSFT", "earnings_date": pd.Timestamp("2025-10-30")},
])

fd = build_fundamentals_dataset(mini_universe, mini_earnings,
                                save_snapshot=False, pause=0.2)

check("build returns non-empty DataFrame", not fd.empty)
check("both tickers present",
      {"AAPL","MSFT"}.issubset(set(fd["ticker"].unique())) if not fd.empty else False,
      str(fd["ticker"].unique().tolist() if not fd.empty else []))
check("one row per earnings event (4 rows)",
      len(fd) == 4 if not fd.empty else False, str(len(fd)))
check("earnings_date column present", "earnings_date" in fd.columns if not fd.empty else False)
check("no duplicate (ticker, earnings_date)",
      not fd.duplicated(["ticker","earnings_date"]).any() if not fd.empty else True)

# Static fundamentals attached
check("pe_trailing column present", "pe_trailing" in fd.columns if not fd.empty else False)
check("market_cap column present", "market_cap" in fd.columns if not fd.empty else False)

# Macro columns should be prefixed with 'macro_'
macro_cols = [c for c in fd.columns if c.startswith("macro_")] if not fd.empty else []
check("macro_ prefixed columns present", len(macro_cols) > 0,
      f"found: {macro_cols[:3]}")

# Quarterly columns snapped correctly
check("q_revenue column present", "q_revenue" in fd.columns if not fd.empty else False)

# Bad ticker in universe — should skip, real ticker still present
mixed_universe = pd.DataFrame([
    {"ticker": "AAPL",           "cik": 320193},
    {"ticker": "ZZZZNOTREAL999", "cik": None},
])
mixed_earnings = pd.DataFrame([
    {"ticker": "AAPL",           "earnings_date": pd.Timestamp("2025-08-01")},
    {"ticker": "ZZZZNOTREAL999", "earnings_date": pd.Timestamp("2025-08-01")},
])
fd2 = build_fundamentals_dataset(mixed_universe, mixed_earnings,
                                 save_snapshot=False, pause=0.1)
check("bad ticker in universe: no crash, AAPL present",
      not fd2.empty and "AAPL" in fd2["ticker"].values)
# Bad ticker still gets a row (with NaN fundamentals) — intentional design
# so the earnings spine stays complete for downstream joins
check("bad ticker row present with NaN fundamentals",
      "ZZZZNOTREAL999" in fd2["ticker"].values and
      pd.isna(fd2[fd2["ticker"] == "ZZZZNOTREAL999"]["pe_trailing"].iloc[0])
      if not fd2.empty else True)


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
