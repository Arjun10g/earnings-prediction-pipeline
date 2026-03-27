"""
stress_test_earnings.py
-----------------------
Stress tests for src/extractors/earnings.py

Covers:
  - fetch_earnings_yfinance  : valid ticker, bad ticker, output schema
  - fetch_revenue_yfinance   : valid ticker, bad ticker, YoY logic
  - fetch_eps_edgar          : valid CIK, bad CIK, malformed JSON path
  - compute_beat_streak      : all-beat, all-miss, alternating, NaN surprise, single row, empty
  - extract_guidance_flag    : all keyword groups, ambiguous, empty, None, case-insensitive
  - build_earnings_dataset   : 2-ticker mini-universe, no-CIK path, bad ticker graceful skip
"""

import sys
import os
import numpy as np
import pandas as pd

# ── ensure project root is on path ────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.extractors.earnings import (
    fetch_earnings_yfinance,
    fetch_revenue_yfinance,
    fetch_eps_edgar,
    compute_beat_streak,
    extract_guidance_flag,
    build_earnings_dataset,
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


# ══════════════════════════════════════════════════════════════════════════════
# 1. fetch_earnings_yfinance
# ══════════════════════════════════════════════════════════════════════════════
section("1. fetch_earnings_yfinance")

df_aapl = fetch_earnings_yfinance("AAPL")
check("AAPL returns non-empty DataFrame",
      not df_aapl.empty)
check("AAPL has required columns",
      {"ticker","earnings_date","eps_estimate","eps_actual","eps_surprise_pct"}.issubset(df_aapl.columns),
      str(df_aapl.columns.tolist()))
check("earnings_date is timezone-naive",
      df_aapl["earnings_date"].dt.tz is None if not df_aapl.empty else True)
check("earnings_date within START_DATE / END_DATE range",
      (df_aapl["earnings_date"] >= "2015-01-01").all() and
      (df_aapl["earnings_date"] <= pd.Timestamp.today()).all()
      if not df_aapl.empty else True)
check("ticker column is always 'AAPL'",
      (df_aapl["ticker"] == "AAPL").all() if not df_aapl.empty else True)
check("no duplicate earnings_date rows",
      not df_aapl.duplicated("earnings_date").any() if not df_aapl.empty else True)

df_bad = fetch_earnings_yfinance("ZZZZNOTREAL999")
check("bad ticker returns empty DataFrame", df_bad.empty)
check("bad ticker does not raise", True)   # reaching here means no exception


# ══════════════════════════════════════════════════════════════════════════════
# 2. fetch_revenue_yfinance
# ══════════════════════════════════════════════════════════════════════════════
section("2. fetch_revenue_yfinance")

df_rev = fetch_revenue_yfinance("MSFT")
check("MSFT returns non-empty DataFrame", not df_rev.empty)
check("MSFT has required columns",
      {"ticker","earnings_date","revenue_actual","revenue_yoy_pct","revenue_qoq_pct"}.issubset(df_rev.columns),
      str(df_rev.columns.tolist()))
check("revenue_actual is numeric",
      pd.api.types.is_numeric_dtype(df_rev["revenue_actual"]) if not df_rev.empty else True)
check("rows sorted ascending by earnings_date",
      df_rev["earnings_date"].is_monotonic_increasing if not df_rev.empty else True)
check("YoY pct change: first 4 rows are NaN (need 4 prior quarters)",
      df_rev["revenue_yoy_pct"].iloc[:4].isna().all() if len(df_rev) >= 4 else True)

df_rev_bad = fetch_revenue_yfinance("ZZZZNOTREAL999")
check("bad ticker returns empty DataFrame", df_rev_bad.empty)


# ══════════════════════════════════════════════════════════════════════════════
# 3. fetch_eps_edgar
# ══════════════════════════════════════════════════════════════════════════════
section("3. fetch_eps_edgar")

# AAPL CIK = 320193
df_edgar = fetch_eps_edgar("AAPL", "320193")
check("AAPL EDGAR returns non-empty DataFrame", not df_edgar.empty,
      "SEC may be throttling or offline — check manually if this fails")
check("AAPL EDGAR has required columns",
      {"ticker","earnings_date","eps_diluted_edgar"}.issubset(df_edgar.columns)
      if not df_edgar.empty else True)
check("no duplicate earnings_date in EDGAR output",
      not df_edgar.duplicated("earnings_date").any() if not df_edgar.empty else True)
check("EDGAR eps_diluted_edgar is numeric",
      pd.api.types.is_numeric_dtype(df_edgar["eps_diluted_edgar"]) if not df_edgar.empty else True)

df_edgar_bad_cik = fetch_eps_edgar("FAKE", "0000000001")
check("non-existent CIK returns empty DataFrame (graceful)", df_edgar_bad_cik.empty)

df_edgar_garbage = fetch_eps_edgar("FAKE", "not_a_number_at_all!!!")
check("garbage CIK string does not raise", df_edgar_garbage.empty)


# ══════════════════════════════════════════════════════════════════════════════
# 4. compute_beat_streak
# ══════════════════════════════════════════════════════════════════════════════
section("4. compute_beat_streak")

def make_earnings(ticker, surprises):
    dates = pd.date_range("2022-01-01", periods=len(surprises), freq="QE")
    return pd.DataFrame({
        "ticker"         : ticker,
        "earnings_date"  : dates,
        "eps_surprise_pct": surprises,
    })

# All beats: streaks should be 0,1,2,3,4
df_all_beat = make_earnings("AAA", [5, 3, 2, 1, 4])
out = compute_beat_streak(df_all_beat)
check("all-beat: first row streak = 0", out.iloc[0]["beat_streak"] == 0)
check("all-beat: streaks are 0,1,2,3,4",
      out["beat_streak"].tolist() == [0, 1, 2, 3, 4],
      str(out["beat_streak"].tolist()))

# All misses: every streak should be 0
df_all_miss = make_earnings("BBB", [-1, -2, -3, -4])
out = compute_beat_streak(df_all_miss)
check("all-miss: all streaks = 0",
      (out["beat_streak"] == 0).all(), str(out["beat_streak"].tolist()))

# Alternating beat/miss: beat(5), miss(-1), beat(3), miss(-2)
# beat_streak = how many consecutive PRIOR quarters beat, regardless of current
# Row 0 (beat): 0 prior         → 0
# Row 1 (miss): 1 prior beat    → 1
# Row 2 (beat): 0 (prior=miss)  → 0
# Row 3 (miss): 1 prior beat    → 1
df_alt = make_earnings("CCC", [5, -1, 3, -2])
out = compute_beat_streak(df_alt)
check("alternating: streaks = [0,1,0,1]",
      out["beat_streak"].tolist() == [0, 1, 0, 1], str(out["beat_streak"].tolist()))

# Beat, beat, miss, beat
# Row 0 (beat): 0             → 0
# Row 1 (beat): 1 prior beat  → 1
# Row 2 (miss): 2 prior beats → 2
# Row 3 (beat): 0 (prior=miss)→ 0
df_mixed = make_earnings("DDD", [2, 3, -1, 4])
out = compute_beat_streak(df_mixed)
check("mixed [beat,beat,miss,beat]: streaks = [0,1,2,0]",
      out["beat_streak"].tolist() == [0, 1, 2, 0],
      str(out["beat_streak"].tolist()))

# NaN surprise mid-stream: [2, NaN, 3, 4]
# Row 0 (2):   0 prior                → 0
# Row 1 (NaN): 1 prior beat           → 1
# Row 2 (3):   0 (prior=NaN, not > 0) → 0
# Row 3 (4):   1 prior beat           → 1
df_nan = make_earnings("EEE", [2.0, float("nan"), 3.0, 4.0])
out = compute_beat_streak(df_nan)
check("NaN surprise: streaks = [0,1,0,1]",
      out["beat_streak"].tolist() == [0, 1, 0, 1],
      str(out["beat_streak"].tolist()))

# Single-row ticker
df_single = make_earnings("FFF", [1.0])
out = compute_beat_streak(df_single)
check("single-row ticker: streak = [0]",
      out["beat_streak"].tolist() == [0],
      str(out["beat_streak"].tolist()))

# Two tickers interleaved — streaks must be per-ticker
df_two = pd.concat([
    make_earnings("GGG", [2, 3, 4]),   # expected: 0,1,2
    make_earnings("HHH", [-1, -2, 5]), # expected: 0,0,0
], ignore_index=True)
out = compute_beat_streak(df_two)
ggg = out[out["ticker"]=="GGG"]["beat_streak"].tolist()
hhh = out[out["ticker"]=="HHH"]["beat_streak"].tolist()
check("two-ticker GGG streaks = [0,1,2]", ggg == [0,1,2], str(ggg))
check("two-ticker HHH streaks = [0,0,0]", hhh == [0,0,0], str(hhh))

# Non-sequential DataFrame index: [1, 2, -1, 3] → [0,1,2,0]
df_nonseq = make_earnings("III", [1, 2, -1, 3])
df_nonseq.index = [10, 20, 30, 40]
out = compute_beat_streak(df_nonseq)
check("non-sequential input index: streaks = [0,1,2,0]",
      out["beat_streak"].tolist() == [0,1,2,0],
      str(out["beat_streak"].tolist()))

# Empty DataFrame
out_empty = compute_beat_streak(pd.DataFrame(columns=["ticker","earnings_date","eps_surprise_pct"]))
check("empty DataFrame does not raise", True)


# ══════════════════════════════════════════════════════════════════════════════
# 5. extract_guidance_flag
# ══════════════════════════════════════════════════════════════════════════════
section("5. extract_guidance_flag")

# Raise keywords
check("'raised guidance' → 1",      extract_guidance_flag("We raised guidance for Q4.") == 1)
check("'raising' → 1",              extract_guidance_flag("We are raising our outlook.") == 1)
check("'increased guidance' → 1",   extract_guidance_flag("increased guidance by 10%.") == 1)
check("'raise guidance' → 1",       extract_guidance_flag("We raise guidance.") == 1)

# Lower keywords
check("'lowered' → -1",             extract_guidance_flag("We lowered our forecast.") == -1)
check("'cut guidance' → -1",        extract_guidance_flag("Management cut guidance.") == -1)
check("'withdrew guidance' → -1",   extract_guidance_flag("The company withdrew guidance.") == -1)
check("'below guidance' → -1",      extract_guidance_flag("Results came in below guidance.") == -1)

# Maintain keywords
check("'reaffirm' → 0",             extract_guidance_flag("We reaffirm our outlook.") == 0)
check("'on track' → 0",             extract_guidance_flag("We remain on track to meet targets.") == 0)
check("'maintained' → 0",           extract_guidance_flag("Guidance was maintained.") == 0)
check("'unchanged guidance' → 0",   extract_guidance_flag("unchanged guidance for FY25.") == 0)

# Ambiguous / no signal
check("no keyword → None",          extract_guidance_flag("Revenue grew 12% YoY.") is None)
check("empty string → None",        extract_guidance_flag("") is None)
check("None-ish falsy → None",      extract_guidance_flag(None) is None)  # type: ignore

# Case insensitivity
check("'RAISED' uppercase → 1",     extract_guidance_flag("RAISED GUIDANCE FOR NEXT QUARTER") == 1)
check("'Lowered' mixed case → -1",  extract_guidance_flag("Lowered Our Forecast This Quarter") == -1)
check("'Reaffirm' mixed case → 0",  extract_guidance_flag("Management Reaffirmed the Outlook") == 0)

# Raise keyword wins over maintain (order of precedence: raise > lower > maintain)
check("raise beats maintain in same text → 1",
      extract_guidance_flag("We raised guidance and reaffirm our confidence.") == 1)


# ══════════════════════════════════════════════════════════════════════════════
# 6. build_earnings_dataset (mini-universe, no snapshots)
# ══════════════════════════════════════════════════════════════════════════════
section("6. build_earnings_dataset (mini-universe, 2 tickers)")

mini_universe = pd.DataFrame([
    {"ticker": "AAPL", "cik": 320193,   "sector": "Technology",
     "sub_industry": "Consumer Electronics", "market_cap": 3e12, "log_market_cap": 21.8},
    {"ticker": "MSFT", "cik": 789019,   "sector": "Technology",
     "sub_industry": "Systems Software",     "market_cap": 3e12, "log_market_cap": 21.8},
])

ds = build_earnings_dataset(mini_universe, save_snapshot=False, pause=0.2)

check("build returns non-empty DataFrame", not ds.empty)
check("both tickers present",
      {"AAPL","MSFT"}.issubset(set(ds["ticker"].unique())) if not ds.empty else False,
      str(ds["ticker"].unique().tolist() if not ds.empty else []))
check("beat_streak column present", "beat_streak" in ds.columns if not ds.empty else False)
check("sector column propagated", "sector" in ds.columns if not ds.empty else False)
check("no duplicate (ticker, earnings_date) pairs",
      not ds.duplicated(["ticker","earnings_date"]).any() if not ds.empty else True,
      str(ds[ds.duplicated(["ticker","earnings_date"])][["ticker","earnings_date"]].head()))

# Build with a bad ticker mixed in — should skip gracefully, not crash
mini_with_bad = pd.DataFrame([
    {"ticker": "AAPL",           "cik": 320193, "sector": "Technology",
     "sub_industry": "CE", "market_cap": 3e12, "log_market_cap": 21.8},
    {"ticker": "ZZZZNOTREAL999", "cik": None,   "sector": "Unknown",
     "sub_industry": "N/A", "market_cap": 2e9, "log_market_cap": 21.4},
])
ds2 = build_earnings_dataset(mini_with_bad, save_snapshot=False, pause=0.1)
check("bad ticker in universe: no crash, AAPL data present",
      not ds2.empty and "AAPL" in ds2["ticker"].values)
check("bad ticker not in output",
      "ZZZZNOTREAL999" not in ds2["ticker"].values if not ds2.empty else True)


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
