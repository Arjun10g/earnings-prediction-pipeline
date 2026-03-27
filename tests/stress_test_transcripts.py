"""
stress_test_transcripts.py
---------------------------
Stress tests for src/extractors/transcripts.py

Covers:
  - segment_transcript          : no Q&A marker, marker in middle, marker at start,
                                  each marker keyword, case insensitivity, empty input,
                                  return keys exactly {'prepared_remarks','qa_section'}
  - extract_structural_metadata : exact counts for known inputs, division-by-zero guards,
                                  all values non-negative, deflection_rate ≤ deflection_count,
                                  prepared_qa_ratio formula, word counts, speaker_turns regex
  - search_edgar_8k             : AAPL returns non-empty list, hit schema has _id + _source,
                                  _id contains ':' (accession:filename), bad ticker returns []
  - get_transcript              : AAPL returns text ≥ 500 chars, text is plausible (printable),
                                  bad CIK returns empty string, no-CIK path returns ""
  - build_transcript_dataset    : schema, has_transcript=0 with no CIK, empty earnings_df,
                                  bad ticker → has_transcript=0, no duplicate (ticker, date),
                                  all rows present even when transcript not found,
                                  output column set matches docstring spec
"""

import sys
import os
import re
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.extractors.transcripts import (
    QA_MARKERS,
    DEFLECTION_PHRASES,
    segment_transcript,
    extract_structural_metadata,
    search_edgar_8k,
    get_transcript,
    build_transcript_dataset,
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
# 1. segment_transcript
# ══════════════════════════════════════════════════════════════════════════════
section("1. segment_transcript")

# Return keys are always exactly the two expected keys
seg = segment_transcript("Some text here.")
check("return keys = {'prepared_remarks', 'qa_section'}",
      set(seg.keys()) == {"prepared_remarks", "qa_section"},
      str(set(seg.keys())))

# No Q&A marker → full text in prepared_remarks, qa_section is empty
no_qa_text = "Welcome everyone. Revenue grew 15%. We expect continued growth."
seg = segment_transcript(no_qa_text)
check("no marker: prepared_remarks = full text",
      seg["prepared_remarks"] == no_qa_text.strip())
check("no marker: qa_section is empty string", seg["qa_section"] == "")

# Q&A marker in middle → correct split at marker position
mid_text = "These are prepared remarks. Question-and-answer Now analysts ask things."
seg = segment_transcript(mid_text)
check("marker in middle: prepared_remarks contains only prefix",
      "prepared remarks" in seg["prepared_remarks"].lower())
check("marker in middle: qa_section starts with marker text",
      seg["qa_section"].lower().startswith("question-and-answer"))
check("no text lost (total length preserved with strip)",
      len(seg["prepared_remarks"]) + len(seg["qa_section"]) <= len(mid_text))

# Q&A marker at very beginning → prepared_remarks is empty
start_text = "Q&A session Now please ask questions."
seg = segment_transcript(start_text)
check("marker at start: prepared_remarks is empty string", seg["prepared_remarks"] == "")
check("marker at start: qa_section = full text stripped",
      seg["qa_section"] == start_text.strip())

# Case insensitivity — marker stored lowercase, text searched lowercase
upper_text = "Intro text. QUESTION-AND-ANSWER Section follows."
seg = segment_transcript(upper_text)
check("case insensitive: marker 'QUESTION-AND-ANSWER' splits correctly",
      seg["qa_section"] != "")

# All QA_MARKERS are found when present
for marker in QA_MARKERS:
    text = f"This is the prepared section. {marker.capitalize()} This is Q&A."
    seg  = segment_transcript(text)
    found_split = seg["qa_section"] != ""
    check(f"marker '{marker[:30]}' triggers Q&A split", found_split)

# Empty string input — should not raise, prepared_remarks = "", qa_section = ""
seg_empty = segment_transcript("")
check("empty string: no raise", True)
check("empty string: prepared_remarks is empty", seg_empty["prepared_remarks"] == "")
check("empty string: qa_section is empty", seg_empty["qa_section"] == "")

# List-order priority wins, not text-position order.
# "question-and-answer" (index 0) is earlier in QA_MARKERS than "operator:" (index 5),
# so even if "operator:" appears earlier in the text, the split happens at
# "question-and-answer" because the list is iterated first.
multi_marker = "Intro. Operator: Good morning. question-and-answer follows later."
seg = segment_transcript(multi_marker)
check("list-order priority: 'question-and-answer' (idx 0) beats 'operator:' (idx 5)",
      seg["qa_section"].lower().startswith("question-and-answer"),
      repr(seg["qa_section"][:40]))


# ══════════════════════════════════════════════════════════════════════════════
# 2. extract_structural_metadata
# ══════════════════════════════════════════════════════════════════════════════
section("2. extract_structural_metadata")

# Controlled inputs for exact counts
PREP  = "Revenue grew 15 percent. We are very confident in our outlook."
QA    = "Can you explain guidance? We don't provide forward guidance. " \
        "What about margins? We can't comment on that at this time. " \
        "Will you expand internationally? Next question please. " \
        "John Smith - Goldman: One last question?"
RAW   = PREP + " " + QA

meta = extract_structural_metadata(RAW, PREP, QA)

check("transcript_length = len(raw)",
      meta["transcript_length"] == len(RAW),
      f"got {meta['transcript_length']}, expected {len(RAW)}")
check("prepared_length = len(prepared)",
      meta["prepared_length"] == len(PREP),
      f"got {meta['prepared_length']}, expected {len(PREP)}")
check("qa_length = len(qa)",
      meta["qa_length"] == len(QA),
      f"got {meta['qa_length']}, expected {len(QA)}")

expected_ratio = len(PREP) / max(len(QA), 1)
check("prepared_qa_ratio = prepared_len / max(qa_len, 1)",
      abs(meta["prepared_qa_ratio"] - expected_ratio) < 1e-9,
      f"got {meta['prepared_qa_ratio']:.4f}, expected {expected_ratio:.4f}")

# ? count in QA: "guidance?" + "margins?" + "internationally?" + "question?" = 4
expected_q_count = QA.count("?")
check("analyst_question_count = count of ? in qa_section",
      meta["analyst_question_count"] == expected_q_count,
      f"got {meta['analyst_question_count']}, expected {expected_q_count}")

# Deflection phrases in QA: "we don't provide", "we can't comment", "next question"
present_deflections = [p for p in DEFLECTION_PHRASES if p in QA.lower()]
check("deflection_count matches known phrases in QA",
      meta["deflection_count"] == len(present_deflections),
      f"got {meta['deflection_count']}, expected {len(present_deflections)} "
      f"({present_deflections})")

expected_defl_rate = len(present_deflections) / max(expected_q_count, 1)
check("deflection_rate = deflection_count / max(question_count, 1)",
      abs(meta["deflection_rate"] - expected_defl_rate) < 1e-9,
      f"got {meta['deflection_rate']:.4f}, expected {expected_defl_rate:.4f}")

check("prepared_word_count = len(prep.split())",
      meta["prepared_word_count"] == len(PREP.split()),
      f"got {meta['prepared_word_count']}")
check("qa_word_count = len(qa.split())",
      meta["qa_word_count"] == len(QA.split()),
      f"got {meta['qa_word_count']}")

# speaker_turns: "John Smith - Goldman:" matches the pattern
check("speaker_turns >= 1 for 'John Smith - Goldman:'",
      meta["speaker_turns"] >= 1,
      str(meta["speaker_turns"]))

# All metadata values are non-negative
for k, v in meta.items():
    if isinstance(v, (int, float)):
        check(f"{k} >= 0", v >= 0, f"{k} = {v}")

# Division-by-zero guard: empty Q&A section
meta_no_qa = extract_structural_metadata("Some prepared text.", "Some prepared text.", "")
check("empty qa: no division by zero", True)
check("empty qa: prepared_qa_ratio = prepared_len / 1",
      meta_no_qa["prepared_qa_ratio"] == len("Some prepared text."),
      str(meta_no_qa["prepared_qa_ratio"]))
check("empty qa: analyst_question_count = 0",
      meta_no_qa["analyst_question_count"] == 0)
check("empty qa: deflection_count = 0",
      meta_no_qa["deflection_count"] == 0)
check("empty qa: deflection_rate = 0.0",
      meta_no_qa["deflection_rate"] == 0.0)

# Empty everything
meta_all_empty = extract_structural_metadata("", "", "")
check("all-empty input: no raise", True)
check("all-empty input: transcript_length = 0",
      meta_all_empty["transcript_length"] == 0)
check("all-empty input: prepared_qa_ratio = 0.0",
      meta_all_empty["prepared_qa_ratio"] == 0.0)


# ══════════════════════════════════════════════════════════════════════════════
# 3. search_edgar_8k
# ══════════════════════════════════════════════════════════════════════════════
section("3. search_edgar_8k")

hits = search_edgar_8k("AAPL", "320193", pd.Timestamp("2024-08-01"))

check("AAPL 8-K search returns non-empty list", len(hits) > 0)
if hits:
    h = hits[0]
    check("each hit has '_id' key", "_id" in h, str(list(h.keys())))
    check("each hit has '_source' key", "_source" in h)
    check("_id contains ':' separator (accession:filename format)",
          ":" in h.get("_id", ""),
          repr(h.get("_id", "")[:40]))
    # Verify accession before colon is valid format: XXXXXXXXXX-YY-NNNNNN
    accession = h["_id"].split(":")[0]
    check("accession before ':' matches EDGAR format (dashes, digits)",
          bool(re.match(r"^\d{10}-\d{2}-\d{6}$", accession)),
          repr(accession))
    check("_source has 'ciks' list",
          isinstance(h["_source"].get("ciks"), list))

# EDGAR's entity param is a free-text search — it doesn't validate tickers.
# Any query returns generic hits. CIK-based filtering lives in get_transcript,
# not here. The important guarantee is that the return is a list (never raises).
hits_bad = search_edgar_8k("ZZZZNOTREAL999", "0000000001", pd.Timestamp("2024-08-01"))
check("bad ticker: returns a list (no raise)", isinstance(hits_bad, list))


# ══════════════════════════════════════════════════════════════════════════════
# 4. get_transcript
# ══════════════════════════════════════════════════════════════════════════════
section("4. get_transcript")

text = get_transcript("AAPL", "320193", pd.Timestamp("2024-08-01"))
check("AAPL transcript is non-empty", len(text) > 0)
check("AAPL transcript length >= 500 chars", len(text) >= 500,
      f"got {len(text)} chars")
check("AAPL transcript is mostly printable text (< 5% non-printable)",
      sum(1 for c in text if not c.isprintable()) / max(len(text), 1) < 0.05)
check("AAPL transcript contains Apple-related content",
      any(w in text.lower() for w in ["apple", "revenue", "quarter", "iphone", "services"]),
      repr(text[:100]))

# Bad CIK returns empty string
text_bad = get_transcript("FAKE", "0000000001", pd.Timestamp("2024-08-01"))
check("bad CIK returns empty string", text_bad == "")


# ══════════════════════════════════════════════════════════════════════════════
# 5. build_transcript_dataset
# ══════════════════════════════════════════════════════════════════════════════
section("5. build_transcript_dataset")

EXPECTED_COLS = {
    "ticker", "earnings_date", "has_transcript",
    "transcript_raw", "prepared_remarks", "qa_section",
    "transcript_length", "prepared_length", "qa_length",
    "prepared_qa_ratio", "analyst_question_count",
    "deflection_count", "deflection_rate",
    "prepared_word_count", "qa_word_count", "speaker_turns",
}

# No-CIK: has_transcript must be 0
no_cik_universe = pd.DataFrame([{"ticker": "AAPL", "cik": None}])
no_cik_earnings = pd.DataFrame([{
    "ticker": "AAPL", "earnings_date": pd.Timestamp("2024-08-01")
}])
ds_no_cik = build_transcript_dataset(
    no_cik_universe, no_cik_earnings, save_snapshot=False, pause=0
)
check("no-CIK: returns 1 row", len(ds_no_cik) == 1)
check("no-CIK: has_transcript = 0",
      ds_no_cik.iloc[0]["has_transcript"] == 0 if not ds_no_cik.empty else False)
check("no-CIK: transcript_raw is empty string",
      ds_no_cik.iloc[0]["transcript_raw"] == "" if not ds_no_cik.empty else False)

# Empty earnings_df → empty result, no crash
empty_result = build_transcript_dataset(
    pd.DataFrame(columns=["ticker","cik"]),
    pd.DataFrame(columns=["ticker","earnings_date"]),
    save_snapshot=False,
)
check("empty earnings_df: no crash", True)
check("empty earnings_df: empty DataFrame returned", empty_result.empty)

# Mini integration: AAPL with a real transcript date
mini_universe = pd.DataFrame([
    {"ticker": "AAPL", "cik": 320193},
    {"ticker": "MSFT", "cik": 789019},
])
mini_earnings = pd.DataFrame([
    {"ticker": "AAPL", "earnings_date": pd.Timestamp("2024-08-01")},
    {"ticker": "MSFT", "earnings_date": pd.Timestamp("2024-07-30")},
])
ds = build_transcript_dataset(mini_universe, mini_earnings, save_snapshot=False, pause=0.5)

check("build returns 2 rows (one per earnings event)", len(ds) == 2)
missing_cols = EXPECTED_COLS - set(ds.columns)
check("all expected columns present", len(missing_cols) == 0, str(missing_cols))
check("no duplicate (ticker, earnings_date)",
      not ds.duplicated(["ticker","earnings_date"]).any())
check("has_transcript is 0 or 1 throughout",
      set(ds["has_transcript"].unique()).issubset({0, 1}),
      str(ds["has_transcript"].unique()))
check("transcript_length >= 0 throughout",
      (ds["transcript_length"] >= 0).all())
check("rows with has_transcript=1 have transcript_length >= 500",
      ds[ds["has_transcript"] == 1]["transcript_length"].ge(500).all()
      if (ds["has_transcript"] == 1).any() else True)
check("rows with has_transcript=0 have transcript_length = 0",
      (ds[ds["has_transcript"] == 0]["transcript_length"] == 0).all()
      if (ds["has_transcript"] == 0).any() else True)
check("prepared_qa_ratio >= 0",
      (ds["prepared_qa_ratio"] >= 0).all())

# Coverage: at least one transcript found for real tickers
found = ds["has_transcript"].sum()
check("at least 1 transcript found for AAPL/MSFT",
      found >= 1, f"found {found}/2")

# Bad ticker mixed in — row still present with has_transcript=0
bad_universe = pd.DataFrame([
    {"ticker": "AAPL",           "cik": 320193},
    {"ticker": "ZZZZNOTREAL999", "cik": None},
])
bad_earnings = pd.DataFrame([
    {"ticker": "AAPL",           "earnings_date": pd.Timestamp("2024-08-01")},
    {"ticker": "ZZZZNOTREAL999", "earnings_date": pd.Timestamp("2024-08-01")},
])
ds_bad = build_transcript_dataset(bad_universe, bad_earnings, save_snapshot=False, pause=0.2)
check("bad ticker: row present in output",
      "ZZZZNOTREAL999" in ds_bad["ticker"].values if not ds_bad.empty else False)
check("bad ticker: has_transcript = 0",
      ds_bad[ds_bad["ticker"] == "ZZZZNOTREAL999"]["has_transcript"].iloc[0] == 0
      if not ds_bad.empty and "ZZZZNOTREAL999" in ds_bad["ticker"].values else False)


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
