"""
transcripts.py
--------------
Fetches earnings call transcripts from SEC EDGAR 8-K filings.

For each earnings event:
  - Searches EDGAR full-text search for 8-K filings near the earnings date
  - Retrieves exhibit text (prepared remarks + Q&A)
  - Segments into prepared remarks vs Q&A sections
  - Extracts structural metadata: length, question count, deflection count
  - Flags missing transcripts with has_transcript=0

Raw text is stored here — NLP feature extraction happens in nlp_features.py.
"""

import re
import time
import threading
import requests
import pandas as pd
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from src.utils.logger import get_logger, log_pipeline_header, snapshot_path
from configs.config import RAW_DIR

logger = get_logger(__name__)

EDGAR_HEADERS      = {"User-Agent": "earnings-pipeline research@example.com"}
EDGAR_SEARCH_URL   = "https://efts.sec.gov/LATEST/search-index"
EDGAR_ARCHIVE_BASE = "https://www.sec.gov"
HTML_TAG_RE        = re.compile(r"<[^>]+>")
WHITESPACE_RE      = re.compile(r"\s{2,}")


# ── EDGAR rate limiter ─────────────────────────────────────────────────────────
# EDGAR allows 10 req/s per IP. We cap at 5 req/s to stay safe.

class _TokenBucket:
    """Thread-safe token bucket rate limiter."""
    def __init__(self, rate: float, capacity: int):
        self._rate     = rate       # tokens per second
        self._capacity = capacity
        self._tokens   = float(capacity)
        self._last     = time.monotonic()
        self._lock     = threading.Lock()

    def acquire(self):
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last
            self._tokens = min(
                self._capacity,
                self._tokens + elapsed * self._rate,
            )
            self._last = now
            if self._tokens >= 1:
                self._tokens -= 1
                return
        # Not enough tokens — sleep until one is available
        sleep_time = (1 - self._tokens) / self._rate
        time.sleep(sleep_time)
        self.acquire()


_EDGAR_LIMITER = _TokenBucket(rate=5, capacity=5)   # 5 req/s, burst of 5


def _edgar_get(url: str, params: dict = None, retries: int = 4) -> dict:
    """
    Rate-limited EDGAR GET with exponential backoff retry on failure.
    Returns parsed JSON dict, or empty dict on permanent failure.
    """
    for attempt in range(retries):
        _EDGAR_LIMITER.acquire()
        try:
            resp = requests.get(
                url,
                params  = params,
                headers = EDGAR_HEADERS,
                timeout = 15,
            )
            if resp.status_code == 429:
                wait = 2 ** attempt
                logger.warning(f"EDGAR 429 — backing off {wait}s")
                time.sleep(wait)
                continue
            if not resp.text.strip():
                wait = 2 ** attempt
                logger.debug(f"EDGAR empty response — backing off {wait}s")
                time.sleep(wait)
                continue
            return resp.json()
        except (ValueError, requests.RequestException) as e:
            wait = 2 ** attempt
            logger.debug(f"EDGAR request failed ({e}) — backing off {wait}s")
            time.sleep(wait)
    return {}


# ── EDGAR search ───────────────────────────────────────────────────────────────

def search_edgar_8k(
    ticker       : str,
    cik          : str,
    earnings_date: pd.Timestamp,
    window_days  : int = 4,
) -> list[dict]:
    """
    Searches EDGAR full-text search for 8-K filings containing
    earnings call keywords within window_days of the earnings date.
    Returns a list of filing hit dicts from EDGAR search API.
    """
    start = (earnings_date - timedelta(days=window_days)).strftime("%Y-%m-%d")
    end   = (earnings_date + timedelta(days=window_days)).strftime("%Y-%m-%d")

    # Single search term — "earnings call" has highest hit rate and lowest latency
    params = {
        "q"        : '"earnings call"',
        "forms"    : "8-K",
        "dateRange": "custom",
        "startdt"  : start,
        "enddt"    : end,
        "entity"   : ticker,
    }
    data = _edgar_get(EDGAR_SEARCH_URL, params=params)
    hits = data.get("hits", {}).get("hits", [])
    if hits:
        logger.debug(f"{ticker}: {len(hits)} 8-K hit(s) around {earnings_date.date()}.")
    return hits


def get_exhibit_urls(
    cik        : str,
    accession  : str,
) -> list[str]:
    """
    Fetches the filing index page for a given accession number
    and returns URLs of exhibit files (99.1, 99.2) which
    typically contain earnings call prepared remarks.
    """
    cik_plain    = str(int(cik))
    accession_no = accession.replace("-", "")

    index_url = (
        f"{EDGAR_ARCHIVE_BASE}/Archives/edgar/data/"
        f"{cik_plain}/{accession_no}/{accession}-index.htm"
    )

    try:
        _EDGAR_LIMITER.acquire()
        resp     = requests.get(index_url, headers=EDGAR_HEADERS, timeout=10)
        # Find exhibit links — looking for ex99 pattern
        ex_urls  = re.findall(
            r'href="(/Archives/edgar/data/[^"]+\.htm)"',
            resp.text,
            re.IGNORECASE,
        )
        # Prioritise exhibit 99.1 and 99.2
        priority = [u for u in ex_urls if "ex99" in u.lower() or "exhibit99" in u.lower()]
        return priority if priority else ex_urls

    except Exception as e:
        logger.warning(f"Index fetch failed ({accession}) — {e}")
        return []


def fetch_exhibit_text(exhibit_url: str) -> str:
    """
    Fetches raw text from an EDGAR exhibit URL.
    Strips HTML tags and normalises whitespace.
    Returns empty string on failure.
    """
    try:
        _EDGAR_LIMITER.acquire()
        resp = requests.get(
            EDGAR_ARCHIVE_BASE + exhibit_url,
            headers = EDGAR_HEADERS,
            timeout = 20,
        )
        text = HTML_TAG_RE.sub(" ", resp.text)
        text = WHITESPACE_RE.sub(" ", text).strip()
        return text

    except Exception as e:
        logger.warning(f"Exhibit fetch failed ({exhibit_url}) — {e}")
        return ""


# ── Transcript retrieval ───────────────────────────────────────────────────────

def get_transcript(
    ticker       : str,
    cik          : str,
    earnings_date: pd.Timestamp,
) -> str:
    """
    Attempts to retrieve a full earnings call transcript for a given
    ticker and earnings date via EDGAR 8-K filing search.

    Returns raw transcript text, or empty string if not found.
    Minimum length check (500 chars) filters out non-transcript exhibits.
    """
    hits = search_edgar_8k(ticker, cik, earnings_date)

    cik_padded = str(cik).zfill(10)

    for hit in hits:
        source     = hit.get("_source", {})

        # _id format is "accession_number:filename" — extract only the accession
        raw_id    = hit.get("_id", "")
        accession = raw_id.split(":")[0]
        if not accession:
            continue

        # Skip hits that don't belong to this company's CIK
        hit_ciks = [str(c).zfill(10) for c in source.get("ciks", [])]
        if hit_ciks and cik_padded not in hit_ciks:
            continue

        exhibit_urls = get_exhibit_urls(cik, accession)

        for url in exhibit_urls:
            text = fetch_exhibit_text(url)
            if len(text) >= 500:
                return text

        time.sleep(0.5)

    return ""


# ── Transcript segmentation ────────────────────────────────────────────────────

QA_MARKERS = [
    "question-and-answer",
    "q&a session",
    "question and answer",
    "open the floor to questions",
    "we will now begin the question",
    "operator:",
    "questions from our",
    "first question comes from",
    "take questions",
]


def segment_transcript(text: str) -> dict[str, str]:
    """
    Splits a transcript into prepared remarks and Q&A sections
    by searching for common Q&A opening phrases.

    Returns:
        dict with keys: prepared_remarks, qa_section
        If no Q&A marker found, full text goes to prepared_remarks.
    """
    text_lower  = text.lower()
    split_idx   = None

    for marker in QA_MARKERS:
        idx = text_lower.find(marker)
        if idx != -1:
            split_idx = idx
            break

    if split_idx is not None:
        return {
            "prepared_remarks": text[:split_idx].strip(),
            "qa_section"      : text[split_idx:].strip(),
        }

    return {
        "prepared_remarks": text.strip(),
        "qa_section"      : "",
    }


# ── Structural metadata extraction ────────────────────────────────────────────

DEFLECTION_PHRASES = [
    "we don't provide",
    "not in a position",
    "we can't comment",
    "we don't disclose",
    "next question",
    "i'll pass on that",
    "we won't be providing",
    "we don't quantify",
    "not going to comment",
    "we aren't going to",
    "i'd rather not",
]


def extract_structural_metadata(
    transcript_raw   : str,
    prepared_remarks : str,
    qa_section       : str,
) -> dict:
    """
    Extracts numeric structural features from transcript sections.
    These are fast rule-based features computed before FinBERT encoding.

    Returns a flat dict of structural features.
    """
    metadata = {}

    # Lengths
    metadata["transcript_length"]  = len(transcript_raw)
    metadata["prepared_length"]    = len(prepared_remarks)
    metadata["qa_length"]          = len(qa_section)

    # Prepared to Q&A ratio — high ratio = management talked a lot
    metadata["prepared_qa_ratio"]  = (
        len(prepared_remarks) / max(len(qa_section), 1)
    )

    # Analyst question count — number of ? in Q&A
    metadata["analyst_question_count"] = len(
        re.findall(r"\?", qa_section)
    )

    # Deflection count — management evasiveness proxy
    qa_lower = qa_section.lower()
    metadata["deflection_count"] = sum(
        1 for phrase in DEFLECTION_PHRASES
        if phrase in qa_lower
    )

    # Deflection rate — normalised by questions asked
    metadata["deflection_rate"] = (
        metadata["deflection_count"] /
        max(metadata["analyst_question_count"], 1)
    )

    # Word counts
    metadata["prepared_word_count"] = len(prepared_remarks.split())
    metadata["qa_word_count"]       = len(qa_section.split())

    # Speaker turn count in Q&A — proxy for number of analysts on call
    # Count lines that look like "Analyst Name - Firm:"
    metadata["speaker_turns"] = len(
        re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\s*[-—:]\s*", transcript_raw)
    )

    return metadata


# ── Master transcript builder ──────────────────────────────────────────────────

def _fetch_one_transcript(
    ticker        : str,
    cik           : str | None,
    earnings_date : pd.Timestamp,
) -> dict:
    """
    Fetches and processes a single earnings call transcript.
    Returns the full record dict (has_transcript=0 on failure).
    """
    record = {
        "ticker"               : ticker,
        "earnings_date"        : earnings_date,
        "has_transcript"       : 0,
        "transcript_raw"       : "",
        "prepared_remarks"     : "",
        "qa_section"           : "",
        "transcript_length"    : 0,
        "prepared_length"      : 0,
        "qa_length"            : 0,
        "prepared_qa_ratio"    : 0.0,
        "analyst_question_count": 0,
        "deflection_count"     : 0,
        "deflection_rate"      : 0.0,
        "prepared_word_count"  : 0,
        "qa_word_count"        : 0,
        "speaker_turns"        : 0,
    }

    # Only fetch transcripts for 2020-onward — EDGAR 8-K coverage is sparse before that
    if not cik or earnings_date.year < 2020:
        return record

    raw_text = get_transcript(ticker, cik, earnings_date)

    if raw_text and len(raw_text) >= 500:
        segments = segment_transcript(raw_text)
        metadata = extract_structural_metadata(
            raw_text,
            segments["prepared_remarks"],
            segments["qa_section"],
        )
        record.update({
            "has_transcript"  : 1,
            "transcript_raw"  : raw_text,
            "prepared_remarks": segments["prepared_remarks"],
            "qa_section"      : segments["qa_section"],
        })
        record.update(metadata)

    return record


def build_transcript_dataset(
    universe     : pd.DataFrame,
    earnings_df  : pd.DataFrame,
    save_snapshot: bool = True,
    pause        : float = 0.0,
    max_workers  : int  = 4,
) -> pd.DataFrame:
    """
    For each earnings event:
      1. Attempt EDGAR transcript retrieval (parallelized)
      2. Segment into prepared remarks + Q&A
      3. Extract structural metadata
      4. Flag has_transcript = 0 if not found

    Returns one row per (ticker, earnings_date) with raw text columns
    and structural metadata — ready for nlp_features.py.

    Columns returned:
      ticker, earnings_date, has_transcript,
      transcript_raw, prepared_remarks, qa_section,
      transcript_length, prepared_length, qa_length,
      prepared_qa_ratio, analyst_question_count,
      deflection_count, deflection_rate,
      prepared_word_count, qa_word_count, speaker_turns
    """
    log_pipeline_header(logger, "Transcript Dataset Builder")

    # Build CIK lookup
    cik_map = (
        universe.set_index("ticker")["cik"]
        .apply(lambda x: str(int(x)) if pd.notna(x) else None)
        .to_dict()
    )

    total = len(earnings_df)
    events = [
        (row["ticker"], cik_map.get(row["ticker"]), pd.Timestamp(row["earnings_date"]))
        for _, row in earnings_df.iterrows()
    ]

    all_records = [None] * total
    completed   = 0
    found_count = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_idx = {
            pool.submit(_fetch_one_transcript, ticker, cik, edate): i
            for i, (ticker, cik, edate) in enumerate(events)
        }

        for fut in as_completed(future_to_idx):
            idx = future_to_idx[fut]
            completed += 1
            try:
                record = fut.result()
                all_records[idx] = record
                if record["has_transcript"]:
                    found_count += 1
                if completed % 500 == 0 or completed == total:
                    logger.info(
                        f"[{completed}/{total}] transcripts processed "
                        f"({found_count} found)"
                    )
            except Exception as e:
                ticker, _, edate = events[idx]
                logger.warning(f"{ticker} {edate.date()}: failed — {e}")
                all_records[idx] = {
                    "ticker": ticker, "earnings_date": edate,
                    "has_transcript": 0,
                }

    all_records = [r for r in all_records if r is not None]
    result   = pd.DataFrame(all_records)
    coverage = found_count / max(total, 1) * 100

    logger.info(
        f"Transcript dataset complete: {len(result)} events, "
        f"{found_count} transcripts found ({coverage:.1f}% coverage)."
    )

    if save_snapshot:
        path = snapshot_path("transcripts", RAW_DIR)

        # Save without raw text columns to keep snapshot size manageable
        # Raw text is large — save separately if needed
        snapshot_cols = [
            c for c in result.columns
            if c not in ("transcript_raw", "prepared_remarks", "qa_section")
        ]
        result[snapshot_cols].to_parquet(path, index=False)

        # Save full text separately
        text_path = path.replace("transcripts_", "transcript_text_")
        result.to_parquet(text_path, index=False)

        logger.info(f"Transcript metadata snapshot: {path}")
        logger.info(f"Full transcript text snapshot: {text_path}")

    return result


# ── Loader ─────────────────────────────────────────────────────────────────────

def load_latest_transcripts(include_text: bool = True) -> pd.DataFrame:
    """
    Loads the most recent transcript snapshot from data/raw/.
    Set include_text=False to load metadata only (faster, smaller).
    """
    import os
    import glob

    prefix  = "transcript_text_" if include_text else "transcripts_"
    pattern = os.path.join(RAW_DIR, f"{prefix}*.parquet")
    files   = sorted(glob.glob(pattern))

    if not files:
        logger.warning(f"No transcript snapshot found (prefix={prefix}).")
        return pd.DataFrame()

    latest = files[-1]
    logger.info(f"Loading transcripts from snapshot: {latest}")
    return pd.read_parquet(latest)