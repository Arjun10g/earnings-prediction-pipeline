"""
nlp_features.py
---------------
Converts raw transcript text into a dense NLP feature vector
per earnings event.

Two-stage design:
  Stage 1 — FinBERT encoding (expensive, run once per training cycle)
    - Encode prepared remarks and Q&A separately via frozen FinBERT
    - Sliding window for long documents
    - Mean pool across windows and across the two sections
    - Compress 768-dim → 32-dim via PCA (fit on train only)

  Stage 2 — Explicit linguistic features (fast, rule-based)
    - Sentiment word ratios (positive, negative, balance)
    - Uncertainty and hedging language density
    - Forward-looking statement ratio
    - Guidance signal (raise / maintain / lower)
    - Readability (Flesch-Kincaid, pure Python — no NLTK needed)
    - Cross-quarter tone shift vs prior quarter
    - Management vs analyst section comparison

Output per row:
  - 32 embed_pca_N columns (FinBERT → PCA)
  - ~35 explicit linguistic features
  - has_transcript flag (0 = missing — model relies on structured branch)
"""

import re
import os
import pickle
import numpy as np
import pandas as pd
from typing import Optional
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from src.utils.logger import get_logger, log_pipeline_header, snapshot_path
from configs.config import (
    PCA_COMPONENTS, PROCESSED_DIR, MODELS_DIR, SEED,
    FINBERT_MODEL, FINBERT_DEVICE,
    FINBERT_MAX_LEN, FINBERT_STRIDE,
)

logger = get_logger(__name__)


# ── Pure-Python readability ────────────────────────────────────────────────────
# No NLTK or network dependency — works fully offline

def _count_syllables(word: str) -> int:
    """Estimates syllable count via vowel-group heuristic."""
    word   = word.lower().strip(".,!?;:'\"")
    if not word:
        return 0
    vowels = "aeiouy"
    count  = 0
    prev_v = False
    for ch in word:
        is_v   = ch in vowels
        if is_v and not prev_v:
            count += 1
        prev_v = is_v
    if word.endswith("e") and count > 1:
        count -= 1
    return max(1, count)


def flesch_kincaid_grade(text: str) -> float:
    """
    Pure-Python Flesch-Kincaid grade level.
    FK = 0.39 * (words/sentences) + 11.8 * (syllables/words) - 15.59
    Higher grade = more complex language — potential obfuscation signal.
    """
    if not text or len(text.strip()) < 20:
        return 0.0
    sentences = max(len(re.findall(r"[.!?]+", text)), 1)
    words     = re.findall(r"\b[a-zA-Z]+\b", text)
    if not words:
        return 0.0
    syllables = sum(_count_syllables(w) for w in words)
    asl       = len(words) / sentences           # avg sentence length
    asw       = syllables  / len(words)          # avg syllables per word
    return round(0.39 * asl + 11.8 * asw - 15.59, 2)


def avg_word_length(text: str) -> float:
    """Mean character length of words — simpler complexity proxy."""
    words = re.findall(r"\b[a-zA-Z]+\b", text)
    return round(float(np.mean([len(w) for w in words])), 4) if words else 0.0


# ── Vocabulary lists ───────────────────────────────────────────────────────────

UNCERTAINTY_WORDS = {
    "may", "might", "could", "uncertain", "uncertainty", "unclear",
    "possible", "possibly", "potential", "potentially", "risk", "risks",
    "volatile", "volatility", "unpredictable", "unknown", "ambiguous",
}
HEDGE_WORDS = {
    "approximately", "roughly", "around", "about", "nearly", "almost",
    "generally", "typically", "usually", "tends", "relatively", "somewhat",
    "largely", "broadly",
}
FORWARD_WORDS = {
    "will", "expect", "expects", "expected", "project", "projects",
    "projected", "anticipate", "anticipates", "anticipated", "forecast",
    "forecasts", "forecasted", "guidance", "outlook", "plan", "plans",
    "planned", "intend", "intends", "target", "targets", "trajectory",
}
NEGATION_WORDS = {
    "not", "no", "never", "neither", "nor", "cannot", "cant",
    "wont", "dont", "doesnt", "didnt", "havent", "hasnt", "isnt",
    "arent", "wasnt", "werent",
}
POSITIVE_WORDS = {
    "strong", "strength", "record", "growth", "grew", "exceeded",
    "beat", "outperform", "accelerate", "momentum", "confidence",
    "confident", "optimistic", "robust", "solid", "excellent",
    "outstanding", "positive", "opportunity", "opportunities", "expand",
    "expansion", "milestone", "exceptional", "ahead", "outperformed",
}
NEGATIVE_WORDS = {
    "weak", "weakness", "decline", "declining", "miss", "missed",
    "challenge", "challenges", "difficult", "difficulty", "headwind",
    "headwinds", "pressure", "pressures", "concern", "concerns",
    "disappoint", "disappointed", "disappointing", "deteriorate",
    "uncertain", "caution", "cautious", "slowdown", "decelerate",
    "contraction", "soften", "softening", "below",
}
GUIDANCE_RAISE_KW = {
    "raised", "raising", "increased guidance", "above guidance",
    "raised outlook", "raising guidance", "raise guidance",
    "increasing our guidance", "raised our",
}
GUIDANCE_LOWER_KW = {
    "lowered", "reducing guidance", "below guidance", "cut guidance",
    "withdrew guidance", "withdrawing guidance", "reducing our outlook",
    "lowering our guidance", "reduced our guidance",
}
GUIDANCE_MAINTAIN_KW = {
    "reaffirm", "reaffirms", "maintained", "maintaining", "on track",
    "in line with", "consistent with our", "unchanged guidance",
    "reiterate our", "reiterating",
}
DEFLECTION_PHRASES = [
    "we don't provide", "not in a position", "we can't comment",
    "we don't disclose", "next question", "i'll pass on that",
    "we won't be providing", "we don't quantify", "not going to comment",
    "we aren't going to", "i'd rather not",
]

# ── Additional vocabulary sets ─────────────────────────────────────────────────

# Modal strength: strong = confident commitment, weak = tentative
STRONG_MODAL_WORDS = {
    "will", "shall", "must", "definitely", "certainly", "assured",
    "guaranteed", "committed", "certain", "absolutely", "undoubtedly",
    "confident", "conviction", "clearly",
}
WEAK_MODAL_WORDS = {
    "may", "might", "could", "possibly", "perhaps", "potentially",
    "conceivably", "presumably", "arguably", "tentatively", "uncertain",
    "unsure", "unclear",
}

# Loughran-McDonald-inspired expansions
LITIGIOUS_WORDS = {
    "lawsuit", "litigation", "litigious", "attorney", "attorneys",
    "legal", "alleged", "allegation", "complaint", "plaintiff",
    "defendant", "settlement", "judgment", "penalties", "violation",
    "enforcement", "subpoena", "investigation", "audit", "inquiry",
    "regulatory", "compliance", "noncompliance", "indemnification",
    "arbitration", "injunction", "liability", "contingent",
}
CONSTRAINING_WORDS = {
    "constrained", "constraint", "constraints", "limited", "limits",
    "restriction", "restrictions", "restricted", "prohibited", "prohibition",
    "ceiling", "cap", "capped", "bounded", "hampered", "inhibited",
    "prevented", "precluded", "impeded",
}

# Adversative / hedging-via-contrast
CONTRAST_WORDS = {
    "however", "although", "despite", "nevertheless", "notwithstanding",
    "whereas", "nonetheless", "albeit", "conversely", "yet", "still",
    "even so", "on the other hand", "that said", "while", "though",
}

# Thematic / topic-specific vocabularies
AI_INNOVATION_WORDS = {
    "artificial intelligence", "machine learning", "automation",
    "digitize", "digitization", "digital transformation", "cloud",
    "saas", "platform", "algorithm", "generative", "innovation",
    "innovative", "disruptive", "disruption", "technology", "software",
    "semiconductor", "compute", "inference", "model",
}
SUPPLY_CHAIN_WORDS = {
    "supply chain", "inventory", "backlog", "logistics", "procurement",
    "vendor", "supplier", "fulfillment", "lead time", "bottleneck",
    "shortage", "throughput", "capacity", "availability", "sourcing",
}
MA_WORDS = {
    "acquisition", "acquire", "acquired", "merger", "divest",
    "divestiture", "consolidate", "consolidation", "synergy", "synergies",
    "integration", "spinoff", "buyout", "takeover", "partnership",
    "joint venture", "strategic combination",
}
RESTRUCTURE_WORDS = {
    "restructure", "restructuring", "layoff", "layoffs", "reduction",
    "workforce", "headcount", "downsizing", "rightsizing", "eliminate",
    "elimination", "severance", "reorganization", "impairment",
    "write-off", "writeoff", "charge", "non-recurring",
}
SHAREHOLDER_RETURN_WORDS = {
    "buyback", "repurchase", "dividend", "dividends", "payout",
    "distribution", "return of capital", "share count", "dilution",
    "accretive", "yield",
}
COMPETITION_WORDS = {
    "competitor", "competitive", "competition", "market share", "compete",
    "differentiate", "differentiation", "moat", "pricing power",
    "commoditize", "win rate", "displacement", "churn", "retention",
}
MANAGEMENT_ACCOUNTABILITY_WORDS = {
    "accountability", "accountable", "responsibility", "responsible",
    "ownership", "transparent", "transparency", "disclose", "disclosed",
    "proactive", "decisive", "execution", "delivering",
}


# ── Text utilities ─────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Strip HTML artifacts and normalise whitespace."""
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&[a-z]+;",  " ", text)
    text = re.sub(r"\s+",       " ", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    """
    Lowercase word tokenization.
    Preserves hyphenated compounds (e.g. 'year-over-year', 'state-of-the-art')
    as single tokens — stripping only leading/trailing punctuation.
    """
    tokens = []
    for w in text.lower().split():
        # Strip surrounding punctuation but keep internal hyphens
        cleaned = re.sub(r"^[^a-z]+|[^a-z]+$", "", w)
        # Drop tokens that are purely punctuation or empty
        if cleaned and re.search(r"[a-z]", cleaned):
            tokens.append(cleaned)
    return tokens


def _count_financial_numerics(text: str) -> dict:
    """
    Counts specific financial numeric patterns in raw text.
    These are specificity signals — concrete numbers signal management confidence.
    """
    tl = text.lower()
    return {
        "dollar_count"       : len(re.findall(
            r"\$\s*\d+(?:[.,]\d+)*(?:\s*(?:billion|million|trillion|thousand))?",
            tl, re.IGNORECASE)),
        "percentage_count"   : len(re.findall(r"\d+(?:\.\d+)?\s*%", tl)),
        "large_number_count" : len(re.findall(
            r"\d+(?:\.\d+)?\s*(?:billion|million|trillion)", tl, re.IGNORECASE)),
        "quarter_ref_count"  : len(re.findall(
            r"\bq[1-4]\b|\bfirst quarter\b|\bsecond quarter\b"
            r"|\bthird quarter\b|\bfourth quarter\b", tl, re.IGNORECASE)),
        "fiscal_year_ref_count": len(re.findall(
            r"\bfy\s*20\d{2}\b|\bfiscal year\b|\bfull[- ]year\b", tl, re.IGNORECASE)),
        "basis_point_count"  : len(re.findall(
            r"\bbasis\s+points?\b|\bbps\b", tl, re.IGNORECASE)),
    }


def _sentence_stats(text: str) -> dict:
    """
    Sentence-level length statistics.
    High variance or unusually long sentences may indicate obfuscation.
    """
    empty = {
        "sent_count"       : 0,
        "avg_sent_len"     : 0.0,
        "sent_len_variance": 0.0,
        "long_sent_ratio"  : 0.0,
        "max_sent_len"     : 0,
    }
    if not text or len(text.strip()) < 20:
        return empty

    raw_sentences = re.split(r"[.!?]+", text)
    sentences     = [s.strip() for s in raw_sentences if len(s.strip()) > 5]
    if not sentences:
        return empty

    lengths = [len(re.findall(r"\b[a-zA-Z]+\b", s)) for s in sentences]
    lengths = [l for l in lengths if l > 0]
    if not lengths:
        return empty

    return {
        "sent_count"       : len(lengths),
        "avg_sent_len"     : float(np.mean(lengths)),
        "sent_len_variance": float(np.var(lengths)),
        "long_sent_ratio"  : sum(1 for l in lengths if l > 30) / len(lengths),
        "max_sent_len"     : int(max(lengths)),
    }


def _type_token_ratio(tokens: list[str]) -> float:
    """Lexical diversity: unique tokens / total tokens. Higher = richer vocabulary."""
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def _phrase_density(text_lower: str, phrases: set, total_words: int) -> float:
    """Counts all phrase occurrences in text_lower, normalised by total_words."""
    return sum(text_lower.count(p) for p in phrases) / max(total_words, 1)


# ── Explicit linguistic features ───────────────────────────────────────────────

def extract_linguistic_features(
    transcript_raw  : str,
    prepared_remarks: str,
    qa_section      : str,
) -> dict:
    """
    Extracts ~35 explicit linguistic and structural features.
    All outputs are numeric — safe to concatenate with embedding vector.
    """
    feats = {}

    full      = clean_text(transcript_raw)
    prepared  = clean_text(prepared_remarks)
    qa        = clean_text(qa_section)

    words_full = tokenize(full)
    words_prep = tokenize(prepared)
    words_qa   = tokenize(qa)

    total      = max(len(words_full), 1)
    total_prep = max(len(words_prep), 1)
    total_qa   = max(len(words_qa),   1)

    # ── Sentiment ratios — full transcript ────────────────────────────────────
    feats["positive_word_ratio"]    = (
        sum(1 for w in words_full if w in POSITIVE_WORDS) / total
    )
    feats["negative_word_ratio"]    = (
        sum(1 for w in words_full if w in NEGATIVE_WORDS) / total
    )
    feats["sentiment_word_balance"] = (
        feats["positive_word_ratio"] - feats["negative_word_ratio"]
    )

    # ── Sentiment ratios — prepared remarks only ──────────────────────────────
    feats["prep_positive_ratio"]    = (
        sum(1 for w in words_prep if w in POSITIVE_WORDS) / total_prep
    )
    feats["prep_negative_ratio"]    = (
        sum(1 for w in words_prep if w in NEGATIVE_WORDS) / total_prep
    )
    feats["prep_sentiment_balance"] = (
        feats["prep_positive_ratio"] - feats["prep_negative_ratio"]
    )

    # ── Sentiment ratios — Q&A only ───────────────────────────────────────────
    feats["qa_positive_ratio"]      = (
        sum(1 for w in words_qa if w in POSITIVE_WORDS) / total_qa
    )
    feats["qa_negative_ratio"]      = (
        sum(1 for w in words_qa if w in NEGATIVE_WORDS) / total_qa
    )

    # Management tone vs analyst Q&A tone delta
    feats["mgmt_vs_qa_sentiment"]   = (
        feats["prep_sentiment_balance"] -
        (feats["qa_positive_ratio"] - feats["qa_negative_ratio"])
    )

    # ── Uncertainty and hedging ───────────────────────────────────────────────
    feats["uncertainty_ratio"]      = (
        sum(1 for w in words_full if w in UNCERTAINTY_WORDS) / total
    )
    feats["hedge_density"]          = (
        sum(1 for w in words_full if w in HEDGE_WORDS) / total
    )
    feats["negation_density"]       = (
        sum(1 for w in words_full if w in NEGATION_WORDS) / total
    )

    # ── Forward-looking language ──────────────────────────────────────────────
    feats["forward_looking_ratio"]  = (
        sum(1 for w in words_full if w in FORWARD_WORDS) / total
    )
    feats["prep_forward_ratio"]     = (
        sum(1 for w in words_prep if w in FORWARD_WORDS) / total_prep
    )

    # ── Guidance signal ───────────────────────────────────────────────────────
    full_lower = full.lower()
    raise_hits    = sum(1 for kw in GUIDANCE_RAISE_KW    if kw in full_lower)
    lower_hits    = sum(1 for kw in GUIDANCE_LOWER_KW    if kw in full_lower)
    maintain_hits = sum(1 for kw in GUIDANCE_MAINTAIN_KW if kw in full_lower)

    feats["guidance_raise_count"]    = raise_hits
    feats["guidance_lower_count"]    = lower_hits
    feats["guidance_maintain_count"] = maintain_hits
    feats["guidance_net_signal"]     = raise_hits - lower_hits

    # ── Readability ───────────────────────────────────────────────────────────
    feats["readability_fk_grade"]   = flesch_kincaid_grade(prepared)
    feats["avg_word_length"]        = avg_word_length(prepared)

    # ── Modal verb strength ───────────────────────────────────────────────────
    feats["strong_modal_ratio"] = (
        sum(1 for w in words_full if w in STRONG_MODAL_WORDS) / total
    )
    feats["weak_modal_ratio"] = (
        sum(1 for w in words_full if w in WEAK_MODAL_WORDS) / total
    )
    # Positive ratio: >1 = more confident than tentative, <1 = more tentative
    strong_count = feats["strong_modal_ratio"] * total
    weak_count   = feats["weak_modal_ratio"]   * total
    feats["modal_confidence_ratio"] = strong_count / max(weak_count, 1)

    # ── Deflection density (DEFLECTION_PHRASES previously unused) ─────────────
    feats["deflection_density"] = (
        sum(1 for p in DEFLECTION_PHRASES if p in qa.lower()) / total_qa
    )

    # ── Litigious / constraining language ─────────────────────────────────────
    feats["litigious_density"] = (
        sum(1 for w in words_full if w in LITIGIOUS_WORDS) / total
    )
    feats["constraining_density"] = (
        sum(1 for w in words_full if w in CONSTRAINING_WORDS) / total
    )

    # ── Contrast / adversative language ──────────────────────────────────────
    feats["contrast_density"] = _phrase_density(full_lower, CONTRAST_WORDS, total)

    # ── Thematic signals ──────────────────────────────────────────────────────
    feats["ai_innovation_density"]  = _phrase_density(full_lower, AI_INNOVATION_WORDS,  total)
    feats["supply_chain_density"]   = _phrase_density(full_lower, SUPPLY_CHAIN_WORDS,   total)
    feats["ma_density"]             = _phrase_density(full_lower, MA_WORDS,             total)
    feats["restructure_density"]    = _phrase_density(full_lower, RESTRUCTURE_WORDS,    total)
    feats["shareholder_return_density"] = _phrase_density(
        full_lower, SHAREHOLDER_RETURN_WORDS, total
    )
    feats["competition_density"]    = _phrase_density(full_lower, COMPETITION_WORDS,    total)
    feats["mgmt_accountability_density"] = _phrase_density(
        full_lower, MANAGEMENT_ACCOUNTABILITY_WORDS, total
    )

    # ── Financial specificity (numeric density) ───────────────────────────────
    num = _count_financial_numerics(full)
    feats.update(num)
    feats["numeric_density"] = (
        (num["dollar_count"] + num["percentage_count"] +
         num["large_number_count"] + num["basis_point_count"]) / total
    )

    # ── Expanded metric mention counts ────────────────────────────────────────
    # Deduplicated: multi-word phrases checked first to avoid double-counting
    metric_keywords = {
        "revenue_mentions"   : ["total revenue", "revenue", "net sales", "sales"],
        "margin_mentions"    : ["gross margin", "operating margin", "net margin",
                                "profitability", "margins"],
        "guidance_mentions"  : ["full-year guidance", "full year guidance",
                                "guidance", "outlook", "next quarter"],
        "growth_mentions"    : ["year-over-year growth", "revenue growth",
                                "growth", "grew", "growing", "expansion"],
        "cost_mentions"      : ["operating expenses", "cost of goods", "cost",
                                "expense", "efficiency"],
        "cash_mentions"      : ["free cash flow", "cash flow", "cash",
                                "liquidity", "balance sheet"],
        "ebitda_mentions"    : ["adjusted ebitda", "ebitda", "operating income",
                                "adjusted earnings"],
        "capex_mentions"     : ["capital expenditure", "capital expenditures",
                                "capex", "capital investment"],
        "buyback_mentions"   : ["share repurchase", "buyback", "repurchased",
                                "returning capital"],
        "debt_mentions"      : ["net debt", "long-term debt", "leverage",
                                "debt", "borrowing"],
        "rd_mentions"        : ["research and development", "r&d", "research"],
    }
    for feat_name, keywords in metric_keywords.items():
        # Count each occurrence but avoid double-counting sub-phrases:
        # traverse longest keyword first and subtract already-counted spans
        counted = 0
        remaining = full_lower
        for kw in sorted(keywords, key=len, reverse=True):
            occ = remaining.count(kw)
            counted   += occ
            # Replace counted occurrences with placeholder to avoid re-match
            remaining  = remaining.replace(kw, " " * len(kw))
        feats[feat_name] = counted

    # ── Sentence-level statistics ─────────────────────────────────────────────
    feats.update(_sentence_stats(prepared))
    qa_sent = _sentence_stats(qa)
    feats["qa_avg_sent_len"]      = qa_sent["avg_sent_len"]
    feats["qa_sent_len_variance"] = qa_sent["sent_len_variance"]
    feats["qa_long_sent_ratio"]   = qa_sent["long_sent_ratio"]

    # ── Lexical diversity ─────────────────────────────────────────────────────
    feats["type_token_ratio"]      = _type_token_ratio(words_full)
    feats["prep_type_token_ratio"] = _type_token_ratio(words_prep)
    feats["qa_type_token_ratio"]   = _type_token_ratio(words_qa)

    # ── Pronoun analysis (management unity vs personal accountability) ─────────
    we_words  = {"we", "our", "us", "ours", "ourselves"}
    i_words   = {"i", "me", "my", "mine", "myself"}
    we_count  = sum(1 for w in words_full if w in we_words)
    i_count   = sum(1 for w in words_full if w in i_words)
    feats["pronoun_we_ratio"] = we_count  / total
    feats["pronoun_i_ratio"]  = i_count   / total
    feats["we_vs_i_ratio"]    = we_count  / max(i_count, 1)

    # ── Section-specific readability ──────────────────────────────────────────
    feats["qa_readability_fk_grade"] = flesch_kincaid_grade(qa)
    feats["prep_avg_word_length"]    = avg_word_length(prepared)
    feats["qa_avg_word_length"]      = avg_word_length(qa)

    return feats


# ── Cross-quarter tone shift ───────────────────────────────────────────────────

def compute_tone_shift(
    current : dict,
    prior   : Optional[dict],
) -> dict:
    """
    Computes delta between current and prior quarter linguistic features.
    Returns zero-filled dict if no prior quarter exists.

    Positive shift = improvement, negative = deterioration.
    """
    shift_keys = [
        ("tone_shift_positive",      "positive_word_ratio"),
        ("tone_shift_negative",      "negative_word_ratio"),
        ("tone_shift_balance",       "sentiment_word_balance"),
        ("tone_shift_uncertainty",   "uncertainty_ratio"),
        ("tone_shift_forward",       "forward_looking_ratio"),
        ("tone_shift_guidance",      "guidance_net_signal"),
        # New shift features
        ("tone_shift_strong_modal",  "strong_modal_ratio"),
        ("tone_shift_weak_modal",    "weak_modal_ratio"),
        ("tone_shift_litigious",     "litigious_density"),
        ("tone_shift_deflection",    "deflection_density"),
        ("tone_shift_numeric",       "numeric_density"),
        ("tone_shift_readability",   "readability_fk_grade"),
        ("tone_shift_ttr",           "type_token_ratio"),
    ]

    if prior is None:
        return {k: 0.0 for k, _ in shift_keys}

    return {
        shift_key: float(current.get(feat_key, 0) - prior.get(feat_key, 0))
        for shift_key, feat_key in shift_keys
    }


# ── FinBERT encoder ────────────────────────────────────────────────────────────

class FinBERTEncoder:
    """
    Frozen FinBERT encoder.
    Encodes a document into a mean-pooled 768-dim embedding.
    Model weights are loaded lazily on first call.
    On Apple Silicon sets device to MPS for GPU acceleration.
    """

    def __init__(
        self,
        model_name : str = FINBERT_MODEL,
        device     : str = FINBERT_DEVICE,
        max_length : int = FINBERT_MAX_LEN,
        stride     : int = FINBERT_STRIDE,
    ):
        self.model_name = model_name
        self.device     = device
        self.max_length = max_length
        self.stride     = stride
        self._model     = None
        self._tokenizer = None

    def _load(self):
        """Lazy load — imports torch/transformers on first call only."""
        if self._model is not None:
            return

        logger.info(f"Loading FinBERT ({self.model_name}) on {self.device}...")

        from transformers import AutoTokenizer, AutoModel
        import torch

        # Validate device
        if self.device == "mps" and not torch.backends.mps.is_available():
            logger.warning("MPS not available — falling back to CPU.")
            self.device = "cpu"
        elif self.device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available — falling back to CPU.")
            self.device = "cpu"

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model     = AutoModel.from_pretrained(self.model_name)
        self._model.eval()
        self._model.to(self.device)

        logger.info("FinBERT loaded and ready.")

    def encode_document(self, text: str) -> np.ndarray:
        """
        Encodes a single document using a sliding window.
        Each window is encoded independently then mean-pooled.
        Returns a 768-dim numpy array.
        """
        self._load()
        import torch

        text = clean_text(text)
        if not text or len(text.strip()) < 20:
            return np.zeros(768)

        tokens    = self._tokenizer(
            text,
            return_tensors    = "pt",
            truncation        = False,
            add_special_tokens= False,
        )
        input_ids = tokens["input_ids"][0]
        total_len = len(input_ids)

        embeddings = []
        start      = 0

        while start < total_len:
            end    = min(start + self.max_length - 2, total_len)
            window = input_ids[start:end].unsqueeze(0).to(self.device)
            mask   = torch.ones_like(window)

            with torch.no_grad():
                out = self._model(input_ids=window, attention_mask=mask)

            # CLS token as document representation
            cls_embed = (
                out.last_hidden_state[:, 0, :]
                .squeeze(0)
                .cpu()
                .numpy()
            )
            embeddings.append(cls_embed)

            if end >= total_len:
                break
            start += self.stride

        return np.mean(embeddings, axis=0)

    def encode_sections(
        self,
        prepared_remarks: str,
        qa_section      : str,
    ) -> np.ndarray:
        """
        Encodes prepared remarks and Q&A separately then mean pools.
        Treating sections separately preserves the signal difference
        between management tone and analyst interaction tone.
        Returns a single 768-dim vector.
        """
        vecs = []
        if prepared_remarks and len(prepared_remarks.strip()) > 20:
            vecs.append(self.encode_document(prepared_remarks))
        if qa_section and len(qa_section.strip()) > 20:
            vecs.append(self.encode_document(qa_section))

        if not vecs:
            return np.zeros(768)

        return np.mean(vecs, axis=0)


# ── PCA compressor ─────────────────────────────────────────────────────────────

class EmbeddingCompressor:
    """
    Fits PCA on training embeddings, reduces 768 → PCA_COMPONENTS dims.
    Fit on training data only — applied to val/test without refitting.
    Persisted to disk between retraining cycles.
    """

    def __init__(self, n_components: int = PCA_COMPONENTS):
        self.n_components  = n_components
        self.actual_comps  = n_components
        self.pca           = None
        self.scaler        = StandardScaler()
        self.fitted        = False
        self._save_path    = os.path.join(
            MODELS_DIR, "embedding_compressor.pkl"
        )

    def fit(self, embeddings: np.ndarray):
        """
        Fits scaler + PCA on training embeddings.
        Clamps n_components to min(n_components, n_samples-1)
        to handle small batches gracefully.
        """
        n_samples          = embeddings.shape[0]
        self.actual_comps  = min(
            self.n_components,
            n_samples - 1,
            embeddings.shape[1],
        )

        if self.actual_comps < self.n_components:
            logger.warning(
                f"PCA clamped to {self.actual_comps} components "
                f"({n_samples} samples available)."
            )

        self.pca    = PCA(n_components=self.actual_comps, random_state=SEED)
        scaled      = self.scaler.fit_transform(embeddings)
        self.pca.fit(scaled)
        self.fitted = True

        explained   = self.pca.explained_variance_ratio_.sum()
        logger.info(
            f"PCA({self.actual_comps}) fitted — "
            f"explained variance: {explained*100:.1f}%"
        )
        self._save()

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Transforms embeddings. Zero-pads to n_components if PCA
        was clamped during fit — downstream always receives
        a consistent vector width.
        """
        if not self.fitted:
            raise RuntimeError(
                "EmbeddingCompressor must be fitted before transform."
            )
        scaled     = self.scaler.transform(embeddings)
        compressed = self.pca.transform(scaled)

        # Pad to full n_components if clamped
        if compressed.shape[1] < self.n_components:
            pad = np.zeros((
                compressed.shape[0],
                self.n_components - compressed.shape[1],
            ))
            compressed = np.concatenate([compressed, pad], axis=1)

        return compressed

    def fit_transform(self, embeddings: np.ndarray) -> np.ndarray:
        self.fit(embeddings)
        return self.transform(embeddings)

    def _save(self):
        os.makedirs(MODELS_DIR, exist_ok=True)
        with open(self._save_path, "wb") as f:
            pickle.dump({
                "pca"         : self.pca,
                "scaler"      : self.scaler,
                "n_components": self.n_components,
                "actual_comps": self.actual_comps,
            }, f)
        logger.info(f"Compressor saved: {self._save_path}")

    @classmethod
    def load(cls) -> "EmbeddingCompressor":
        """Loads a previously fitted compressor from disk."""
        obj       = cls()
        save_path = os.path.join(MODELS_DIR, "embedding_compressor.pkl")

        if not os.path.exists(save_path):
            raise FileNotFoundError(
                f"No compressor found at {save_path}. "
                "Run build_nlp_features with is_train=True first."
            )
        with open(save_path, "rb") as f:
            state = pickle.load(f)

        obj.pca          = state["pca"]
        obj.scaler       = state["scaler"]
        obj.n_components = state["n_components"]
        obj.actual_comps = state["actual_comps"]
        obj.fitted       = True
        logger.info(f"Compressor loaded: {save_path}")
        return obj


# ── Master NLP feature builder ─────────────────────────────────────────────────

def build_nlp_features(
    transcript_df : pd.DataFrame,
    is_train      : bool = True,
    compressor    : Optional[EmbeddingCompressor] = None,
    use_finbert   : bool = True,
    save_snapshot : bool = True,
) -> tuple[pd.DataFrame, EmbeddingCompressor]:
    """
    Full NLP feature engineering pipeline per earnings event.

    Args:
        transcript_df : output of build_transcript_dataset() —
                        must have: ticker, earnings_date,
                        transcript_raw, prepared_remarks,
                        qa_section, has_transcript
        is_train      : if True fits PCA compressor on this batch
        compressor    : pass existing fitted compressor for val/test
        use_finbert   : if False uses zero embeddings (fast testing)
        save_snapshot : save output parquet to data/processed/

    Returns:
        (features_df, compressor)
        features_df has one row per earnings event with all NLP features.
    """
    log_pipeline_header(logger, "NLP Feature Builder")

    encoder    = FinBERTEncoder() if use_finbert else None
    records    = []
    embeddings = []

    # Sort by ticker + date for correct tone shift computation
    df = transcript_df.sort_values(
        ["ticker", "earnings_date"]
    ).reset_index(drop=True)

    prior_features: dict[str, Optional[dict]] = {}
    total = len(df)

    for i, row in df.iterrows():
        ticker     = row["ticker"]
        has_t      = int(row.get("has_transcript", 0))
        raw        = str(row.get("transcript_raw",   "") or "")
        prepared   = str(row.get("prepared_remarks", "") or "")
        qa         = str(row.get("qa_section",       "") or "")

        record = {
            "ticker"        : ticker,
            "earnings_date" : row["earnings_date"],
            "has_transcript": has_t,
        }

        if has_t and len(raw) >= 100:

            # ── Explicit linguistic features ───────────────────────────────────
            ling  = extract_linguistic_features(raw, prepared, qa)
            record.update(ling)

            # ── Tone shift vs prior quarter ────────────────────────────────────
            shift = compute_tone_shift(ling, prior_features.get(ticker))
            record.update(shift)
            prior_features[ticker] = ling

            # ── FinBERT embedding ──────────────────────────────────────────────
            if use_finbert and encoder is not None:
                embed = encoder.encode_sections(prepared, qa)
            else:
                embed = np.zeros(768)

        else:
            # Missing transcript — zero out all NLP features without running
            # the full pipeline on dummy text (fragile and wasteful).
            # Derive the key set once from a sentinel call, then zero-fill.
            if not hasattr(build_nlp_features, "_zero_ling_keys"):
                _sentinel = extract_linguistic_features("word", "word", "word")
                _sentinel_shift = compute_tone_shift({}, None)
                build_nlp_features._zero_ling_keys  = list(_sentinel.keys())
                build_nlp_features._zero_shift_keys = list(_sentinel_shift.keys())
            record.update({k: 0.0 for k in build_nlp_features._zero_ling_keys})
            record.update({k: 0.0 for k in build_nlp_features._zero_shift_keys})
            prior_features[ticker] = None
            embed = np.zeros(768)

        embeddings.append(embed)
        records.append(record)

        if (i + 1) % 100 == 0:
            logger.info(f"  NLP features: {i+1}/{total} events processed.")

    features_df    = pd.DataFrame(records)
    embeddings_arr = np.array(embeddings)

    # ── PCA compression ────────────────────────────────────────────────────────
    if compressor is None:
        compressor = EmbeddingCompressor()

    if is_train:
        compressed = compressor.fit_transform(embeddings_arr)
    else:
        compressed = compressor.transform(embeddings_arr)

    # Attach PCA columns
    pca_df = pd.DataFrame(
        compressed,
        columns=[f"embed_pca_{j}" for j in range(compressed.shape[1])],
    )
    features_df = pd.concat(
        [features_df.reset_index(drop=True), pca_df],
        axis=1,
    )

    coverage = features_df["has_transcript"].mean() * 100
    logger.info(
        f"NLP features complete: {features_df.shape[1]} features, "
        f"{coverage:.1f}% transcript coverage."
    )

    if save_snapshot:
        path = snapshot_path("nlp_features", PROCESSED_DIR)
        # Exclude raw text — already saved in transcript snapshot
        text_cols   = {"transcript_raw", "prepared_remarks", "qa_section"}
        save_cols   = [c for c in features_df.columns if c not in text_cols]
        features_df[save_cols].to_parquet(path, index=False)
        logger.info(f"NLP features snapshot saved: {path}")

    return features_df, compressor


# ── Loader ─────────────────────────────────────────────────────────────────────

def load_latest_nlp_features() -> pd.DataFrame:
    """
    Loads the most recent NLP features snapshot from data/processed/.
    """
    import glob
    pattern = os.path.join(PROCESSED_DIR, "nlp_features_*.parquet")
    files   = sorted(glob.glob(pattern))

    if not files:
        logger.warning("No NLP features snapshot found.")
        return pd.DataFrame()

    latest = files[-1]
    logger.info(f"Loading NLP features from: {latest}")
    return pd.read_parquet(latest)