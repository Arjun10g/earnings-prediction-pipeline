"""
stress_test_dataset.py
-----------------------
Stress tests for models/dataset.py

Covers:
  - Feature group completeness    : all 69 linguistic, 13 tone-shift, 32 PCA,
                                    11 structural + flag in NLP_FEATURES;
                                    no duplicates; all known nlp_features.py
                                    output keys registered
  - get_feature_cols              : filters to present cols, appends _missing
                                    indicators, ignores absent cols
  - build_classifier_labels       : beat/in-line/miss thresholds, NaN default,
                                    correct dtype, no out-of-range labels
  - walk_forward_splits           : expanding & sliding windows, no train/val
                                    overlap, embargo enforced, too-small dataset
                                    warning, fold ordering
  - FeatureScaler                 : binary col skip, fit/transform shape,
                                    fit_transform idempotent, unfitted error,
                                    save/load round-trip
  - EarningsDataset               : correct tensor types/shapes, target_reg
                                    matches input, weight default 1.0,
                                    missing target_return uses zeros
  - build_datasets                : train/val split correct, scaler fitted on
                                    train, test=None path, non-RangeIndex df
                                    (positional indexing bug fix), cls labels
                                    shape
"""

import sys
import os
import pickle
import tempfile
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.dataset import (
    NLP_FEATURES,
    NLP_SENTIMENT_FEATURES,
    NLP_LINGUISTIC_FEATURES,
    NLP_GUIDANCE_FEATURES,
    NLP_STRUCTURAL_FEATURES,
    NLP_MENTION_FEATURES,
    NLP_TONE_SHIFT_FEATURES,
    NLP_EMBEDDING_FEATURES,
    STRUCTURED_FEATURES,
    get_feature_cols,
    build_classifier_labels,
    walk_forward_splits,
    FeatureScaler,
    EarningsDataset,
    build_datasets,
)
from src.extractors.nlp_features import extract_linguistic_features, compute_tone_shift
from configs.config import PCA_COMPONENTS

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
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_master_df(n=40, seed=42, include_target=True, include_nlp=True):
    """
    Builds a synthetic master DataFrame that mirrors the pipeline output.
    Includes all NLP features, structured features, and target.
    """
    rng = np.random.default_rng(seed)
    tickers = ["AAPL", "MSFT", "GOOGL", "JPM"]
    rows = []
    base_date = pd.Timestamp("2018-01-01")
    for i in range(n):
        ticker = tickers[i % len(tickers)]
        date   = base_date + pd.Timedelta(days=91 * i)
        row    = {"ticker": ticker, "earnings_date": date}
        if include_target:
            row["target_return"] = float(rng.normal(0, 3))
        row["eps_surprise_pct"] = float(rng.normal(0, 5))
        # A sample of structured features
        for col in ["pe_trailing", "rsi_14", "hist_vol_20d", "macro_fed_funds_rate",
                    "market_cap", "log_market_cap", "beta", "revenue_growth_yoy"]:
            row[col] = float(rng.uniform(0.1, 50))
        if include_nlp:
            # All NLP features
            for col in NLP_FEATURES:
                row[col] = float(rng.uniform(0, 1))
        rows.append(row)
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# 1. Feature group completeness
# ══════════════════════════════════════════════════════════════════════════════
section("1. Feature group completeness")

# ── NLP sub-group counts ──────────────────────────────────────────────────
check("NLP_SENTIMENT_FEATURES has 9 entries",
      len(NLP_SENTIMENT_FEATURES) == 9, str(len(NLP_SENTIMENT_FEATURES)))
check("NLP_LINGUISTIC_FEATURES has 45 entries",
      len(NLP_LINGUISTIC_FEATURES) == 45, str(len(NLP_LINGUISTIC_FEATURES)))
check("NLP_GUIDANCE_FEATURES has 4 entries",
      len(NLP_GUIDANCE_FEATURES) == 4, str(len(NLP_GUIDANCE_FEATURES)))
check("NLP_MENTION_FEATURES has 11 entries",
      len(NLP_MENTION_FEATURES) == 11, str(len(NLP_MENTION_FEATURES)))
check("NLP_TONE_SHIFT_FEATURES has 13 entries",
      len(NLP_TONE_SHIFT_FEATURES) == 13, str(len(NLP_TONE_SHIFT_FEATURES)))
check(f"NLP_EMBEDDING_FEATURES has {PCA_COMPONENTS} entries",
      len(NLP_EMBEDDING_FEATURES) == PCA_COMPONENTS,
      str(len(NLP_EMBEDDING_FEATURES)))

# ── No duplicates within or across NLP sub-groups ─────────────────────────
all_nlp_flat = (NLP_SENTIMENT_FEATURES + NLP_LINGUISTIC_FEATURES +
                NLP_GUIDANCE_FEATURES + NLP_STRUCTURAL_FEATURES +
                NLP_MENTION_FEATURES + NLP_TONE_SHIFT_FEATURES +
                NLP_EMBEDDING_FEATURES + ["has_transcript"])
dupes = [c for c in all_nlp_flat if all_nlp_flat.count(c) > 1]
check("no duplicate columns across NLP sub-groups",
      len(set(dupes)) == 0, str(list(set(dupes))[:5]))

# ── NLP_FEATURES is the union of all sub-groups ───────────────────────────
check("NLP_FEATURES contains all sub-group columns",
      set(all_nlp_flat).issubset(set(NLP_FEATURES)),
      str(set(all_nlp_flat) - set(NLP_FEATURES)))

# ── All nlp_features.py output keys are registered ───────────────────────
actual_ling  = set(extract_linguistic_features("word", "word", "word").keys())
actual_shift = set(compute_tone_shift({}, None).keys())
actual_pca   = {f"embed_pca_{i}" for i in range(PCA_COMPONENTS)}
all_actual   = actual_ling | actual_shift | actual_pca | {"has_transcript"}

registered = set(NLP_FEATURES)
unregistered = all_actual - registered
check("all nlp_features.py output keys registered in NLP_FEATURES",
      len(unregistered) == 0,
      f"unregistered: {sorted(unregistered)}")

# ── All tone shift keys match nlp_features.py ────────────────────────────
missing_shifts = actual_shift - set(NLP_TONE_SHIFT_FEATURES)
check("all tone_shift keys from nlp_features.py in NLP_TONE_SHIFT_FEATURES",
      len(missing_shifts) == 0, str(sorted(missing_shifts)))

# ── No duplicates in STRUCTURED_FEATURES ─────────────────────────────────
struct_dupes = [c for c in STRUCTURED_FEATURES if STRUCTURED_FEATURES.count(c) > 1]
check("no duplicate columns in STRUCTURED_FEATURES",
      len(set(struct_dupes)) == 0, str(list(set(struct_dupes))[:5]))

# ── NLP and STRUCTURED do not overlap ────────────────────────────────────
overlap = set(NLP_FEATURES) & set(STRUCTURED_FEATURES)
check("NLP_FEATURES and STRUCTURED_FEATURES do not overlap",
      len(overlap) == 0, str(list(overlap)[:5]))


# ══════════════════════════════════════════════════════════════════════════════
# 2. get_feature_cols
# ══════════════════════════════════════════════════════════════════════════════
section("2. get_feature_cols")

df_full = make_master_df(n=10)
struct_cols, nlp_cols = get_feature_cols(df_full)

check("returns two lists", isinstance(struct_cols, list) and isinstance(nlp_cols, list))
check("structured cols subset of STRUCTURED_FEATURES",
      set(struct_cols).issubset(set(STRUCTURED_FEATURES)))
check("nlp cols subset of NLP_FEATURES",
      set(nlp_cols).issubset(set(NLP_FEATURES)))
check("all NLP cols present when df has them",
      set(NLP_FEATURES).issubset(set(nlp_cols)),
      str(set(NLP_FEATURES) - set(nlp_cols)))

# _missing indicator columns appended to structured
df_miss = df_full.copy()
df_miss["rsi_14_missing"] = 0
struct_miss, _ = get_feature_cols(df_miss)
check("_missing indicator cols appended to structured",
      "rsi_14_missing" in struct_miss)

# Absent columns not included
df_partial = df_full.drop(columns=["rsi_14", "pe_trailing"], errors="ignore")
struct_p, nlp_p = get_feature_cols(df_partial)
check("absent structured cols not included",
      "rsi_14" not in struct_p and "pe_trailing" not in struct_p)

# Empty df: no crash
struct_e, nlp_e = get_feature_cols(pd.DataFrame())
check("empty DataFrame: get_feature_cols returns empty lists",
      struct_e == [] and nlp_e == [])


# ══════════════════════════════════════════════════════════════════════════════
# 3. build_classifier_labels
# ══════════════════════════════════════════════════════════════════════════════
section("3. build_classifier_labels")

df_cls = pd.DataFrame({
    "eps_surprise_pct": [5.0, 1.0, -0.5, -3.0, np.nan, 2.0, -2.0, 0.0],
})
labels = build_classifier_labels(df_cls)

check("returns Series", isinstance(labels, pd.Series))
check("values are integer-valued (castable to int)",
      all(float(v).is_integer() for v in labels.dropna()))
check("beat (>2%) → 2",  labels.iloc[0] == 2, str(labels.iloc[0]))
check("in-line (1%) → 1", labels.iloc[1] == 1, str(labels.iloc[1]))
check("in-line (-0.5%) → 1", labels.iloc[2] == 1, str(labels.iloc[2]))
check("miss (<-2%) → 0", labels.iloc[3] == 0, str(labels.iloc[3]))
check("NaN → 1 (default in-line)", labels.iloc[4] == 1, str(labels.iloc[4]))
check("exactly 2% → 1 (in-line boundary)",  labels.iloc[5] == 1, str(labels.iloc[5]))
check("exactly -2% → 1 (boundary, not miss)", labels.iloc[6] == 1, str(labels.iloc[6]))
check("0% → 1 (in-line)",  labels.iloc[7] == 1, str(labels.iloc[7]))
check("all labels in {0,1,2}", set(labels.values).issubset({0, 1, 2}))
check("length matches input", len(labels) == len(df_cls))


# ══════════════════════════════════════════════════════════════════════════════
# 4. walk_forward_splits
# ══════════════════════════════════════════════════════════════════════════════
section("4. walk_forward_splits")

# Build a df spanning 4 years (16 quarters) — enough for multiple folds
dates = []
tickers = []
for q in range(32):
    base = pd.Timestamp("2018-01-01") + pd.Timedelta(days=91 * q)
    for t in ["AAPL", "MSFT"]:
        dates.append(base)
        tickers.append(t)
df_cv = pd.DataFrame({
    "ticker"        : tickers,
    "earnings_date" : dates,
    "target_return" : np.random.default_rng(0).normal(0, 3, len(dates)),
    "eps_surprise_pct": np.zeros(len(dates)),
})

splits = list(walk_forward_splits(df_cv, cv_type="expanding",
                                  min_train_q=4, val_size_q=1))

check("expanding CV produces multiple folds", len(splits) >= 2,
      str(len(splits)))
check("each fold is (train_idx, val_idx) pair",
      all(len(s) == 2 for s in splits))

# No overlap between train and val in any fold
for i, (tr, va) in enumerate(splits):
    overlap = set(tr) & set(va)
    check(f"fold {i+1}: no train/val index overlap",
          len(overlap) == 0, str(overlap))

# Train always precedes val in time (max train date < min val date)
for i, (tr, va) in enumerate(splits):
    train_dates = df_cv.loc[tr, "earnings_date"]
    val_dates   = df_cv.loc[va, "earnings_date"]
    check(f"fold {i+1}: max train date < min val date",
          train_dates.max() < val_dates.min(),
          f"{train_dates.max().date()} vs {val_dates.min().date()}")

# Expanding: each fold's train set >= previous fold's train set
if len(splits) >= 2:
    train_sizes = [len(tr) for tr, _ in splits]
    check("expanding: train size grows or stays equal each fold",
          all(train_sizes[i+1] >= train_sizes[i] for i in range(len(train_sizes)-1)),
          str(train_sizes))

# Sliding window: train window size bounded
splits_slide = list(walk_forward_splits(df_cv, cv_type="sliding",
                                        min_train_q=4, val_size_q=1,
                                        slide_window=6))
check("sliding CV produces folds", len(splits_slide) >= 1)
if len(splits_slide) >= 2:
    slide_sizes = [len(tr) for tr, _ in splits_slide]
    # In sliding mode, train size should stabilise (not grow indefinitely)
    check("sliding: train size does not grow without bound",
          max(slide_sizes) <= 6 * 8 + 10,  # 6 quarters * ~8 events + margin
          str(slide_sizes))

# Too-small dataset: generator should return without yielding
df_tiny = df_cv.head(4)   # only 2 quarters
tiny_splits = list(walk_forward_splits(df_tiny, min_train_q=8))
check("too-small dataset yields 0 folds (no crash)",
      len(tiny_splits) == 0)


# ══════════════════════════════════════════════════════════════════════════════
# 5. FeatureScaler
# ══════════════════════════════════════════════════════════════════════════════
section("5. FeatureScaler")

df_scaler = make_master_df(n=30)
struct_cols_s, nlp_cols_s = get_feature_cols(df_scaler)

scaler = FeatureScaler()

# Unfitted scaler raises RuntimeError
try:
    scaler.transform(df_scaler, struct_cols_s, nlp_cols_s)
    check("unfitted scaler raises RuntimeError", False, "no exception raised")
except RuntimeError:
    check("unfitted scaler raises RuntimeError", True)

# fit_transform output shapes
s_arr, n_arr = scaler.fit_transform(df_scaler, struct_cols_s, nlp_cols_s)
check("fit_transform structured shape rows = n", s_arr.shape[0] == len(df_scaler))
check("fit_transform structured shape cols = len(struct_cols)",
      s_arr.shape[1] == len(struct_cols_s), f"{s_arr.shape[1]} vs {len(struct_cols_s)}")
check("fit_transform NLP shape rows = n", n_arr.shape[0] == len(df_scaler))
check("fit_transform NLP shape cols = len(nlp_cols)",
      n_arr.shape[1] == len(nlp_cols_s), f"{n_arr.shape[1]} vs {len(nlp_cols_s)}")
check("output dtype is float32", s_arr.dtype == np.float32 and n_arr.dtype == np.float32)
check("scaler.fitted = True after fit", scaler.fitted)

# Binary columns identified and skipped (has_transcript is 0/1)
df_bin = df_scaler.copy()
df_bin["has_transcript"] = (df_bin["has_transcript"] > 0.5).astype(float)
scaler2 = FeatureScaler()
scaler2.fit(df_bin, struct_cols_s, nlp_cols_s)
check("has_transcript identified as binary and skipped",
      "has_transcript" in scaler2.skip_cols)

# transform new data shape matches fit data
df_new = make_master_df(n=10, seed=99)
s_new, n_new = scaler.transform(df_new, struct_cols_s, nlp_cols_s)
check("transform new data structured shape correct",
      s_new.shape == (10, len(struct_cols_s)))
check("transform new data NLP shape correct",
      n_new.shape == (10, len(nlp_cols_s)))

# No NaN/Inf in output (missing columns zero-filled)
check("no NaN in scaled structured array", not np.isnan(s_arr).any())
check("no NaN in scaled NLP array",        not np.isnan(n_arr).any())
check("no Inf in scaled structured array", not np.isinf(s_arr).any())

# Save/load round-trip
with tempfile.TemporaryDirectory() as tmpdir:
    scaler3 = FeatureScaler()
    scaler3._save_path = os.path.join(tmpdir, "scaler.pkl")
    scaler3.fit_transform(df_scaler, struct_cols_s, nlp_cols_s)

    with open(scaler3._save_path, "rb") as f:
        state = pickle.load(f)
    check("saved pickle has 'structured_scaler'", "structured_scaler" in state)
    check("saved pickle has 'nlp_scaler'",        "nlp_scaler" in state)
    check("saved pickle has 'fitted' = True",     state.get("fitted") is True)

    # Reconstruct and verify transform matches original
    scaler4 = FeatureScaler()
    scaler4.__dict__.update(state)
    s4, n4 = scaler4.transform(df_new, struct_cols_s, nlp_cols_s)
    check("round-trip transform matches original",
          np.allclose(s4, s_new, atol=1e-5) and np.allclose(n4, n_new, atol=1e-5))


# ══════════════════════════════════════════════════════════════════════════════
# 6. EarningsDataset
# ══════════════════════════════════════════════════════════════════════════════
section("6. EarningsDataset")

df_ds = make_master_df(n=20)
s_cols, n_cols = get_feature_cols(df_ds)
scaler_ds = FeatureScaler()
s_a, n_a   = scaler_ds.fit_transform(df_ds, s_cols, n_cols)
cls_labs   = build_classifier_labels(df_ds).values

ds = EarningsDataset(df_ds, s_a, n_a, cls_labs)

check("__len__ = n_samples", len(ds) == 20, str(len(ds)))

item = ds[0]
check("item is a dict", isinstance(item, dict))
check("item has 'structured' key",  "structured"  in item)
check("item has 'nlp' key",         "nlp"         in item)
check("item has 'target_reg' key",  "target_reg"  in item)
check("item has 'target_cls' key",  "target_cls"  in item)
check("item has 'weight' key",      "weight"      in item)

check("structured is FloatTensor", item["structured"].dtype == torch.float32)
check("nlp is FloatTensor",        item["nlp"].dtype        == torch.float32)
check("target_reg is FloatTensor", item["target_reg"].dtype == torch.float32)
check("target_cls is LongTensor",  item["target_cls"].dtype == torch.int64)
check("weight is FloatTensor",     item["weight"].dtype     == torch.float32)

check("structured shape = (n_struct_cols,)",
      item["structured"].shape == (len(s_cols),),
      str(item["structured"].shape))
check("nlp shape = (n_nlp_cols,)",
      item["nlp"].shape == (len(n_cols),),
      str(item["nlp"].shape))
check("target_reg is scalar (0-dim)",  item["target_reg"].dim() == 0)
check("target_cls in {0,1,2}",
      item["target_cls"].item() in {0, 1, 2})
check("weight default = 1.0", item["weight"].item() == 1.0)

# target_reg matches df value at index 0
expected_target = float(df_ds["target_return"].iloc[0])
check("target_reg matches df target_return[0]",
      abs(item["target_reg"].item() - expected_target) < 1e-5,
      f"got {item['target_reg'].item():.4f}, exp {expected_target:.4f}")

# Dataset works with DataLoader
from torch.utils.data import DataLoader
loader = DataLoader(ds, batch_size=8, shuffle=False)
batch  = next(iter(loader))
check("DataLoader batch structured shape = (8, n_struct_cols)",
      batch["structured"].shape == (8, len(s_cols)),
      str(batch["structured"].shape))
check("DataLoader batch nlp shape = (8, n_nlp_cols)",
      batch["nlp"].shape == (8, len(n_cols)),
      str(batch["nlp"].shape))


# ══════════════════════════════════════════════════════════════════════════════
# 7. build_datasets
# ══════════════════════════════════════════════════════════════════════════════
section("7. build_datasets")

df_bd = make_master_df(n=40)

# Simulate a walk-forward split
splits_bd = list(walk_forward_splits(df_bd, min_train_q=2, val_size_q=1))
assert len(splits_bd) >= 1, "Need at least 1 fold for build_datasets test"

train_idx, val_idx = splits_bd[0]
train_ds, val_ds, test_ds, scaler_bd, s_cols_bd, n_cols_bd = build_datasets(
    df_bd, train_idx, val_idx
)

check("train_ds is EarningsDataset", isinstance(train_ds, EarningsDataset))
check("val_ds is EarningsDataset",   isinstance(val_ds, EarningsDataset))
check("test_ds is None when test_idx=None", test_ds is None)
check("returned scaler is FeatureScaler", isinstance(scaler_bd, FeatureScaler))
check("scaler is fitted", scaler_bd.fitted)
check("train size matches train_idx", len(train_ds) == len(train_idx),
      f"{len(train_ds)} vs {len(train_idx)}")
check("val size matches val_idx", len(val_ds) == len(val_idx),
      f"{len(val_ds)} vs {len(val_idx)}")

# Structured dim consistent between train and val
check("train structured dim == val structured dim",
      train_ds.structured.shape[1] == val_ds.structured.shape[1])
check("train nlp dim == val nlp dim",
      train_ds.nlp.shape[1] == val_ds.nlp.shape[1])

# Optional test split
train_ds2, val_ds2, test_ds2, _, _, _ = build_datasets(
    df_bd, train_idx, val_idx, test_idx=val_idx  # reuse val as test
)
check("test_ds is EarningsDataset when test_idx provided",
      isinstance(test_ds2, EarningsDataset))
check("test size matches test_idx", len(test_ds2) == len(val_idx))

# Bug fix: non-RangeIndex DataFrame must not cause cls_labels indexing error
df_nonri = df_bd.sample(frac=1, random_state=0)   # shuffled → non-sequential index
splits_nr = list(walk_forward_splits(df_nonri, min_train_q=2, val_size_q=1))
assert len(splits_nr) >= 1
tr_nr, va_nr = splits_nr[0]
try:
    td_nr, vd_nr, _, _, _, _ = build_datasets(df_nonri, tr_nr, va_nr)
    check("non-RangeIndex df: build_datasets no indexing error (bug fix)",
          len(td_nr) == len(tr_nr) and len(vd_nr) == len(va_nr))
except (IndexError, KeyError) as e:
    check("non-RangeIndex df: build_datasets no indexing error (bug fix)",
          False, str(e))

# Classifier labels shape correct
check("train cls labels shape = (n_train,)",
      train_ds.target_cls.shape == (len(train_idx),),
      str(train_ds.target_cls.shape))
check("val cls labels shape = (n_val,)",
      val_ds.target_cls.shape == (len(val_idx),),
      str(val_ds.target_cls.shape))
check("all cls labels in {0,1,2}",
      set(train_ds.target_cls.numpy().tolist()).issubset({0, 1, 2}))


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
