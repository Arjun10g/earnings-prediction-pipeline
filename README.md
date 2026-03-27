# Earnings Prediction Pipeline

A machine learning pipeline that predicts post-earnings stock moves for S&P 500 companies. Given a company's upcoming earnings announcement, it forecasts the 5-day return and classifies the outcome as **Beat**, **In-Line**, or **Miss**.

---

## Overview

Earnings announcements are among the most predictable catalysts in equity markets. This pipeline extracts structured financial features, NLP features from earnings call transcripts, and combines them to train an XGBoost model evaluated under strict walk-forward cross-validation — no future data leakage.

**Final model performance (23 out-of-sample folds):**

| Metric | Value |
|---|---|
| Mean IC (Spearman rank correlation) | 0.077 |
| Classification accuracy (3-class) | 62.4% |
| Hit rate (direction correct) | 56.5% |
| Long/Short Sharpe | 1.03 |

---

## Architecture

```
pipeline.py          ← master data orchestrator (7 steps)
├── src/extractors/
│   ├── universe.py          S&P 500 ticker universe
│   ├── earnings.py          EPS actuals, estimates, surprise %
│   ├── price_features.py    OHLCV + technicals (MACD, Bollinger, 52w high/low)
│   ├── fundamentals.py      Free cash flow, revenue, margins
│   ├── transcripts.py       Earnings call transcripts (management + Q&A)
│   └── nlp_features.py      FinBERT embeddings → PCA (115 features)
│
models/
├── dataset.py         Walk-forward CV splits, feature definitions
├── xgb_baseline.py    Walk-forward XGBoost evaluation
├── xgb_tuner.py       Optuna hyperparameter search (TPE + ASHA pruning)
├── xgb_final.py       Train final model on last fold, save to disk
├── architecture.py    Transformer-based EarningsModel (experimental)
├── tuner.py           Optuna tuner for transformer model
└── evaluate.py        IC, hit rate, long/short return metrics

app.py               ← Streamlit prediction app
```

---

## Setup

**Requirements:** Python 3.11, macOS (MPS) or Linux (CUDA/CPU)

```bash
git clone <repo-url>
cd pipeline

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
FRED_API_KEY=your_fred_api_key        # macroeconomic data (VIX etc.)
```

---

## Running the Pipeline

### 1. Build the dataset

```bash
# Full pipeline (~2-4 hours, fetches transcripts + runs FinBERT)
python pipeline.py

# Fast mode — skip FinBERT NLP (minutes)
python pipeline.py --no-finbert

# Test mode — 5 tickers only
python pipeline.py --test

# Force rebuild all data
python pipeline.py --rebuild
```

Output: `data/processed/master_YYYYMMDD_HHMMSS.parquet` (~8,000+ rows, ~309 features)

### 2. Evaluate XGBoost baseline

```bash
python -m models.xgb_baseline
```

Runs walk-forward evaluation across all folds, logs IC/accuracy/hit rate per fold, saves results to `models/xgb_walk_forward_results.csv`.

### 3. Tune XGBoost hyperparameters

```bash
python -m models.xgb_tuner --trials 50
```

Uses Optuna TPE sampler + ASHA pruning. Saves best params to `models/xgb_best_params.json`. Resumes automatically if interrupted (SQLite-backed study at `models/xgb_optuna_study.db`).

### 4. Train final model

```bash
python -m models.xgb_final
```

Trains on the last walk-forward fold's training split (7,884 rows) using tuned params. Saves:
- `models/xgb_final_regressor.pkl`
- `models/xgb_final_classifier.pkl`
- `models/xgb_val_data.parquet` (predictions on held-out fold)

### 5. Launch prediction app

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. Select any ticker from the most recent quarter to see beat/in-line/miss probabilities, predicted return, and actual outcome.

---

## Features

**Structured (194 features)**
- Price technicals: MACD crossover, Bollinger Bands, 52-week high/low, distance from highs, EMA signals
- Market conditions: VIX level, sector ETF returns (20-day)
- Fundamentals: free cash flow, revenue, margins, growth rates
- Earnings history: prior quarter surprise, estimate revision trend

**NLP (115 features)**
- FinBERT embeddings of earnings call transcripts compressed via PCA
- Transcript linguistics: Q&A sentiment ratio, sentence length variance, type-token ratio, management accountability density, constraining language density, pronoun usage

**Leakage prevention:** `eps_surprise_pct`, `eps_actual`, `eps_estimate` are excluded from model features — these directly define the classification label and using them would be cheating.

---

## Model Details

### XGBoost (production model)

Two models trained per fold:
- **Regressor** (`XGBRegressor`): predicts 5-day forward return (`target_return`)
- **Classifier** (`XGBClassifier`, 3-class softmax): predicts Beat / In-Line / Miss based on EPS surprise %

Best hyperparameters found via Optuna:
```
n_estimators     = 750
learning_rate    = 0.0107
max_depth        = 10
subsample        = 0.95
colsample_bytree = 0.50
min_child_weight = 4
gamma            = 0.917
reg_alpha        = 0.003
reg_lambda       = 0.042
```

### Transformer (experimental)

`EarningsModel` (~1.6M params): dual-branch transformer over structured + NLP inputs with cross-attention fusion. Hyperparameter tuning via Optuna requires ~2.5 hours per trial — not practical at scale. Kept for future work.

---

## Walk-Forward Cross-Validation

Each fold represents one earnings quarter. Training uses all data up to quarter Q; validation uses quarter Q+1. This ensures no future information leaks into training.

```
Fold 15:  Train Q1 2016 – Q4 2018  →  Val Q1 2019
Fold 16:  Train Q1 2016 – Q1 2019  →  Val Q2 2019
...
Fold 37:  Train Q1 2016 – Q3 2025  →  Val Q4 2025
```

Folds 1–14 are skipped (fewer than 200 training samples — too few to train meaningfully).

---

## Project Structure

```
pipeline/
├── app.py                    Streamlit prediction UI
├── pipeline.py               Master data pipeline
├── requirements.txt
├── configs/
│   ├── config.py             Paths, seeds, global settings
│   ├── hparams.py            CV settings, tuning search space
│   └── model_config.py       Transformer model defaults
├── src/
│   ├── extractors/           One module per data source
│   └── utils/logger.py       Structured logging
├── models/                   Training, tuning, evaluation, saved artifacts
├── data/
│   ├── raw/                  Per-step parquet extracts
│   └── processed/            Master feature parquet
├── logs/                     Run logs
└── tests/                    Stress tests per module
```

---

## Limitations & Future Work

- **Dataset size:** ~8,200 rows across 10 years limits generalization
- **Hit rate:** 56.5% is only modestly above 50% random baseline
- **Regime blindness:** single global model doesn't distinguish pre/post-COVID regimes
- **No whisper numbers:** analyst consensus doesn't capture buy-side expectations

Potential improvements:
- Add analyst estimate revision momentum (weeks before earnings)
- Add options implied volatility (IV crush signal)
- Sector-specific models
- Extend history or add international markets
