import os
from datetime import datetime

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42

# ── Universe ───────────────────────────────────────────────────────────────────
START_DATE         = "2015-01-01"
END_DATE           = datetime.today().strftime("%Y-%m-%d")
MIN_MARKET_CAP     = 1_000_000_000

# ── Target variable ────────────────────────────────────────────────────────────
FORWARD_DAYS       = 5

# ── Technical indicators ───────────────────────────────────────────────────────
WMA_SHORT          = 12
WMA_LONG           = 45
EMA_TREND          = 200
RSI_PERIOD         = 14
ATR_PERIOD         = 14
MACD_FAST          = 12
MACD_SLOW          = 26
MACD_SIGNAL        = 9
BB_PERIOD          = 20
BB_STD             = 2

# ── NLP ────────────────────────────────────────────────────────────────────────
MAX_TRANSCRIPTS    = 10
FINBERT_MODEL      = "ProsusAI/finbert"
FINBERT_DEVICE     = "mps"
FINBERT_MAX_LEN    = 512
FINBERT_STRIDE     = 256
PCA_COMPONENTS     = 32

# ── Missing data ───────────────────────────────────────────────────────────────
MAX_MISSING_RATIO      = 0.40
MISSING_FLAG_THRESHOLD = 0.05

# ── Loss ───────────────────────────────────────────────────────────────────────
LOSS_ALPHA_WARMUP         = 0.5
LOSS_ALPHA_FINAL          = 0.7
LOSS_ALPHA_WARMUP_EPOCHS  = 10

# ── Evaluation + deployment ────────────────────────────────────────────────────
MIN_IC_THRESHOLD   = 0.05
RETRAIN_CADENCE    = "monthly"

# ── FRED ───────────────────────────────────────────────────────────────────────
FRED_API_KEY       = os.getenv("FRED_API_KEY", "")
FRED_SERIES = {
    "fed_funds_rate" : "FEDFUNDS",
    "yield_2y"       : "DGS2",
    "yield_10y"      : "DGS10",
    "cpi_yoy"        : "CPIAUCSL",
    "unemployment"   : "UNRATE",
}

# ── Sector ETFs ────────────────────────────────────────────────────────────────
SECTOR_ETFS = {
    "Technology"             : "XLK",
    "Financials"             : "XLF",
    "Health Care"            : "XLV",
    "Consumer Discretionary" : "XLY",
    "Consumer Staples"       : "XLP",
    "Energy"                 : "XLE",
    "Industrials"            : "XLI",
    "Materials"              : "XLB",
    "Real Estate"            : "XLRE",
    "Utilities"              : "XLU",
    "Communication Services" : "XLC",
}

# ── Market proxies ─────────────────────────────────────────────────────────────
MARKET_PROXIES = {
    "spy" : "SPY",
    "vix" : "^VIX",
    "tnx" : "^TNX",
}

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR      = os.path.join(BASE_DIR, "data")
RAW_DIR       = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR    = os.path.join(BASE_DIR, "models")
LOG_DIR       = os.path.join(BASE_DIR, "logs")

for _dir in [RAW_DIR, PROCESSED_DIR, MODELS_DIR, LOG_DIR]:
    os.makedirs(_dir, exist_ok=True)