"""
app.py
------
Streamlit prediction app for the XGBoost earnings model.

Shows beat/inline/miss probabilities and predicted return
for any ticker in the most recent validation fold.

Run:
  streamlit run app.py
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODELS_DIR        = os.path.join(os.path.dirname(__file__), "models")
REGRESSOR_PATH    = os.path.join(MODELS_DIR, "xgb_final_regressor.pkl")
CLASSIFIER_PATH   = os.path.join(MODELS_DIR, "xgb_final_classifier.pkl")
FEATURE_COLS_PATH = os.path.join(MODELS_DIR, "xgb_feature_cols.json")
VAL_DATA_PATH     = os.path.join(MODELS_DIR, "xgb_val_data.parquet")

LEAKY_FEATURES = ["eps_surprise_pct", "eps_actual", "eps_estimate"]
CLASS_NAMES    = {0: "Miss", 1: "In-Line", 2: "Beat"}
CLASS_COLORS   = {0: "#e74c3c", 1: "#f39c12", 2: "#2ecc71"}


# ── Load models (cached) ───────────────────────────────────────────────────────

@st.cache_resource
def load_models():
    reg          = joblib.load(REGRESSOR_PATH)
    cls          = joblib.load(CLASSIFIER_PATH)
    with open(FEATURE_COLS_PATH) as f:
        feature_cols = json.load(f)
    return reg, cls, feature_cols


@st.cache_data
def load_val_data():
    return pd.read_parquet(VAL_DATA_PATH)


# ── Check models exist ─────────────────────────────────────────────────────────

def models_ready() -> bool:
    return all(os.path.exists(p) for p in [
        REGRESSOR_PATH, CLASSIFIER_PATH, FEATURE_COLS_PATH, VAL_DATA_PATH
    ])


# ── Page layout ────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Earnings Predictor", page_icon="📈", layout="centered")
st.title("📈 Earnings Prediction")
st.caption("XGBoost model — beat / in-line / miss classifier + return forecast")

if not models_ready():
    st.error(
        "Models not found. Run this first:\n\n"
        "```bash\npython -m models.xgb_final\n```"
    )
    st.stop()

reg, cls, feature_cols = load_models()
val_df = load_val_data()

# ── Ticker selector ────────────────────────────────────────────────────────────

tickers = sorted(val_df["ticker"].dropna().unique())
selected = st.selectbox("Select ticker", tickers)

row = val_df[val_df["ticker"] == selected].iloc[-1]  # most recent event

# ── Run prediction ─────────────────────────────────────────────────────────────

X = row[feature_cols].fillna(0).values.reshape(1, -1)
pred_return = float(reg.predict(X)[0])
probs       = cls.predict_proba(X)[0]
pred_class  = int(np.argmax(probs))

# ── Display ────────────────────────────────────────────────────────────────────

earnings_date = row.get("earnings_date", "N/A")
sector        = row.get("sector", "N/A")
st.markdown(f"**Earnings date:** {earnings_date} &nbsp;|&nbsp; **Sector:** {sector}")
st.divider()

# Predicted outcome badge
col1, col2, col3 = st.columns(3)
with col2:
    color = CLASS_COLORS[pred_class]
    st.markdown(
        f"<div style='text-align:center; padding:16px; border-radius:10px; "
        f"background:{color}22; border:2px solid {color};'>"
        f"<span style='font-size:2rem;'>{'📉' if pred_class==0 else '➡️' if pred_class==1 else '📈'}</span><br>"
        f"<span style='font-size:1.4rem; font-weight:bold; color:{color};'>{CLASS_NAMES[pred_class]}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

st.markdown("")

# Predicted return
ret_color = "#2ecc71" if pred_return >= 0 else "#e74c3c"
st.markdown(
    f"<h3 style='text-align:center; color:{ret_color};'>"
    f"Predicted 5-day return: {pred_return:+.2f}%</h3>",
    unsafe_allow_html=True,
)

st.divider()

# Probability bars
st.subheader("Outcome probabilities")
prob_df = pd.DataFrame({
    "Outcome"    : [CLASS_NAMES[i] for i in range(3)],
    "Probability": probs,
})
st.bar_chart(prob_df.set_index("Outcome"), color="#4e9af1")

col_m, col_il, col_b = st.columns(3)
col_m.metric("Miss",    f"{probs[0]:.1%}")
col_il.metric("In-Line", f"{probs[1]:.1%}")
col_b.metric("Beat",    f"{probs[2]:.1%}")

st.divider()

# Actual outcome (since this is historical data)
actual_class  = int(row["actual_class"])
actual_return = float(row["target_return"])
actual_color  = CLASS_COLORS[actual_class]

st.subheader("Actual outcome (historical)")
c1, c2 = st.columns(2)
c1.markdown(
    f"<div style='padding:12px; border-radius:8px; background:{actual_color}22; "
    f"border:1px solid {actual_color}; text-align:center;'>"
    f"<b style='color:{actual_color};'>{CLASS_NAMES[actual_class]}</b></div>",
    unsafe_allow_html=True,
)
ret_col = "#2ecc71" if actual_return >= 0 else "#e74c3c"
c2.markdown(
    f"<div style='padding:12px; border-radius:8px; text-align:center;'>"
    f"5-day return: <b style='color:{ret_col};'>{actual_return:+.2f}%</b></div>",
    unsafe_allow_html=True,
)

correct = pred_class == actual_class
st.success("Correct prediction" if correct else "Incorrect prediction")

st.divider()

# Top features for this prediction
st.subheader("Top 15 features driving this prediction")
fi = pd.DataFrame({
    "Feature"   : feature_cols,
    "Importance": reg.feature_importances_,
}).sort_values("Importance", ascending=False).head(15)
fi["Value"] = [float(row[f]) if f in row.index else 0.0 for f in fi["Feature"]]
fi = fi.reset_index(drop=True)
st.dataframe(fi, use_container_width=True, hide_index=True)
