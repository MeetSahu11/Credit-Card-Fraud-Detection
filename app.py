import json, joblib, numpy as np, streamlit as st
from xgboost import XGBClassifier
st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳")
st.title("💳 Credit Card Fraud Detection")
st.caption("By Meet Sahu — learning project, not a real banking system. Best model: XGBoost, F1 0.863, ROC-AUC 0.980.")
try:
    model = XGBClassifier(); model.load_model("fraud_model.json")
    scaler = joblib.load("scaler.pkl"); features = json.load(open("features.json"))
except Exception as e:
    st.warning(f"Model loading failed: {e}"); st.stop()
st.write("Enter transaction values. V1-V28 are hidden bank features from the dataset.")
vals = {}; cols = st.columns(3)
for i, f in enumerate(features):
    vals[f] = cols[i % 3].number_input(f, value=0.0, format="%.4f")
if st.button("Check fraud risk"):
    x = np.array([[vals[f] for f in features]], dtype=float)
    prob = float(model.predict_proba(scaler.transform(x))[0][1])
    if prob >= 0.5: st.error(f"High fraud risk: {prob*100:.1f}%")
    else: st.success(f"Low fraud risk: {prob*100:.1f}%")
