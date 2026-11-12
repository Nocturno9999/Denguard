"""Streamlit demo. Run with:  streamlit run app/app.py
Owner: Member 2. Structure only: fill in the TODOs."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st
import joblib
from config import MODEL_DIR

st.set_page_config(page_title="Dengue Screening Aid", layout="centered")
st.title("Dengue Fever Screening Aid")
st.warning("Screening support only. It does not replace a confirmatory test (NS1/PCR) or a doctor.")

# TODO 1: load the final model:  model = joblib.load(MODEL_DIR / "final_model.joblib")
# TODO 2: one input widget per feature (same names and order as the training data), with realistic min/max
# TODO 3: on button click, build a one-row DataFrame, call model.predict_proba, show risk % and a clear
#         "refer for confirmatory testing" message above the chosen threshold
# TODO 4: optional: show which inputs pushed the risk up (feature importance)
