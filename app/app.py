"""Dengue Fever Hematology Screening Aid (Streamlit).
Run with: streamlit run app/app.py
Owner: Member 2 (Tarek Ben Slimen).
"""
from datetime import datetime
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline

from config import MODEL_DIR, SEED
from preprocess import build_preprocessor, clean, load_data, split_data

FEATURE_ORDER = [
    "Gender",
    "Age",
    "Hemoglobin(g/dl)",
    "Neutrophils(%)",
    "Lymphocytes(%)",
    "Monocytes(%)",
    "Eosinophils(%)",
    "RBC",
    "HCT(%)",
    "MCV(fl)",
    "MCH(pg)",
    "MCHC(g/dl)",
    "RDW-CV(%)",
    "Total Platelet Count(/cumm)",
    "MPV(fl)",
    "PDW(%)",
    "PCT(%)",
    "Total WBC count(/cumm)",
]

PRESETS = {
    "Custom Patient Entry": {
        "Gender": "Male",
        "Age": 30,
        "Hemoglobin(g/dl)": 14.6,
        "Neutrophils(%)": 45,
        "Lymphocytes(%)": 44,
        "Monocytes(%)": 3,
        "Eosinophils(%)": 3,
        "RBC": 5,
        "HCT(%)": 45.5,
        "MCV(fl)": 89.7,
        "MCH(pg)": 30.0,
        "MCHC(g/dl)": 32.0,
        "RDW-CV(%)": 13.8,
        "Total Platelet Count(/cumm)": 167000,
        "MPV(fl)": 9.6,
        "PDW(%)": 15.3,
        "PCT(%)": 0.14,
        "Total WBC count(/cumm)": 5400,
    },
    "Case A — High Risk (Low Platelets & WBC)": {
        "Gender": "Male",
        "Age": 21,
        "Hemoglobin(g/dl)": 15.0,
        "Neutrophils(%)": 48,
        "Lymphocytes(%)": 47,
        "Monocytes(%)": 3,
        "Eosinophils(%)": 2,
        "RBC": 5,
        "HCT(%)": 48.0,
        "MCV(fl)": 96.0,
        "MCH(pg)": 29.6,
        "MCHC(g/dl)": 30.8,
        "RDW-CV(%)": 11.6,
        "Total Platelet Count(/cumm)": 96000,
        "MPV(fl)": 10.7,
        "PDW(%)": 15.8,
        "PCT(%)": 0.12,
        "Total WBC count(/cumm)": 4500,
    },
    "Case B — Low Risk (Healthy CBC)": {
        "Gender": "Female",
        "Age": 16,
        "Hemoglobin(g/dl)": 13.38,
        "Neutrophils(%)": 33,
        "Lymphocytes(%)": 48,
        "Monocytes(%)": 3,
        "Eosinophils(%)": 2,
        "RBC": 5,
        "HCT(%)": 44.23,
        "MCV(fl)": 89.0,
        "MCH(pg)": 30.19,
        "MCHC(g/dl)": 31.35,
        "RDW-CV(%)": 15.12,
        "Total Platelet Count(/cumm)": 276000,
        "MPV(fl)": 11.0,
        "PDW(%)": 14.0,
        "PCT(%)": 0.2,
        "Total WBC count(/cumm)": 7000,
    },
}

# Unified Blue -> Teal -> Mint/Emerald Color System
APP_CSS = """
<style>
.stApp {
    background: linear-gradient(160deg, #EAF4FB 0%, #F4FAFC 50%, #EAF8F4 100%);
    color: #0B2545;
}
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
    max-width: 1120px;
}
/* Force crisp dark navy text on ALL inputs, numbers, dropdowns, and labels */
label, .stMarkdown p, .stSelectbox label, .stNumberInput label, .stSlider label,
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary span {
    color: #0B2545 !important;
    font-weight: 600 !important;
}
[data-testid="stNumberInput"] div[data-baseweb="input"],
[data-testid="stNumberInput"] input,
div[data-baseweb="input"],
div[data-baseweb="input"] input,
div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #0B2545 !important;
    -webkit-text-fill-color: #0B2545 !important;
    border-color: #B8D8EE !important;
}
[data-testid="stNumberInput"] button {
    background-color: #EFF7FC !important;
    color: #0B4F7A !important;
    border-color: #B8D8EE !important;
}
[data-testid="stNumberInput"] button svg {
    fill: #0B4F7A !important;
}
div[data-baseweb="select"] span,
div[data-baseweb="select"] div {
    color: #0B2545 !important;
    -webkit-text-fill-color: #0B2545 !important;
}
/* Hero Header */
.hero-banner {
    background: linear-gradient(120deg, #0B3B60 0%, #0D6E9E 55%, #0F9D8A 100%);
    border-radius: 16px;
    padding: 18px 24px;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 8px 24px rgba(11, 59, 96, 0.16);
    margin-bottom: 14px;
}
.hero-left {
    display: flex;
    align-items: center;
    gap: 16px;
}
.hero-title {
    font-size: 1.5rem;
    font-weight: 700;
    color: #FFFFFF;
    margin: 0;
}
.hero-sub {
    font-size: 0.88rem;
    color: #D6F1FA;
    margin-top: 2px;
}
.hero-pill {
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.35);
    border-radius: 20px;
    padding: 6px 14px;
    font-size: 0.8rem;
    font-weight: 600;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    gap: 8px;
    white-space: nowrap;
}
.live-dot {
    width: 8px;
    height: 8px;
    background-color: #6EE7B7;
    border-radius: 50%;
    box-shadow: 0 0 8px #6EE7B7;
    animation: dotPulse 1.6s ease-in-out infinite;
}
@keyframes dotPulse {
    0%, 100% { transform: scale(1); opacity: 1; }
    50%      { transform: scale(1.4); opacity: 0.55; }
}
.spin-ring {
    transform-origin: center;
    animation: slowSpin 14s linear infinite;
}
@keyframes slowSpin {
    from { transform: rotate(0deg); }
    to   { transform: rotate(360deg); }
}
/* Notice Strip */
.notice-strip {
    background-color: #FFFFFF;
    border: 1px solid #C7E2F4;
    border-left: 5px solid #0D6E9E;
    border-radius: 10px;
    padding: 10px 16px;
    font-size: 0.86rem;
    color: #0B2545;
    box-shadow: 0 2px 6px rgba(11, 59, 96, 0.05);
    margin-bottom: 16px;
}
.sec-pill {
    display: inline-block;
    background: #E0F2FE;
    color: #0B4F7A;
    border: 1px solid #B8D8EE;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 4px 10px;
    border-radius: 6px;
    margin: 6px 0 10px 0;
}
/* Live Snapshot Cards */
.vital-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-bottom: 14px;
}
.vital-card {
    background: #FFFFFF;
    border: 1px solid #C7E2F4;
    border-top: 3px solid #0D6E9E;
    border-radius: 10px;
    padding: 10px 12px;
    box-shadow: 0 2px 6px rgba(11, 59, 96, 0.05);
}
.vital-label {
    font-size: 0.72rem;
    font-weight: 700;
    color: #4A6B82;
    text-transform: uppercase;
}
.vital-val {
    font-size: 1.15rem;
    font-weight: 800;
    color: #0B3B60;
    margin: 2px 0;
}
.vital-tag-ok {
    font-size: 0.74rem;
    font-weight: 700;
    color: #0F9D8A;
}
.vital-tag-warn {
    font-size: 0.74rem;
    font-weight: 700;
    color: #0D6E9E;
}
/* Full-Page Bio-Scan Animation Stage */
.fullscan-wrapper {
    background: linear-gradient(145deg, #0B3B60 0%, #0D6E9E 58%, #0E8A7D 100%);
    border: 2px solid #A7F3D0;
    border-radius: 18px;
    padding: 64px 24px;
    text-align: center;
    position: relative;
    overflow: hidden;
    box-shadow: 0 14px 40px rgba(11, 59, 96, 0.22);
    margin: 18px 0;
}
.scanner-beam {
    position: absolute;
    left: 0;
    width: 100%;
    height: 5px;
    background: linear-gradient(90deg, transparent, #FFFFFF, #6EE7B7, #FFFFFF, transparent);
    box-shadow: 0 0 18px #6EE7B7;
    animation: bioSweep 0.95s ease-in-out infinite;
}
@keyframes bioSweep {
    0%   { top: 4%; opacity: 0.4; }
    50%  { top: 92%; opacity: 1.0; }
    100% { top: 4%; opacity: 0.4; }
}
.virus-pulse {
    display: inline-block;
    animation: pulseCore 0.85s ease-in-out infinite;
}
@keyframes pulseCore {
    0%, 100% { transform: scale(0.95); opacity: 0.88; }
    50%      { transform: scale(1.08); opacity: 1.0; }
}
.fullscan-title {
    color: #FFFFFF;
    font-size: 1.35rem;
    font-weight: 700;
    margin-top: 16px;
}
.fullscan-sub {
    color: #D1FAE5;
    font-size: 0.94rem;
    margin-top: 6px;
}
/* Result Cards */
.res-pos {
    background: #FFFFFF;
    border: 1.5px solid #0D6E9E;
    border-left: 7px solid #E11D48;
    border-radius: 14px;
    padding: 20px 24px;
    box-shadow: 0 6px 20px rgba(11, 59, 96, 0.08);
    margin-bottom: 14px;
    animation: fadeSlide 0.35s ease-out;
}
.res-neg {
    background: #FFFFFF;
    border: 1.5px solid #0F9D8A;
    border-left: 7px solid #0F9D8A;
    border-radius: 14px;
    padding: 20px 24px;
    box-shadow: 0 6px 20px rgba(15, 157, 138, 0.10);
    margin-bottom: 14px;
    animation: fadeSlide 0.35s ease-out;
}
@keyframes fadeSlide {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}
.res-tier {
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.res-score {
    font-size: 2.5rem;
    font-weight: 800;
    color: #0B3B60;
    margin: 4px 0 8px 0;
}
.risk-track {
    width: 100%;
    height: 11px;
    background: #E2EEF6;
    border-radius: 6px;
    overflow: hidden;
    margin-bottom: 12px;
}
.risk-fill-pos {
    height: 100%;
    background: linear-gradient(90deg, #0D6E9E, #E11D48);
    animation: growBar 0.6s ease-out;
}
.risk-fill-neg {
    height: 100%;
    background: linear-gradient(90deg, #0D6E9E, #10B981);
    animation: growBar 0.6s ease-out;
}
@keyframes growBar {
    from { width: 0%; }
}
/* Buttons */
div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #0B3B60 0%, #0D6E9E 55%, #0F9D8A 100%);
    color: #FFFFFF !important;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    font-size: 1rem;
    padding: 0.65rem 1.2rem;
    box-shadow: 0 4px 14px rgba(13, 110, 158, 0.25);
}
div.stButton > button[kind="primary"]:hover {
    background: linear-gradient(90deg, #092E4B 0%, #0A5880 55%, #0B8272 100%);
}
div.stDownloadButton > button {
    background-color: #0F9D8A !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    padding: 0.6rem 1.2rem !important;
}
div.stDownloadButton > button:hover {
    background-color: #0B8272 !important;
}
div.stButton > button[kind="secondary"] {
    background-color: #FFFFFF !important;
    color: #0B3B60 !important;
    border: 1.5px solid #0D6E9E !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    padding: 0.6rem 1.2rem !important;
}
</style>
"""

HERO_HTML = """
<div class="hero-banner">
  <div class="hero-left">
    <svg width="50" height="50" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
      <circle class="spin-ring" cx="32" cy="32" r="27" stroke="#A7F3D0" stroke-width="1.8" stroke-dasharray="6 4"/>
      <circle cx="32" cy="32" r="20" stroke="#FFFFFF" stroke-opacity="0.35" stroke-width="1.2"/>
      <path d="M32 15C32 15 22 26.5 22 33.5C22 39.02 26.48 43.5 32 43.5C37.52 43.5 42 39.02 42 33.5C42 26.5 32 15 32 15Z"
            fill="#FFFFFF" fill-opacity="0.22" stroke="#FFFFFF" stroke-width="2"/>
      <path d="M25 33.5H28.5L30.2 29.5L32.2 37L34 33.5H39" stroke="#6EE7B7" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
    <div>
      <div class="hero-title">Dengue Hematology Bio-Screening</div>
      <div class="hero-sub">AIT201 Clinical Decision Support &bull; Routine CBC Viral Risk Analyzer</div>
    </div>
  </div>
  <div class="hero-pill">
    <span class="live-dot"></span>
    <span>Gradient Boosting Engine</span>
  </div>
</div>
"""

FULLPAGE_SCAN_HTML = """
<div class="fullscan-wrapper">
  <div class="scanner-beam"></div>
  <div class="virus-pulse">
    <svg width="96" height="96" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
      <circle cx="32" cy="32" r="15" stroke="#FFFFFF" stroke-width="2.2" fill="#6EE7B7" fill-opacity="0.24"/>
      <circle cx="32" cy="32" r="26" stroke="#A7F3D0" stroke-width="1.5" stroke-dasharray="4 4"/>
      <line x1="32" y1="4" x2="32" y2="12" stroke="#FFFFFF" stroke-width="2"/>
      <line x1="32" y1="52" x2="32" y2="60" stroke="#FFFFFF" stroke-width="2"/>
      <line x1="4" y1="32" x2="12" y2="32" stroke="#FFFFFF" stroke-width="2"/>
      <line x1="52" y1="32" x2="60" y2="32" stroke="#FFFFFF" stroke-width="2"/>
      <circle cx="27" cy="29" r="2.4" fill="#FFFFFF"/>
      <circle cx="36" cy="34" r="2.6" fill="#6EE7B7"/>
      <circle cx="30" cy="37" r="1.9" fill="#D6F1FA"/>
    </svg>
  </div>
  <div class="fullscan-title">Scanning CBC Hematological Profile &amp; Viral Signature...</div>
  <div class="fullscan-sub">Evaluating 18 blood markers with Gradient Boosting Classifier</div>
</div>
"""


@st.cache_resource
def load_best_model():
    """Load final_model.joblib if exported; otherwise fit benchmark-best Gradient Boosting pipeline."""
    final_model_path = MODEL_DIR / "final_model.joblib"
    if final_model_path.exists():
        return joblib.load(final_model_path), f"Active Engine: {final_model_path.name} (Team Export)"

    df = clean(load_data())
    X_train, _, y_train, _ = split_data(df)
    best_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                GradientBoostingClassifier(
                    learning_rate=0.05,
                    n_estimators=150,
                    max_depth=2,
                    random_state=SEED,
                ),
            ),
        ]
    )
    best_pipe.fit(X_train, y_train)
    return (
        best_pipe,
        "Active Engine: Gradient Boosting (5-Fold CV Recall: 96.9% | CV ROC-AUC: 0.677)",
    )


def get_feature_importances(pipeline_obj, input_row: pd.DataFrame) -> pd.DataFrame | None:
    """Extract top model feature importances."""
    estimator = pipeline_obj.steps[-1][1] if hasattr(pipeline_obj, "steps") else pipeline_obj
    preprocessor = pipeline_obj.named_steps.get("preprocessor") if hasattr(pipeline_obj, "named_steps") else None

    if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
        names = [n.split("__", 1)[-1] for n in preprocessor.get_feature_names_out()]
    else:
        names = list(input_row.columns)

    if hasattr(estimator, "feature_importances_"):
        scores = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        scores = np.abs(estimator.coef_[0])
    else:
        return None

    if len(scores) != len(names):
        return None

    return (
        pd.DataFrame({"Parameter": names, "Importance": scores})
        .sort_values("Importance", ascending=False)
        .head(6)
        .reset_index(drop=True)
    )


def build_html_report(input_row: pd.DataFrame, risk_pct: float, threshold: float, is_positive: bool) -> str:
    """Build a clean, printable HTML screening report for download."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    tier = "HIGH SCREENING RISK — REFER FOR CONFIRMATORY TESTING" if is_positive else "LOW SCREENING RISK — MONITOR"
    advice = (
        "Refer patient for confirmatory NS1 antigen, IgM/IgG serology, or RT-PCR testing."
        if is_positive
        else "Low immediate CBC risk. Continue clinical observation and repeat CBC if fever persists."
    )
    rows_html = "".join(
        f"<tr><td style='padding:6px 10px;border-bottom:1px solid #E2EEF6;'>{col}</td>"
        f"<td style='padding:6px 10px;border-bottom:1px solid #E2EEF6;font-weight:600;'>{input_row.iloc[0][col]}</td></tr>"
        for col in FEATURE_ORDER
    )
    accent = "#E11D48" if is_positive else "#0F9D8A"
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Dengue Screening Report</title></head>
<body style="font-family:Segoe UI,Arial,sans-serif;background:#F4FAFC;color:#0B2545;padding:28px;">
<div style="max-width:740px;margin:auto;background:#FFFFFF;border:1px solid #B8D8EE;border-radius:12px;padding:24px;">
  <h2 style="margin:0;color:#0B3B60;">Dengue Hematology Bio-Screening Report</h2>
  <p style="color:#4A6B82;font-size:13px;">Generated: {timestamp} &bull; AIT201 Clinical Decision Support</p>
  <div style="border-left:6px solid {accent};background:#F8FBFE;padding:14px 18px;border-radius:8px;margin:16px 0;">
    <div style="font-size:12px;font-weight:700;color:{accent};">{tier}</div>
    <div style="font-size:32px;font-weight:800;color:#0B3B60;margin:4px 0;">{risk_pct:.1f}% Risk</div>
    <div style="font-size:14px;">Threshold Applied: {threshold*100:.0f}% &bull; <b>Plan:</b> {advice}</div>
  </div>
  <p style="font-size:12px;color:#64748B;"><i>Disclaimer: Screening support only. Does not replace confirmatory NS1/PCR testing or a licensed physician.</i></p>
  <h3 style="color:#0B3B60;margin-top:20px;">Submitted CBC Parameters</h3>
  <table style="width:100%;border-collapse:collapse;font-size:13px;">{rows_html}</table>
</div></body></html>"""


st.set_page_config(page_title="Dengue Bio-Screening", page_icon="🩺", layout="wide")
st.markdown(APP_CSS, unsafe_allow_html=True)
st.markdown(HERO_HTML, unsafe_allow_html=True)
st.markdown(
    '<div class="notice-strip"><b>Clinical Notice:</b> Screening support only. '
    "Designed for rapid CBC triage and <b>does not replace</b> confirmatory testing "
    "(NS1 antigen, IgM/IgG serology, or RT-PCR) or physician judgment.</div>",
    unsafe_allow_html=True,
)

model, model_status = load_best_model()

if "view" not in st.session_state:
    st.session_state["view"] = "form"
if "last_input_df" not in st.session_state:
    st.session_state["last_input_df"] = None
if "last_threshold" not in st.session_state:
    st.session_state["last_threshold"] = 0.40

# ---------------- VIEW 1: MAIN INPUT SCREEN ----------------
if st.session_state["view"] == "form":
    left_col, right_col = st.columns([1.25, 0.95], gap="large")

    with left_col:
        c_top1, c_top2 = st.columns([1.15, 1.0])
        with c_top1:
            preset_choice = st.selectbox("Patient Case Preset", list(PRESETS.keys()))
        with c_top2:
            threshold = st.slider(
                "Decision Threshold (Lower = Higher Recall)",
                min_value=0.15,
                max_value=0.80,
                value=0.40,
                step=0.05,
            )

        defaults = PRESETS[preset_choice]

        st.markdown('<span class="sec-pill">1. Patient &amp; Core CBC Markers</span>', unsafe_allow_html=True)
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            gender = st.selectbox("Sex", ["Female", "Male"], index=0 if defaults["Gender"] == "Female" else 1)
        with p2:
            age = st.number_input("Age (yrs)", min_value=1, max_value=100, value=int(defaults["Age"]), step=1)
        with p3:
            platelets = st.number_input(
                "Platelets (/cumm)",
                min_value=10000,
                max_value=600000,
                value=int(defaults["Total Platelet Count(/cumm)"]),
                step=1000,
            )
        with p4:
            wbc = st.number_input(
                "WBC (/cumm)",
                min_value=1000,
                max_value=30000,
                value=int(defaults["Total WBC count(/cumm)"]),
                step=100,
            )

        st.markdown('<span class="sec-pill">2. Hemoglobin &amp; Differential Counts</span>', unsafe_allow_html=True)
        r1, r2, r3 = st.columns(3)
        with r1:
            hb = st.number_input("Hemoglobin (g/dL)", min_value=5.0, max_value=22.0, value=float(defaults["Hemoglobin(g/dl)"]), step=0.1)
            hct = st.number_input("HCT (%)", min_value=15.0, max_value=65.0, value=float(defaults["HCT(%)"]), step=0.1)
            rbc = st.number_input("RBC (×10⁶/µL)", min_value=1, max_value=10, value=int(defaults["RBC"]), step=1)
        with r2:
            neut = st.number_input("Neutrophils (%)", min_value=0, max_value=100, value=int(defaults["Neutrophils(%)"]), step=1)
            lymph = st.number_input("Lymphocytes (%)", min_value=0, max_value=100, value=int(defaults["Lymphocytes(%)"]), step=1)
            mono = st.number_input("Monocytes (%)", min_value=0, max_value=40, value=int(defaults["Monocytes(%)"]), step=1)
        with r3:
            eos = st.number_input("Eosinophils (%)", min_value=0, max_value=40, value=int(defaults["Eosinophils(%)"]), step=1)
            mcv = st.number_input("MCV (fL)", min_value=50.0, max_value=120.0, value=float(defaults["MCV(fl)"]), step=0.1)
            mch = st.number_input("MCH (pg)", min_value=15.0, max_value=45.0, value=float(defaults["MCH(pg)"]), step=0.1)

        with st.expander("3. Red Cell & Platelet Indices (MCHC, RDW-CV, MPV, PDW, PCT)", expanded=False):
            e1, e2, e3 = st.columns(3)
            with e1:
                mchc = st.number_input("MCHC (g/dL)", min_value=20.0, max_value=42.0, value=float(defaults["MCHC(g/dl)"]), step=0.1)
                rdw = st.number_input("RDW-CV (%)", min_value=8.0, max_value=30.0, value=float(defaults["RDW-CV(%)"]), step=0.1)
            with e2:
                mpv = st.number_input("MPV (fL)", min_value=4.0, max_value=18.0, value=float(defaults["MPV(fl)"]), step=0.1)
                pdw = st.number_input("PDW (%)", min_value=5.0, max_value=25.0, value=float(defaults["PDW(%)"]), step=0.1)
            with e3:
                pct = st.number_input("PCT (%)", min_value=0.00001, max_value=1.50, value=float(defaults["PCT(%)"]), step=0.01, format="%.4f")

    with right_col:
        st.markdown('<span class="sec-pill">Live CBC Snapshot</span>', unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:0.8rem; color:#4A6B82; margin-bottom:10px;'>{model_status}</div>", unsafe_allow_html=True)

        plt_warn = platelets < 150000
        wbc_warn = wbc < 4000 or wbc > 11000
        hct_warn = hct > 48.0

        plt_msg = "↓ Thrombocytopenia" if platelets < 100000 else ("↓ Borderline Low" if plt_warn else "Normal Range")
        wbc_msg = "↓ Leukopenia" if wbc < 4000 else ("↑ Elevated" if wbc > 11000 else "Normal Range")
        hct_msg = "↑ Hemoconcentration" if hct_warn else "Normal Range"

        st.markdown(
            f"""
            <div class="vital-grid">
              <div class="vital-card">
                <div class="vital-label">Platelets</div>
                <div class="vital-val">{platelets:,}</div>
                <div class="{'vital-tag-warn' if plt_warn else 'vital-tag-ok'}">{plt_msg}</div>
              </div>
              <div class="vital-card">
                <div class="vital-label">WBC Count</div>
                <div class="vital-val">{wbc:,}</div>
                <div class="{'vital-tag-warn' if wbc_warn else 'vital-tag-ok'}">{wbc_msg}</div>
              </div>
              <div class="vital-card">
                <div class="vital-label">Hematocrit</div>
                <div class="vital-val">{hct:.1f}%</div>
                <div class="{'vital-tag-warn' if hct_warn else 'vital-tag-ok'}">{hct_msg}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div style="background:#FFFFFF; border:1px solid #C7E2F4; border-radius:12px; padding:16px 18px; margin-bottom:14px;">
              <div style="font-weight:700; color:#0B3B60; margin-bottom:6px;">Ready for Screening</div>
              <div style="font-size:0.9rem; color:#33546D;">
                Verify patient values on the left, then click <b>Initiate Dengue Bio-Screen</b> to run the 18-feature diagnostic scan.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("Initiate Dengue Bio-Screen", type="primary", use_container_width=True):
            st.session_state["last_input_df"] = pd.DataFrame(
                [
                    {
                        "Gender": gender,
                        "Age": age,
                        "Hemoglobin(g/dl)": hb,
                        "Neutrophils(%)": neut,
                        "Lymphocytes(%)": lymph,
                        "Monocytes(%)": mono,
                        "Eosinophils(%)": eos,
                        "RBC": rbc,
                        "HCT(%)": hct,
                        "MCV(fl)": mcv,
                        "MCH(pg)": mch,
                        "MCHC(g/dl)": mchc,
                        "RDW-CV(%)": rdw,
                        "Total Platelet Count(/cumm)": platelets,
                        "MPV(fl)": mpv,
                        "PDW(%)": pdw,
                        "PCT(%)": pct,
                        "Total WBC count(/cumm)": wbc,
                    }
                ],
                columns=FEATURE_ORDER,
            )
            st.session_state["last_threshold"] = threshold
            st.session_state["view"] = "scanning"
            st.rerun()

# ---------------- VIEW 2: FULL-PAGE 1-SECOND SCAN ANIMATION ----------------
elif st.session_state["view"] == "scanning":
    st.markdown(FULLPAGE_SCAN_HTML, unsafe_allow_html=True)
    time.sleep(1.0)
    st.session_state["view"] = "result"
    st.rerun()

# ---------------- VIEW 3: FULL-PAGE RESULT + DOWNLOAD + BACK ----------------
elif st.session_state["view"] == "result":
    input_df = st.session_state["last_input_df"]
    threshold = st.session_state["last_threshold"]

    risk_prob = float(model.predict_proba(input_df)[0, 1])
    risk_pct = risk_prob * 100.0
    is_positive = risk_prob >= threshold

    if is_positive:
        st.markdown(
            f"""
            <div class="res-pos">
              <div class="res-tier" style="color:#E11D48;">High Screening Risk (&ge; {threshold*100:.0f}% threshold)</div>
              <div class="res-score">{risk_pct:.1f}% Dengue Risk</div>
              <div class="risk-track"><div class="risk-fill-pos" style="width:{min(risk_pct,100):.1f}%;"></div></div>
              <div style="font-size:0.95rem; color:#0B2545;">
                <b>Clinical Recommendation:</b> Refer patient immediately for confirmatory dengue testing
                (<b>NS1 antigen</b>, <b>IgM/IgG serology</b>, or <b>RT-PCR</b>) and clinical monitoring.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="res-neg">
              <div class="res-tier" style="color:#0F9D8A;">Low Screening Risk (&lt; {threshold*100:.0f}% threshold)</div>
              <div class="res-score" style="color:#0F9D8A;">{risk_pct:.1f}% Dengue Risk</div>
              <div class="risk-track"><div class="risk-fill-neg" style="width:{min(risk_pct,100):.1f}%;"></div></div>
              <div style="font-size:0.95rem; color:#0B2545;">
                <b>Clinical Recommendation:</b> Low immediate CBC risk profile. Continue symptomatic observation
                and repeat CBC within 24–48 hours if high fever persists.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    res_left, res_right = st.columns([1.0, 1.0], gap="large")
    with res_left:
        imp_df = get_feature_importances(model, input_df)
        if imp_df is not None:
            st.markdown("<div style='font-weight:700; color:#0B3B60; margin-bottom:6px;'>Key Hematological Drivers</div>", unsafe_allow_html=True)
            st.bar_chart(imp_df.set_index("Parameter"), color="#0D6E9E", height=250)

    with res_right:
        st.markdown("<div style='font-weight:700; color:#0B3B60; margin-bottom:6px;'>Patient CBC Profile Summary</div>", unsafe_allow_html=True)
        summary_df = input_df.T.rename(columns={0: "Entered Value"})
        summary_df["Entered Value"] = summary_df["Entered Value"].astype(str)
        st.dataframe(summary_df, height=250, use_container_width=True)

    # Action buttons: Download Report & Back to Main Menu
    report_html = build_html_report(input_df, risk_pct, threshold, is_positive)
    btn_col1, btn_col2 = st.columns(2, gap="medium")
    with btn_col1:
        st.download_button(
            label="Download Screening Report (.html)",
            data=report_html,
            file_name=f"dengue_screening_{datetime.now().strftime('%Y%m%d_%H%M')}.html",
            mime="text/html",
            use_container_width=True,
        )
    with btn_col2:
        if st.button("Back to Main Menu", type="secondary", use_container_width=True):
            st.session_state["view"] = "form"
            st.rerun()
