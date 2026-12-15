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

from config import MODEL_DIR
from screening_report import build_pdf_report

DEFAULT_THRESHOLD = 0.50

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

LOW_SCORE_EXAMPLE = "Case B - Low Risk (Healthy CBC)"

PRESETS = {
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
    LOW_SCORE_EXAMPLE: {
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
      <div class="hero-sub">AIT201 Clinical Decision Support &bull; CBC-based dengue screening</div>
    </div>
  </div>
  <div class="hero-pill">
    <span class="live-dot"></span>
    <span>Tuned AdaBoost Engine</span>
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
  <div class="fullscan-title">Analyzing CBC results...</div>
  <div class="fullscan-sub">Analyzing 18 screening inputs with tuned AdaBoost</div>
</div>
"""


@st.cache_resource
def load_best_model():
    """Load the tuned AdaBoost pipeline selected in the team's final evaluation."""
    return joblib.load(MODEL_DIR / "adaboost_tuned.joblib")


def get_feature_importances(pipeline_obj, input_row: pd.DataFrame) -> pd.DataFrame | None:
    """Extract top model feature importances."""
    estimator = pipeline_obj.steps[-1][1] if hasattr(pipeline_obj, "steps") else pipeline_obj
    preprocessor = pipeline_obj[:-1] if hasattr(pipeline_obj, "steps") and len(pipeline_obj.steps) > 1 else None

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


WHITE_CELL_FIELDS = (
    ("Hemoglobin(g/dl)", "Hemoglobin (g/dL)", 5.0, 22.0, 0.1),
    ("Total WBC count(/cumm)", "White blood cells (cells/µL)", 1000, 30000, 100),
    ("Neutrophils(%)", "Neutrophils (%)", 0.0, 100.0, 0.1),
    ("Lymphocytes(%)", "Lymphocytes (%)", 0.0, 100.0, 0.1),
    ("Monocytes(%)", "Monocytes (%)", 0.0, 40.0, 0.1),
    ("Eosinophils(%)", "Eosinophils (%)", 0.0, 40.0, 0.1),
)
RED_CELL_FIELDS = (
    ("RBC", "Red blood cells (million cells/µL)", 1.0, 10.0, 0.01),
    ("HCT(%)", "Hematocrit (%)", 15.0, 65.0, 0.1),
    ("MCV(fl)", "Mean corpuscular volume (fL)", 50.0, 120.0, 0.1),
    ("MCH(pg)", "Mean corpuscular hemoglobin (pg)", 15.0, 45.0, 0.1),
    ("MCHC(g/dl)", "Mean corpuscular hemoglobin concentration (g/dL)", 20.0, 42.0, 0.1),
    ("RDW-CV(%)", "Red cell distribution width (%)", 8.0, 30.0, 0.1),
    ("Total Platelet Count(/cumm)", "Platelets (cells/µL)", 10000, 600000, 1000),
    ("MPV(fl)", "Mean platelet volume (fL)", 4.0, 18.0, 0.1),
    ("PDW(%)", "Platelet distribution width (%)", 5.0, 25.0, 0.1),
    ("PCT(%)", "Plateletcrit (%)", 0.00001, 1.50, 0.01),
)
STEPS = (
    "Patient details",
    "Hemoglobin and white blood cells",
    "Red cells and platelets",
    "Review and screen",
)
MANUAL_ENTRY = "Manual entry"
SCREENING_NOTICE = (
    "CBC screening aid for clinician review. Clinical assessment and diagnostic testing "
    "guide diagnosis. A low screening score cannot rule out dengue."
)


def reset_case(preset: str = MANUAL_ENTRY) -> None:
    st.session_state.case_preset = preset
    st.session_state.draft = PRESETS[LOW_SCORE_EXAMPLE if preset == MANUAL_ENTRY else preset].copy()
    st.session_state.threshold = DEFAULT_THRESHOLD
    st.session_state.case_version = st.session_state.get("case_version", 0) + 1
    st.session_state.step = 0
    st.session_state.view = "form"
    st.session_state.pop("screening", None)


def render_numeric_fields(fields: tuple, draft: dict, key_prefix: str) -> dict:
    columns = st.columns(2)
    values = {}
    for index, (key, label, minimum, maximum, increment) in enumerate(fields):
        value = draft.get(key)
        if value is not None:
            value = type(minimum)(value)
        with columns[index % len(columns)]:
            values[key] = st.number_input(
                label, min_value=minimum, max_value=maximum, value=value,
                step=increment, format="%.5f" if key == "PCT(%)" else None,
                key=f"{key_prefix}_{key}",
            )
    return values


def case_rows(draft: dict, preset: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    patient = [
        ("Patient name", draft.get("patient_name") or "Not provided"),
        ("Case ID", draft.get("case_id") or "Not provided"),
        ("Age (years)", str(draft["Age"])),
        ("Sex", draft["Gender"]),
    ]
    if preset != MANUAL_ENTRY:
        patient.insert(0, ("Entry type", "Demo case"))
    elif all(draft[key] == PRESETS[LOW_SCORE_EXAMPLE][key] for key, *_ in WHITE_CELL_FIELDS + RED_CELL_FIELDS):
        patient.insert(0, ("CBC source", "Sample values"))

    cbc = [
        (label, f"{draft[key]:,.5f}".rstrip("0").rstrip("."))
        for key, label, *_ in WHITE_CELL_FIELDS + RED_CELL_FIELDS
    ]
    return patient, cbc


def display_rows(rows: list[tuple[str, str]]) -> None:
    st.dataframe(
        pd.DataFrame(rows, columns=["Field", "Value"]), hide_index=True, width="stretch",
    )


def render_input_step(step: int, draft: dict) -> None:
    if step == 0:
        presets = [MANUAL_ENTRY, *PRESETS]
        preset = st.selectbox(
            "Case type", presets, index=presets.index(st.session_state.case_preset),
            help="Manual entry starts with an editable low-score example.",
        )
        if preset != st.session_state.case_preset:
            reset_case(preset)
            draft = st.session_state.draft

    key_prefix = f"case_{st.session_state.case_version}"
    with st.form(f"{key_prefix}_step_{step}", border=False, enter_to_submit=False):
        if step == 0:
            identities = {}
            if st.session_state.case_preset == MANUAL_ENTRY:
                name, case_id = st.columns(2)
                with name:
                    identities["patient_name"] = st.text_input(
                        "Patient name (optional)", value=draft.get("patient_name", ""),
                        max_chars=100, key=f"{key_prefix}_name",
                    ).strip()
                with case_id:
                    identities["case_id"] = st.text_input(
                        "Case ID (optional)", value=draft.get("case_id", ""),
                        max_chars=50, key=f"{key_prefix}_id",
                    ).strip()
            demographics = st.columns(2)
            with demographics[0]:
                age = st.number_input(
                    "Age (years)", min_value=1, max_value=100, value=draft.get("Age"),
                    step=1, key=f"{key_prefix}_age",
                )
            with demographics[1]:
                sexes = ["Female", "Male"]
                sex = st.selectbox(
                    "Sex", sexes, index=sexes.index(draft["Gender"]) if draft.get("Gender") else None,
                    key=f"{key_prefix}_sex",
                )
            required = {"Age (years)": age, "Sex": sex}
            values = {**identities, "Age": age, "Gender": sex}
        else:
            fields = WHITE_CELL_FIELDS if step == 1 else RED_CELL_FIELDS
            values = render_numeric_fields(fields, draft, key_prefix)
            required = {label: values[key] for key, label, *_ in fields}

        actions = st.columns(2)
        with actions[0]:
            back = step > 0 and st.form_submit_button("Back", width="stretch")
        with actions[1]:
            advance = st.form_submit_button("Next", type="primary", width="stretch")

    if back or advance:
        draft.update(values)
        missing = [label for label, value in required.items() if value is None]
        if advance and missing:
            st.error("Enter the remaining fields: " + ", ".join(missing))
            return
        st.session_state.step += 1 if advance else -1
        st.rerun()


def render_review(draft: dict) -> None:
    patient, cbc = case_rows(draft, st.session_state.case_preset)
    snapshot = (
        ("Platelets", f'{draft["Total Platelet Count(/cumm)"]:,}', "cells/µL"),
        ("White blood cells", f'{draft["Total WBC count(/cumm)"]:,}', "cells/µL"),
        ("Hematocrit", f'{draft["HCT(%)"]:.2f}'.rstrip("0").rstrip("."), "%"),
    )
    cards = "".join(
        f'<div class="vital-card"><div class="vital-label">{label}</div>'
        f'<div class="vital-val">{value}</div><div class="vital-label">{unit}</div></div>'
        for label, value, unit in snapshot
    )
    st.markdown(f'<div class="vital-grid">{cards}</div>', unsafe_allow_html=True)

    details, measurements = st.columns([0.8, 1.2], gap="large")
    with details:
        st.markdown("**Patient details**")
        display_rows(patient)
        threshold = st.session_state.threshold
        st.caption(f"Decision threshold {threshold:.0%}")
        with st.expander("Advanced settings"):
            threshold = st.slider(
                "Decision threshold (%)", min_value=15, max_value=80, step=5,
                value=round(threshold * 100), key="review_threshold",
                help="Scores at or above the selected threshold enter the higher screening category.",
            ) / 100
        st.session_state.threshold = threshold

    with measurements:
        st.markdown("**Submitted CBC values**")
        display_rows(cbc)

    back, submit = st.columns(2)
    with back:
        if st.button("Back", width="stretch"):
            st.session_state.step -= 1
            st.rerun()
    with submit:
        if st.button("Initiate Dengue Bio-Screen", type="primary", width="stretch"):
            st.session_state.screening = {
                "input_df": pd.DataFrame([draft], columns=FEATURE_ORDER),
                "patient": patient,
                "cbc": cbc,
                "threshold": threshold,
                "screened_at": datetime.now().astimezone(),
            }
            st.session_state.view = "scanning"
            st.rerun()


def render_result(screening: dict) -> None:
    threshold = screening["threshold"]
    score = screening["score"]
    elevated = score >= threshold
    outcome = "High screening score" if elevated else "Low screening score"
    accent = "#E11D48" if elevated else "#0F9D8A"
    result_class = "pos" if elevated else "neg"
    st.markdown(
        f"""
        <div class="res-{result_class}">
          <div class="res-tier" style="color:{accent};">{outcome} · Threshold {threshold:.0%}</div>
          <div class="res-score">{score:.1%} model score</div>
          <div class="risk-track"><div class="risk-fill-{result_class}" style="width:{score:.1%};"></div></div>
          <div style="font-size:0.95rem; color:#0B2545;">{SCREENING_NOTICE}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    details, measurements = st.columns(2, gap="large")
    with details:
        st.markdown("**Patient details**")
        display_rows(screening["patient"])
        importance = get_feature_importances(load_best_model(), screening["input_df"])
        if importance is not None:
            st.markdown("**Model-wide feature importance**")
            st.bar_chart(importance.set_index("Parameter"), color="#0D6E9E", height=250)
    with measurements:
        st.markdown("**Submitted CBC values**")
        display_rows(screening["cbc"])

    stamp = screening["screened_at"]
    download, edit, new = st.columns(3)
    with download:
        st.download_button(
            "Download Screening Report (PDF)",
            data=lambda: build_pdf_report(
                screening["patient"], screening["cbc"], score, threshold,
                outcome, stamp, SCREENING_NOTICE,
            ),
            file_name=f"dengue_screening_{stamp:%Y%m%d_%H%M%S}.pdf",
            mime="application/pdf", on_click="ignore", type="primary", width="stretch",
        )
    with edit:
        if st.button("Edit inputs", width="stretch"):
            st.session_state.pop("screening")
            st.session_state.view = "form"
            st.rerun()
    with new:
        if st.button("New screening", width="stretch"):
            reset_case()
            st.rerun()


st.set_page_config(page_title="Dengue Bio-Screening", layout="wide")
st.markdown(APP_CSS, unsafe_allow_html=True)
st.markdown(HERO_HTML, unsafe_allow_html=True)
st.markdown(
    f'<div class="notice-strip"><b>Screening notice</b> · {SCREENING_NOTICE}</div>',
    unsafe_allow_html=True,
)

if "draft" not in st.session_state:
    reset_case()

if st.session_state.view == "form":
    step = st.session_state.step
    st.progress((step + 1) / len(STEPS), text=f"Step {step + 1} of {len(STEPS)}")
    st.subheader(STEPS[step])
    if st.session_state.case_preset == MANUAL_ENTRY:
        st.caption("Fields start with sample values. Use the patient's own values for patient screening.")
    if step < len(STEPS) - 1:
        render_input_step(step, st.session_state.draft)
    else:
        render_review(st.session_state.draft)
elif st.session_state.view == "scanning":
    st.markdown(FULLPAGE_SCAN_HTML, unsafe_allow_html=True)
    screening = st.session_state.screening
    screening["score"] = float(load_best_model().predict_proba(screening["input_df"])[0, 1])
    time.sleep(1)
    st.session_state.view = "result"
    st.rerun()
else:
    render_result(st.session_state.screening)

