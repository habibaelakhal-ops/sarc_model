"""Multi-disease web demo.  Run:  streamlit run app_multi.py"""
from pathlib import Path

import pandas as pd
import streamlit as st

import engine_multi as e

ROOT = Path(__file__).parent
COL = {"Sarcoidosis": "#257de0", "Tuberculosis": "#f47230", "Lymphoma": "#00b894", "Other": "#f2a600"}
st.set_page_config(page_title="Sarcoidosis / TB / Lymphoma", page_icon="🫁", layout="wide")


@st.cache_data
def load():
    df = e.load()
    return df, e.fit(df)


df, table = load()
st.title("Which disease could it be?")
st.caption("Research prototype for a student competition: Sarcoidosis vs Tuberculosis vs Lymphoma vs other look-alikes. "
           "It estimates likelihoods – it does not diagnose. Confirm with a specialist and biopsy.")

tab1, tab2 = st.tabs(["Check a patient", "What the model learned"])
with tab1:
    left, right = st.columns([3, 2], gap="large")
    patient = {}
    with left:
        st.caption("For each finding choose Yes or No. Leave it on 'Unknown' if it wasn't checked.")
        groups = {}
        for f in e.CFG["features"]:
            groups.setdefault(f["group"], []).append(f)
        cols = st.columns(2)
        for i, (g, items) in enumerate(groups.items()):
            with cols[i % 2]:
                st.markdown(f"**{g}**")
                for f in items:
                    v = st.radio(f["label"], ["Unknown", "Yes", "No"], horizontal=True, key=f["id"])
                    if v != "Unknown":
                        patient[f["id"]] = 1 if v == "Yes" else 0
    probs, contrib = e.predict(table, patient)
    with right:
        st.subheader("Result")
        best = max(probs, key=probs.get)
        if patient:
            st.markdown(f"<div style='font-size:20px'>Most likely: <b style='color:{COL[best]}'>{best}</b></div>",
                        unsafe_allow_html=True)
        for c in e.CLASSES:
            p = probs[c]
            st.markdown(
                f"<div style='margin:10px 0 2px;font-weight:600'>{c} — {p:.0%}</div>"
                f"<div style='background:#eef1f5;border-radius:6px;height:16px'>"
                f"<div style='width:{p*100:.1f}%;background:{COL[c]};height:16px;border-radius:6px'></div></div>",
                unsafe_allow_html=True)
        if not patient:
            st.info("No findings entered yet – all diseases start equal.")
with tab2:
    out = ROOT / "outputs"
    for img in ["3_results_per_disease.png", "2_confusion_matrix.png", "4_top_findings_per_disease.png", "1_disease_profiles.png"]:
        if (out / img).exists():
            st.image(str(out / img))
