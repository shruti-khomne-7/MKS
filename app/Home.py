"""Celeris planning control tower: one app, two parts (Training data, Prediction), shared filters.

Run:  streamlit run app/Home.py
"""
from pathlib import Path

import streamlit as st

V = Path(__file__).resolve().parent / "views"
st.set_page_config(page_title="Celeris control tower", layout="wide", initial_sidebar_state="expanded")

pages = {
    "Both parts": [st.Page(V / "executive_overview.py", title="Executive overview", default=True)],
    "Training data": [
        st.Page(V / "data_health.py", title="Data health"),
        st.Page(V / "demand_explorer.py", title="Demand explorer"),
        st.Page(V / "anomaly_monitor.py", title="Anomaly monitor"),
    ],
    "Prediction": [st.Page(V / "forecast_accuracy.py", title="Forecast & accuracy")],
    "Optional views": [
        st.Page(V / "procurement_plan.py", title="Procurement plan (P90)"),
        st.Page(V / "exception_list.py", title="Exception list"),
        st.Page(V / "lifecycle.py", title="Lifecycle"),
        st.Page(V / "stockouts.py", title="Stockouts and lost sales"),
        st.Page(V / "macro_lead_lag.py", title="Macro lead/lag"),
        st.Page(V / "what_if_pmi.py", title="What-if: PMI -3"),
        st.Page(V / "data_download.py", title="Data download"),
    ],
}
st.navigation(pages).run()
