import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402

cm.page("Lifecycle: launches and end of life", "Optional view · successor SKUs ramp up as predecessors phase out")
cm.sidebar_filters()
sm = cm.load("sku_master_clean.parquet")
hist, fc = cm.history(), cm.forecasts()
ramp = cm.load("launch_ramp.csv")

pairs = sm.dropna(subset=["Replaces_SKU"])[["SKU_ID", "Replaces_SKU", "Launch_Date", "Lifecycle_Status",
                                             "Powertrain_Application"]]
pairs = pairs.merge(sm[["SKU_ID", "EOL_Date"]].rename(columns={"SKU_ID": "Replaces_SKU", "EOL_Date": "predecessor_EOL"}))
st.dataframe(pairs.sort_values("Launch_Date"), hide_index=True, width="stretch")

pick = st.selectbox("Successor", pairs.sort_values("Launch_Date", ascending=False).SKU_ID)
pred = pairs.set_index("SKU_ID").at[pick, "Replaces_SKU"]
fig = go.Figure()
for sku, color in [(pred, cm.GREY), (pick, cm.BLUE)]:
    h = hist[hist.SKU_ID == sku].groupby("Date").demand.sum()
    f = fc[fc.SKU_ID == sku].groupby("Date").p50.sum()
    fig.add_scatter(x=h.index, y=h, name=f"{sku} history", line=dict(color=color))
    if not f.empty:
        fig.add_scatter(x=f.index, y=f, name=f"{sku} forecast", line=dict(color=color, dash="dash"))
fig.add_vline(x=cm.FC_START, line=dict(color="#555", dash="dot"))
fig.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Units, all regions")
st.plotly_chart(fig, width="stretch")

st.subheader("Ramp-up curve learned from past replacements")
fig = go.Figure()
fig.add_scatter(x=list(ramp.month) + list(ramp.month[::-1]), y=list(ramp.p90) + list(ramp.p10[::-1]), fill="toself",
                fillcolor=cm.LIGHT, line=dict(width=0), name="P10-P90 across pairs")
fig.add_scatter(x=ramp.month, y=ramp.p50, name="Median", line=dict(color=cm.BLUE))
fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Month since launch",
                  yaxis_title="Successor / predecessor level", yaxis_tickformat=".0%")
st.plotly_chart(fig, width="stretch")
eol = sm.dropna(subset=["EOL_Date"])[["SKU_ID", "EOL_Date", "Lifecycle_Status"]].sort_values("EOL_Date")
st.subheader("End-of-life dates")
st.dataframe(eol, hide_index=True, width="stretch")
st.caption("Rule 5: no sales after EOL, so forecasts are 0 after the EOL month; the last 3 months are tapered by the "
           "factor measured on past phase-outs.")
