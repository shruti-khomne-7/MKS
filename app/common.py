"""Shared loading, filters and charts for every dashboard page. Reads only files in outputs/."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

OUT = Path(__file__).resolve().parents[1] / "outputs"
FC_START = "2026-11"
GREY, BLUE, LIGHT, INK = "#c7c6c3", "#2383e2", "rgba(35,131,226,0.13)", "#37352f"
FILTERS = [("family", "Product family", "Product_Family"), ("sku", "SKU", "SKU_ID"), ("region", "Region", "Region"),
           ("channel", "Sales channel", "Sales_Channel"), ("customer", "Customer", "Customer_Name")]


def load(name):
    """Cached by file timestamp and size, so a redeploy with new outputs never serves the old ones."""
    st_ = (OUT / name).stat()
    return _load(name, st_.st_mtime_ns, st_.st_size)


@st.cache_data
def _load(name, mtime_ns, size):
    p = OUT / name
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    if p.suffix == ".csv":
        return pd.read_csv(p, low_memory=False)
    return json.loads(p.read_text())


def history():
    return load("demand_history.parquet")


def forecasts():
    return load("forecasts.parquet")


def key_table():
    sig = tuple((OUT / n).stat().st_mtime_ns for n in ["demand_history.parquet", "forecasts.parquet"])
    return _key_table(sig)


@st.cache_data
def _key_table(sig):
    h = history()[["SKU_ID", "Region", "Product_Family", "Sales_Channel", "Customer_Name"]].drop_duplicates()
    f = forecasts()[["SKU_ID", "Region", "Product_Family", "Sales_Channel", "Customer_Name"]].drop_duplicates()
    return pd.concat([h, f]).drop_duplicates()


def sidebar_filters():
    """Five cascading filters shared by every page (kept in session_state across pages)."""
    st.sidebar.header("Filters")
    keys = key_table()
    sel = {}
    for k, label, col in FILTERS:
        opts = sorted(keys[col].dropna().unique())
        prev = [v for v in st.session_state.get(f"f_{k}", []) if v in opts]
        val = st.sidebar.multiselect(label, opts, default=prev, key=f"w_{k}")
        st.session_state[f"f_{k}"] = val
        sel[k] = val
        if val:
            keys = keys[keys[col].isin(val)]
    if any(sel.values()):
        st.sidebar.caption(f"{keys[['SKU_ID', 'Region']].drop_duplicates().shape[0]:,} SKU-regions match")
    st.sidebar.markdown("---")
    st.sidebar.caption("History Jan 2019 to Oct 2026 · forecast Nov 2026 to May 2028")
    s = load("forecast_summary.json")
    if "generated_at" in s:
        st.sidebar.caption(f"Forecast run {s['generated_at']} · submission.csv md5 {s['submission_md5']}")
    return sel


def apply(df, sel):
    for k, _, col in FILTERS:
        if sel.get(k) and col in df:
            df = df[df[col].isin(sel[k])]
    return df


def band_level(sel):
    if sel.get("sku") or sel.get("customer") or sel.get("channel"):
        return "keys"
    if sel.get("family") and sel.get("region"):
        return "family_region"
    if sel.get("family"):
        return "family"
    if sel.get("region"):
        return "region"
    return "total"


def forecast_series(fc, sel, value="units"):
    """Monthly P10/P50/P90 for the filtered set. Sums use backtest-measured ranges (errors are correlated)."""
    col = {"units": ("p10", "p50", "p90"), "revenue": ("revenue_p10", "revenue_p50", "revenue_p90")}[value]
    g = fc.groupby("Date")[list(col)].sum()
    g.columns = ["p10", "p50", "p90"]
    lvl = band_level(sel)
    if lvl != "keys" or fc[["SKU_ID", "Region"]].drop_duplicates().shape[0] > 1:
        r = load("aggregate_band_ratios.csv").set_index("level")
        lv = "family_region" if lvl == "keys" else lvl
        g["p10"] = g.p50 * min(r.at[lv, "q10"], 1)
        g["p90"] = g.p50 * max(r.at[lv, "q90"], 1)
    return g


def timeline_chart(hist, fc, sel, value="units", show_demand=True, title=None, height=420):
    """History (solid) and forecast (dashed, with P10-P90 band) on one continuous timeline."""
    fig = go.Figure()
    if value == "units":
        h = hist.groupby("Date")[["Units_Sold", "demand"]].sum(min_count=1)
        fig.add_scatter(x=h.index, y=h.Units_Sold, name="Shipped (history)", line=dict(color=GREY, width=2))
        if show_demand:
            fig.add_scatter(x=h.index, y=h.demand, name="Unconstrained demand", line=dict(color=INK, width=1.6))
        last = h.demand.dropna()
    else:
        h = hist.groupby("Date").Revenue_USD.sum(min_count=1)
        fig.add_scatter(x=h.index, y=h, name="Revenue (history)", line=dict(color=GREY, width=2))
        last = h.dropna()
    if not fc.empty:
        f = forecast_series(fc, sel, value)
        x = list(f.index)
        if len(last):
            x0, y0 = last.index[-1], last.iloc[-1]
            xs, ys = [x0] + x, [y0] + list(f.p50)
        else:
            xs, ys = x, list(f.p50)
        fig.add_scatter(x=x + x[::-1], y=list(f.p90) + list(f.p10[::-1]), fill="toself", fillcolor=LIGHT,
                        line=dict(width=0), name="P10-P90 range", hoverinfo="skip")
        fig.add_scatter(x=xs, y=ys, name="Forecast P50", line=dict(color=BLUE, width=2.2, dash="dash"))
        fig.add_vrect(x0=FC_START, x1=x[-1], fillcolor=BLUE, opacity=0.05, line_width=0, layer="below")
        fig.add_vline(x=FC_START, line=dict(color="#9b9a97", width=1, dash="dot"))
        fig.add_annotation(x=FC_START, y=1.04, yref="paper", text="Forecast →", showarrow=False,
                           xanchor="left", font=dict(size=11, color=BLUE))
    fig.update_layout(height=height, title=title, margin=dict(l=10, r=10, t=50 if title else 30, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, sans-serif", color="#787774"),
                      legend=dict(orientation="h", y=-0.15), hovermode="x unified",
                      yaxis_title="Units" if value == "units" else "USD",
                      xaxis=dict(showgrid=False), yaxis=dict(gridcolor="#e9e9e7", rangemode="tozero"))
    return fig


def kpi(col, label, value, help=None):
    col.metric(label, value, help=help)


def fmt(n, unit=""):
    if n is None or (isinstance(n, float) and np.isnan(n)):
        return "n/a"
    a = abs(n)
    s = f"{n / 1e9:.2f}B" if a >= 1e9 else f"{n / 1e6:.2f}M" if a >= 1e6 else f"{n / 1e3:.1f}k" if a >= 1e3 else f"{n:.0f}"
    return unit + s


PARTS = {"Executive overview": "Both parts", "Data health": "Training data", "Demand explorer": "Training data",
         "Anomaly monitor": "Training data", "Forecast & accuracy": "Prediction"}
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp, [class*="st-"], button, input, textarea {font-family: Inter, ui-sans-serif, -apple-system, "Segoe UI", sans-serif;}
.stApp {background: #fbfbfa; color: #37352f;}
[data-testid="stSidebar"] {background: #f3f3f1; border-right: 1px solid #e9e9e7;}
[data-testid="stSidebarNav"] span, [data-testid="stSidebarNavLink"] span {color: #37352f;}
[data-testid="stSidebarNavLink"][aria-current="page"] {background: #ececea;}
h1 {font-weight: 700 !important; letter-spacing: -0.02em; color: #37352f;}
h2, h3 {font-weight: 600 !important; color: #37352f;}
[data-testid="stMetric"] {background: #fff; border: 1px solid #e9e9e7; border-radius: 8px; padding: 12px 16px;}
[data-testid="stMetricLabel"] {color: #787774;}
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {background: #fff; border: 1px solid #e9e9e7; border-radius: 8px; padding: 6px;}
[data-baseweb="tag"] {background: #e7f0fa !important; color: #2383e2 !important;}
[data-testid="stCaptionContainer"] {color: #9b9a97;}
.part {display: inline-block; font-size: 12px; font-weight: 500; padding: 1px 8px; border-radius: 4px; margin-right: 6px; color: #37352f;}
hr {border-color: #e9e9e7;}
</style>
"""
PART_BG = {"Both parts": "#e8deee", "Training data": "#eee0da", "Prediction": "#d3e5ef", "Optional view": "#e3e2e0"}


def page(title, caption=None):
    try:
        st.set_page_config(page_title=f"Celeris · {title}", layout="wide")
    except Exception:  # already set by the navigation entry point
        pass
    st.markdown(CSS, unsafe_allow_html=True)
    part = PARTS.get(title, "Optional view")
    st.title(title)
    st.markdown(f'<span class="part" style="background:{PART_BG[part]}">{part}</span>'
                f'<span style="color:#787774">{caption or ""}</span>', unsafe_allow_html=True)
