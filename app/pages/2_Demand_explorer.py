import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402

cm.page("Demand explorer", "Training data · drill down family -> SKU -> region -> customer with the filters on the left")
sel = cm.sidebar_filters()
hist = cm.apply(cm.history(), sel)
sm = cm.load("sku_master_clean.parquet")
if hist.empty:
    st.warning("No history for this selection.")
    st.stop()

fig = cm.timeline_chart(hist, cm.forecasts().iloc[0:0], sel, title="Shipped vs unconstrained demand")
skus = hist.SKU_ID.unique()
if len(skus) == 1:  # lifecycle markers for a single SKU
    info = sm[sm.SKU_ID == skus[0]].iloc[0]
    for label, d in [("Launch", info.Launch_Date), ("EOL", info.EOL_Date)]:
        if isinstance(d, str) and "2019-01" <= d <= "2026-10":
            fig.add_vline(x=d, line=dict(color="#c0392b", dash="dot"))
            fig.add_annotation(x=d, y=1, yref="paper", text=label, showarrow=False)
    st.info(f"**{info.SKU_ID}** · {info.SKU_Description} · {info.Powertrain_Application} · status {info.Lifecycle_Status}"
            + (f" · replaces {info.Replaces_SKU}" if isinstance(info.Replaces_SKU, str) else "")
            + (f" · EOL {info.EOL_Date}" if isinstance(info.EOL_Date, str) else ""))
st.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2)
m = hist.groupby("Date").demand.sum(min_count=1).reset_index()
m["year"], m["month"] = m.Date.str[:4], m.Date.str[5:].astype(int)
years = sorted(m.year.unique())
shades = px.colors.sample_colorscale("Blues", [0.3 + 0.7 * i / max(len(years) - 1, 1) for i in range(len(years))])
fig = px.line(m, x="month", y="demand", color="year", markers=True, color_discrete_sequence=shades)
fig.update_layout(height=360, title="Seasonality: demand by month of year", margin=dict(l=10, r=10, t=40, b=10),
                  xaxis=dict(tickmode="array", tickvals=list(range(1, 13))))
c1.plotly_chart(fig, width="stretch")

prof = hist.assign(k=hist.SKU_ID + " · " + hist.Region)
stats = prof.groupby("k").agg(months=("Date", "size"), zero_months=("demand", lambda x: int((x == 0).sum())),
                              missing_months=("is_missing", "sum"), mean_demand=("demand", "mean"),
                              customer=("Customer_Name", "last"))
stats["zero_share"] = stats.zero_months / stats.months
stats = stats.rename_axis("SKU · Region")
c2.markdown("**Zero and missing months by SKU-region**")
c2.dataframe(stats.sort_values("mean_demand", ascending=False).style.format(
    {"mean_demand": "{:.1f}", "zero_share": "{:.0%}"}), width="stretch", height=330)

st.subheader("Order pattern: which months each customer orders")
top = stats.sort_values("mean_demand", ascending=False).head(40).index
grid = prof[prof.k.isin(top) & (prof.Date >= "2024-11")].pivot_table(index="k", columns="Date", values="demand",
                                                                      aggfunc="first", dropna=False)
z = np.where(grid.isna(), -1, np.where(grid > 0, 1, 0))
fig = go.Figure(go.Heatmap(z=z, x=grid.columns, y=grid.index, zmin=-1, zmax=1, showscale=False,
                           colorscale=[[0, "#f4d03f"], [0.5, "#eeeeee"], [1, cm.BLUE]],
                           customdata=grid.values, hovertemplate="%{y} %{x}: %{customdata}<extra></extra>"))
fig.update_layout(height=max(300, 18 * len(grid)), margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig, width="stretch")
st.caption("Blue = order, grey = zero (no order), yellow = missing month. Last 24 months, top 40 SKU-regions by volume. "
           "Gaps every 2nd or 3rd month are customer ordering cycles, which the forecast follows.")
