import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402

cm.page("Stockouts and lost sales", "Optional view · where supply fell short of demand, and how much was never shipped")
sel = cm.sidebar_filters()
so = cm.load("stockouts_clean.parquet")
hist = cm.apply(cm.history(), sel)
keys = hist[["SKU_ID", "Region"]].drop_duplicates()
so = so.merge(keys, on=["SKU_ID", "Region"])
c = st.columns(4)
cm.kpi(c[0], "Listed stockout months", f"{len(so):,}")
cm.kpi(c[1], "Units requested in them", cm.fmt(so.Requested_Units.sum()))
cm.kpi(c[2], "Units lost (never shipped)", cm.fmt(so.Lost_Units.sum()))
est = hist[hist.demand_source == "shortage_estimated"]
cm.kpi(c[3], "Estimated demand in unlisted shortage months", cm.fmt((est.demand - est.Units_Sold).sum()),
       help="Chip-shortage months missing from the stockout file, estimated from listed keys")
m = so.groupby(["Date", "Reason"]).Lost_Units.sum().reset_index()
fig = px.bar(m, x="Date", y="Lost_Units", color="Reason", color_discrete_sequence=px.colors.qualitative.Set2)
fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), legend_title=None)
st.plotly_chart(fig, width="stretch")
h = hist.groupby("Date")[["Units_Sold", "demand"]].sum()
h["gap"] = h.demand - h.Units_Sold
fig = px.area(h.reset_index(), x="Date", y="gap", color_discrete_sequence=[cm.BLUE])
fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), title="Unconstrained demand minus shipments")
st.plotly_chart(fig, width="stretch")
st.dataframe(so.sort_values("Lost_Units", ascending=False).head(300), hide_index=True, width="stretch")
