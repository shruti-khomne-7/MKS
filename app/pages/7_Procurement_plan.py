import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402

cm.page("Procurement plan (P90)", "Optional view · plan to the P90 so that demand exceeds supply in only about 1 month in 10")
sel = cm.sidebar_filters()
fc = cm.apply(cm.forecasts(), sel)
q = st.radio("Plan to", ["p50", "p90"], index=1, horizontal=True, format_func=str.upper)
rev = "revenue_" + q
m = fc.groupby(["Date", "Product_Family"]).agg(units=(q, "sum"), value=(rev, "sum")).reset_index()
c = st.columns(3)
cm.kpi(c[0], f"Units to plan ({q.upper()})", cm.fmt(m.units.sum()))
cm.kpi(c[1], "Extra units vs P50", cm.fmt(fc[q].sum() - fc.p50.sum()))
cm.kpi(c[2], "Value at selling price", cm.fmt(m.value.sum(), "$"))
fig = px.bar(m, x="Date", y="units", color="Product_Family", color_discrete_sequence=px.colors.qualitative.Set2)
fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), legend_title=None)
st.plotly_chart(fig, width="stretch")
st.subheader("Plan by SKU and month")
plan = fc.pivot_table(index=["SKU_ID", "SKU_Description"], columns="Date", values=q, aggfunc="sum").round(0)
st.dataframe(plan, width="stretch", height=360)
st.download_button("Download plan (CSV)", plan.to_csv().encode(), f"procurement_plan_{q}.csv", "text/csv")
st.caption("SKU-level P90s are summed here because each SKU must be stocked on its own; the total is therefore a "
           "conservative upper bound.")
