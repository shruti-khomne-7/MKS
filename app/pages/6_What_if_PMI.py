import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402

cm.page("What-if: PMI 3 points lower", "Optional view · the model's forecast rerun with ISM PMI cut by 3 points in every forecast month")
sel = cm.sidebar_filters()
w = cm.load("whatif_pmi.parquet")
keys = cm.apply(cm.forecasts(), sel)[["SKU_ID", "Region"]].drop_duplicates()
w = w.merge(keys, on=["SKU_ID", "Region"])
m = w.groupby("Date")[["p50_base", "p50_pmi_minus3"]].sum()
c = st.columns(3)
cm.kpi(c[0], "Base model forecast (19 months)", cm.fmt(m.p50_base.sum()))
cm.kpi(c[1], "With PMI -3", cm.fmt(m.p50_pmi_minus3.sum()))
cm.kpi(c[2], "Change", f"{m.p50_pmi_minus3.sum() / m.p50_base.sum() - 1:+.2%}")
fig = go.Figure()
fig.add_scatter(x=m.index, y=m.p50_base, name="Base", line=dict(color=cm.GREY))
fig.add_scatter(x=m.index, y=m.p50_pmi_minus3, name="PMI -3", line=dict(color=cm.BLUE, dash="dash"))
fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Units (model P50, before rules)")
st.plotly_chart(fig, width="stretch")
st.caption("The model learned only a small PMI effect: demand here is driven mostly by each customer's own ordering "
           "pattern and seasonality. Treat this as a sensitivity check, not a macro scenario model.")
