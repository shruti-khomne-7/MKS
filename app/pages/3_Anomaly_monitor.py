import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402

cm.page("Anomaly monitor", "Training data · flagged points with type, reason and action")
sel = cm.sidebar_filters()
hist = cm.apply(cm.history(), sel)
reg = cm.load("anomaly_register.csv")
eff = cm.load("event_effects.csv")

cats = sorted(reg.category.dropna().unique())
c1, c2 = st.columns([2, 3])
pick = c1.multiselect("Category", cats, default=[c for c in cats if c in ("real_event", "structural_break")])
types = sorted(reg[reg.category.isin(pick)].type.dropna().unique())
tpick = c2.multiselect("Type", types, default=types)

k = reg[(reg.level == "key") & reg.category.isin(pick) & reg.type.isin(tpick)]
for f, col in [("family", "family"), ("sku", "sku"), ("region", "region"), ("customer", "customer")]:
    if sel.get(f):
        k = k[k[col].isin(sel[f])]
if sel.get("channel"):
    keys = hist[["SKU_ID", "Region"]].drop_duplicates()
    k = k.merge(keys, left_on=["sku", "region"], right_on=["SKU_ID", "Region"])

fig = cm.timeline_chart(hist, cm.forecasts().iloc[0:0], sel, title="Demand with flagged points")
pts = k.merge(hist.groupby(["SKU_ID", "Region", "Date"]).demand.sum().reset_index(),
              left_on=["sku", "region", "date"], right_on=["SKU_ID", "Region", "Date"], how="left")
if hist[["SKU_ID", "Region"]].drop_duplicates().shape[0] > 1:
    tot = hist.groupby("Date").demand.sum()
    pts["y"] = pts.date.map(tot)  # place markers on the aggregate line
else:
    pts["y"] = pts.demand
for t, d in pts.groupby("type"):
    fig.add_scatter(x=d.date, y=d.y, mode="markers", name=t, marker=dict(size=9, line=dict(width=1, color="white")),
                    text=d.reason, hovertemplate="%{x}: %{text}<extra>" + t + "</extra>")
st.plotly_chart(fig, width="stretch")
st.caption(f"{len(k):,} key-level flags in this selection. With many SKU-regions selected, markers sit on the total line.")

st.subheader("Register")
st.dataframe(k[["anomaly_id", "date", "sku", "region", "customer", "type", "category", "observed", "expected",
                "reason", "action"]].sort_values("date"), hide_index=True, width="stretch", height=360)

st.subheader("Calendar events: measured effect on shipments")
e = eff.copy()
fig = px.bar(e.dropna(subset=["effect_pct"]), x="effect_pct", y="event_id", color="category", orientation="h",
             hover_data=["description", "scope_value", "start"], height=900,
             color_discrete_sequence=px.colors.qualitative.Set2)
fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Effect vs neighbouring months / last year (%)")
st.plotly_chart(fig, width="stretch")
st.dataframe(e, hide_index=True, width="stretch")
