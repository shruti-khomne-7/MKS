import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402

cm.page("Forecast & accuracy", "Prediction · forecast vs history, and how accurate the method was in the backtest")
sel = cm.sidebar_filters()
hist, fc = cm.apply(cm.history(), sel), cm.apply(cm.forecasts(), sel)
st.plotly_chart(cm.timeline_chart(hist, fc, sel, title="Forecast continues the history"), width="stretch")
rules = fc.rule.str.split(" from| x").str[0].value_counts()
st.caption("Rules applied in this selection: " + ", ".join(f"{k} ({v:,} rows)" for k, v in rules.items()))

bt = cm.load("backtest.parquet")
sm = cm.load("sku_master_clean.parquet").set_index("SKU_ID")
bt = bt.assign(Product_Family=bt.family.astype(str), Region=bt.region.astype(str), Sales_Channel=bt.channel.astype(str),
               SKU_ID=bt.sku)
bt = cm.apply(bt, {k: v for k, v in sel.items() if k != "customer"})
models = {"ma12": "12-month average", "snaive": "Seasonal naive", "cycle_rules": "Cycle-aware",
          "lgbm_rules": "LightGBM (chosen)"}
bt["h_bucket"] = pd.cut(bt.h, [0, 3, 6, 12, 19], labels=["1-3", "4-6", "7-12", "13-19"]).astype(str)


def wb(d, m):
    a = d.actual.sum()
    return pd.Series({"WAPE": np.abs(d.actual - d[m]).sum() / a if a else np.nan,
                      "Bias": (d[m].sum() - a) / a if a else np.nan})


st.subheader("Backtest: 5 rolling origins, 19-month horizon")
ov = pd.DataFrame({models[m]: wb(bt, m) for m in models}).T
st.dataframe(ov.style.format("{:.1%}"), width="stretch")

c1, c2 = st.columns(2)
fam = pd.DataFrame({f: {hb: wb(d[d.h_bucket == hb], "lgbm_rules")["WAPE"] for hb in ["1-3", "4-6", "7-12", "13-19"]}
                    for f, d in bt.groupby("family", observed=True)}).T
fig = px.imshow(fam, text_auto=".0%", color_continuous_scale="Blues", aspect="auto",
                labels=dict(x="Horizon (months)", y="", color="WAPE"))
fig.update_layout(height=380, title="WAPE by family and horizon (LightGBM)", margin=dict(l=10, r=10, t=40, b=10))
c1.plotly_chart(fig, width="stretch")
reg = bt.groupby("region", observed=True).apply(lambda d: wb(d, "lgbm_rules")).reset_index()
reg = reg.melt(id_vars="region", var_name="metric", value_name="value")
fig = px.bar(reg, x="value", y="region", color="metric", barmode="group", orientation="h",
             color_discrete_sequence=[cm.BLUE, cm.GREY])
fig.update_layout(height=380, title="WAPE and bias by region", xaxis_tickformat=".0%", margin=dict(l=10, r=10, t=40, b=10))
c2.plotly_chart(fig, width="stretch")

org = pd.DataFrame({o: {models[m]: wb(d, m)["WAPE"] for m in models} for o, d in bt.groupby("origin")}).T
fig = px.line(org, markers=True)
fig.update_layout(height=320, title="WAPE by backtest origin", yaxis_tickformat=".0%", legend_title=None,
                  margin=dict(l=10, r=10, t=40, b=10))
st.plotly_chart(fig, width="stretch")

cal = cm.load("quantile_calibration.json")
imp = cm.load("feature_importance.csv").head(12)
c1, c2 = st.columns(2)
c1.markdown(f"**P10-P90 calibration** (Mar 2025 origin, {cal['key_months']:,} key-months): "
            f"{cal['share_below_p10']:.1%} of actuals below P10 and {cal['share_above_p90']:.1%} above P90 "
            f"after scaling (raw model: {cal['raw_share_below_p10']:.1%} / {cal['raw_share_above_p90']:.1%}).")
fig = px.bar(imp.sort_values("share"), x="share", y="feature", orientation="h", color_discrete_sequence=[cm.BLUE])
fig.update_layout(height=360, title="What drives the model (share of gain)", xaxis_tickformat=".0%",
                  margin=dict(l=10, r=10, t=40, b=10))
c2.plotly_chart(fig, width="stretch")
