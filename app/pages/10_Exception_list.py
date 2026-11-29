import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402

cm.page("Exception list for planners", "Optional view · SKU-regions to review first, ranked by units at stake")
sel = cm.sidebar_filters()
hist, fc = cm.apply(cm.history(), sel), cm.apply(cm.forecasts(), sel)
reg = cm.load("anomaly_register.csv")

last12 = hist[hist.Date >= "2025-11"].groupby(["SKU_ID", "Region"]).demand.sum().rename("last_12m")
next12 = fc[fc.Date <= "2027-10"].groupby(["SKU_ID", "Region"]).agg(
    next_12m=("p50", "sum"), customer=("Customer_Name", "first"), rule=("rule", lambda r: ", ".join(
        sorted({x.split(" from")[0].split(" x")[0] for x in r if x != "model"}))))
t = next12.join(last12, how="left").fillna({"last_12m": 0})
t["change"] = np.where(t.last_12m > 0, t.next_12m / t.last_12m - 1, np.nan)
recent = reg[(reg.level == "key") & (reg.date >= "2025-11") & reg.type.isin(["customer_switch", "cycle_change"])]
flags = recent.groupby(["sku", "region"]).type.agg(lambda x: ", ".join(sorted(set(x))))
t = t.join(flags.rename("recent_change").rename_axis(["SKU_ID", "Region"]), how="left")
t["reason"] = ""
t.loc[t.change.abs() >= 0.3, "reason"] += "forecast differs 30%+ from last year; "
t.loc[t.rule != "", "reason"] += t.rule + "; "
t.loc[t.recent_change.notna(), "reason"] += t.recent_change.fillna("") + "; "
t["units_at_stake"] = (t.next_12m - t.last_12m).abs()
ex = t[t.reason != ""].sort_values("units_at_stake", ascending=False).reset_index()
st.metric("SKU-regions flagged", f"{len(ex):,}")
st.dataframe(ex[["SKU_ID", "Region", "customer", "last_12m", "next_12m", "change", "reason"]].style.format(
    {"last_12m": "{:,.0f}", "next_12m": "{:,.0f}", "change": "{:+.0%}"}), hide_index=True, width="stretch",
    height=520)
st.download_button("Download exceptions (CSV)", ex.to_csv(index=False).encode(), "exceptions.csv", "text/csv")
