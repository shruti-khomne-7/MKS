import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402

cm.page("Executive overview", "Units and revenue from history into the forecast on one timeline, the mix, and the headline 19-month forecast")
sel = cm.sidebar_filters()
hist, fc = cm.apply(cm.history(), sel), cm.apply(cm.forecasts(), sel)
met = cm.load("backtest_metrics.csv")

# headline numbers
last19 = hist[hist.Date >= "2025-04"]
units_f, units_h = fc.p50.sum(), last19.demand.sum()
rev_f, rev_h = fc.revenue_p50.sum(), last19.Revenue_USD.sum()
w = met[(met.segment == "overall") & (met.model == "lgbm_rules")].wape.iloc[0]
c = st.columns(4)
cm.kpi(c[0], "19-month units (P50)", cm.fmt(units_f),
       help="Sum of P50 forecasts for the 19 forecast months")
cm.kpi(c[1], "Forecast revenue (P50)", cm.fmt(rev_f, "$"), help="Units x 2026 price, +4.5% Jan 2027, +4.0% Jan 2028")
cm.kpi(c[2], "vs last 19 months", f"{units_f / units_h - 1:+.1%}" if units_h else "n/a",
       help="Forecast units vs unconstrained demand Apr 2025 to Oct 2026")
cm.kpi(c[3], "Backtest WAPE", f"{w:.1%}", help="Global LightGBM with business rules, 19-month horizon")

value = st.radio("Show", ["units", "revenue"], horizontal=True)
st.plotly_chart(cm.timeline_chart(hist, fc, sel, value=value), width="stretch")

st.subheader("Mix by family, region and channel")
dim = st.radio("Split by", ["Product_Family", "Region", "Sales_Channel"], horizontal=True,
               format_func=lambda s: s.replace("_", " "))
h12 = hist[hist.Date >= "2025-11"].groupby(dim).demand.sum().rename("Last 12 months (history)")
f12 = fc[fc.Date <= "2027-10"].groupby(dim).p50.sum().rename("Next 12 months (forecast)")
mix = (h12.to_frame().join(f12, how="outer").fillna(0))
share = (mix / mix.sum()).reset_index().melt(id_vars=dim, var_name="period", value_name="share")
fig = px.bar(share, x="share", y=dim, color="period", barmode="group", orientation="h",
             color_discrete_sequence=[cm.GREY, cm.BLUE])
fig.update_layout(height=360, xaxis_tickformat=".0%", margin=dict(l=10, r=10, t=10, b=10), legend_title=None)
st.plotly_chart(fig, width="stretch")

st.subheader("Headline 19-month forecast")
tab = fc.groupby(dim).agg(units_p10=("p10", "sum"), units_p50=("p50", "sum"), units_p90=("p90", "sum"),
                          revenue_p50=("revenue_p50", "sum")).sort_values("units_p50", ascending=False)
st.dataframe(tab.style.format({"units_p10": "{:,.0f}", "units_p50": "{:,.0f}", "units_p90": "{:,.0f}",
                               "revenue_p50": "${:,.0f}"}), width="stretch")
st.caption("Sums of SKU-level P10 and P90 overstate the range of a total; the chart above uses ranges measured on "
           "totals in the backtest.")
