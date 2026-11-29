import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402

cm.page("Data health", "Issues found by the cleaning pipeline, by type and file, before vs after")
cm.sidebar_filters()
rep = cm.load("dq_report.json")
iss = cm.load("dq_issues.csv")
s = rep["summary"]

c = st.columns(4)
cm.kpi(c[0], "train.csv rows: raw -> after de-duplication", f"{s['train_rows_raw']:,} -> {s['train_rows_after_dedup']:,}")
cm.kpi(c[1], "Rows with a repaired error", f"{s['train_rows_changed']:,}")
cm.kpi(c[2], "Revenue = units x price", f"{s['revenue_reconciles_pct_before']}% -> {s['revenue_reconciles_pct_after']}%")
cm.kpi(c[3], "Months kept as missing (not zero)", f"{s['grid_missing_months']:,}")
st.caption(f"Cleaned units match the stockout file's shipped units on {s['stockout_shipped_matches_clean_units_pct']}% "
           "of overlapping months: an independent check of the repairs.")
blank = iss[iss.issue_type == "region_blank"]
lost = iss[iss.issue_type == "region_unresolved"]
if len(lost):
    kv = lost.new_value.astype(str).str.extract(r"units=([-\d.]+|nan|None); revenue=([-\d.]+|nan|None)")
    lost_units = pd.to_numeric(kv[0], errors="coerce").sum()
    lost_rev = pd.to_numeric(kv[1], errors="coerce").sum()
else:
    lost_units = lost_rev = 0
st.caption(f"Blank regions: {len(blank) + len(lost):,} rows; {len(blank):,} inferred "
           f"({', '.join(f'{n} {r}' for r, n in blank.rule.value_counts().items())}); "
           f"{len(lost):,} dropped because no region could be inferred ({lost_units:,.0f} units, ${lost_rev:,.0f}).")

sev = st.multiselect("Severity", ["error", "info"], default=["error"])
by = iss[iss.severity.isin(sev)]
counts = by[by.issue_type != "row_missing_month"].groupby(["file", "issue_type"]).size().reset_index(name="rows")
st.subheader("Issues by type and file")
fig = px.bar(counts.sort_values("rows"), x="rows", y="issue_type", color="file", orientation="h", log_x=True,
             color_discrete_sequence=px.colors.qualitative.Set2)
fig.update_layout(height=max(400, 22 * len(counts)), margin=dict(l=10, r=10, t=10, b=10), yaxis_title=None)
st.plotly_chart(fig, width="stretch")

st.subheader("Before vs after cleaning")
c1, c2 = st.columns(2)
dl = pd.DataFrame(rep["distinct_labels"]).T.rename_axis("column").reset_index()
c1.markdown("**Distinct values** (spelling variants removed)")
c1.dataframe(dl, hide_index=True, width="stretch")
bl = pd.DataFrame(rep["blanks"]).T.rename_axis("column").reset_index()
c2.markdown("**Blank values** (after: only units lost in the ERP migration stay blank, as missing)")
c2.dataframe(bl, hide_index=True, width="stretch")

st.subheader("Change log")
t = st.selectbox("Issue type", sorted(by.issue_type.unique()))
st.dataframe(by[by.issue_type == t].head(500), hide_index=True, width="stretch")
st.caption("Full log: outputs/dq_issues.csv (one line per change). Summary: outputs/dq_report.json.")
