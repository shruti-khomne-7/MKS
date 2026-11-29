import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402

cm.page("Data download", "Optional view · every pipeline output, filtered by the sidebar where it has those columns")
sel = cm.sidebar_filters()
files = {
    "Forecasts (P10/P50/P90, revenue, rule applied)": "forecasts.parquet",
    "Submission file": "submission.csv",
    "Clean history with unconstrained demand": "demand_history.parquet",
    "Anomaly register": "anomaly_register.csv",
    "Data-quality issues (one line per change)": "dq_issues.csv",
    "Backtest metrics": "backtest_metrics.csv",
    "Forecast hierarchy (total, BU, family, region)": "forecast_hierarchy.csv",
    "Event effects": "event_effects.csv",
}
for label, name in files.items():
    df = cm.load(name)
    if name not in ("submission.csv", "forecast_hierarchy.csv", "backtest_metrics.csv", "event_effects.csv"):
        df = cm.apply(df, sel)
    c1, c2 = st.columns([3, 1])
    c1.write(f"**{label}** · {name} · {len(df):,} rows")
    c2.download_button("Download CSV", df.to_csv(index=False).encode(), name.split(".")[0] + ".csv", "text/csv",
                       key=name)
