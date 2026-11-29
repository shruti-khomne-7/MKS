import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402

cm.page("Macro lead/lag", "Optional view · which indicator leads which family, and by how many months")
sel = cm.sidebar_filters()
ll = cm.load("macro_leadlag.csv")
stab = cm.load("macro_leadlag_stability.csv")
fams = sorted(ll.family.unique())
fam = st.selectbox("Product family", fams, index=fams.index(sel["family"][0]) if sel.get("family") else 0)
d = ll[ll.family == fam].pivot(index="indicator", columns="lag", values="corr")
fig = px.imshow(d, text_auto=".2f", color_continuous_scale="RdBu", zmin=-1, zmax=1, aspect="auto",
                labels=dict(x="Indicator leads demand by (months)", y="", color="Correlation"))
fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig, width="stretch")
st.caption("Correlation of the family's year-on-year demand growth with each indicator's 12-month change, shifted "
           "by 0-12 months. COVID and its rebound (Mar 2020 to Aug 2021) are excluded.")
st.subheader("Is the lag stable over time?")
st.dataframe(stab[stab.family == fam].pivot(index="indicator", columns="window", values="best_lag"),
             width="stretch")
st.caption("Best lag per window. A lag that moves between windows is not a reliable driver; the model gives macro "
           "indicators little weight for this reason (see Forecast & accuracy).")
