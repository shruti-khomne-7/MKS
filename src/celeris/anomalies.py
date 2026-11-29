"""Stage 2: unconstrained demand and the anomaly register.

Outputs
  outputs/demand_history.parquet  clean grid + demand (unconstrained) + demand_model (what models train on) + flags
  outputs/anomaly_register.csv    one row per flagged point or event, with type, reason and action
  outputs/event_effects.csv       measured effect of every calendar event on its scope
"""
import numpy as np
import pandas as pd

from . import config as C

UNIT_ERRORS = {
    "units_x10": "Units 10x too large; revenue implied the true count",
    "units_x100": "Units 100x too large; revenue implied the true count",
    "units_div10": "Units 10x too small; revenue implied the true count",
    "units_negative": "Negative units with negative revenue: sign error",
    "pack_of_10_units": "India Jul-Dec 2021 recorded in packs of 10",
    "units_mismatch_other": "Units and revenue disagree; kept the value nearer the key's level",
    "units_missing_from_revenue": "Blank units rebuilt from revenue / price",
    "erp_migration_not_migrated": "EV-033 ERP migration: units and revenue lost",
    "restatement": "Row reloaded with different units; latest load kept",
    "currency_eur": "Europe Jan-Mar 2022 priced in EUR; converted to USD",
}


def _wide(df, col):
    return df.pivot_table(index=["SKU_ID", "Region"], columns="Date", values=col, aggfunc="first", dropna=False)


def run():
    g = pd.read_parquet(C.OUT / "clean_history.parquet")
    so = pd.read_parquet(C.OUT / "stockouts_clean.parquet")
    sm = pd.read_parquet(C.OUT / "sku_master_clean.parquet")
    ev = pd.read_parquet(C.OUT / "events_clean.parquet")
    issues = pd.read_csv(C.OUT / "dq_issues.csv", dtype=str)
    rows = pd.read_parquet(C.INTERIM / "train_rows.parquet", columns=["Record_ID", "Date", "SKU_ID", "Region",
                                                                        "Customer_Name", "Product_Family", "Sales_Channel"])
    reg = []  # register rows

    g = g.sort_values(["SKU_ID", "Region", "Date"]).reset_index(drop=True)
    g["demand"] = g.Units_Sold.astype(float)
    g["demand_source"] = np.where(g.is_missing, "missing", "shipped")

    # ---- 1. listed stockouts: demand = requested; next month: remove the carried backorder
    so_k = so.set_index(["Date", "SKU_ID", "Region"])
    idx = pd.MultiIndex.from_frame(g[["Date", "SKU_ID", "Region"]])
    listed = idx.isin(so_k.index)
    g.loc[listed, "demand"] = so_k.reindex(idx[listed]).Requested_Units.values
    g.loc[listed, "demand_source"] = "stockout_requested"
    nxt = so.copy()
    nxt["Date"] = (pd.PeriodIndex(nxt.Date, freq="M") + 1).astype(str)
    nxt = nxt[nxt.Backordered_Units > 0].set_index(["Date", "SKU_ID", "Region"])
    spill = idx.isin(nxt.index) & ~listed & g.demand.notna().values
    bo = nxt.reindex(idx[spill]).Backordered_Units.values
    g.loc[spill, "demand"] = np.maximum(g.loc[spill, "demand"].values - bo, 0)
    g.loc[spill, "demand_source"] = "backorder_removed"
    for r in so.itertuples(index=False):
        reg.append(dict(level="key", date=r.Date, sku=r.SKU_ID, region=r.Region, type="stockout_listed",
                        category="stockout", detector="inventory_stockouts.csv", observed=r.Shipped_Units,
                        expected=r.Requested_Units, reason=f"{r.Reason}; fill rate {r.Fill_Rate_Pct}%",
                        evidence="inventory_stockouts.csv", action="demand = requested units",
                        units_impact=r.Requested_Units - r.Shipped_Units))

    # ---- 2. chip shortage months missing from the stockout file (Electrical Assemblies)
    ela = g.SKU_ID.str.startswith("ELA") & g.Date.between(*C.CHIP_SHORTAGE) & ~listed & g.demand.notna()
    s_ela = so[so.SKU_ID.str.startswith("ELA") & so.Date.between(*C.CHIP_SHORTAGE)]
    upl = s_ela.groupby(["Date", "Region"]).apply(lambda x: x.Requested_Units.sum() / max(x.Shipped_Units.sum(), 1))
    upl_m = s_ela.groupby("Date").apply(lambda x: x.Requested_Units.sum() / max(x.Shipped_Units.sum(), 1))
    f = [upl.get((d, r), upl_m.get(d, 1.0)) for d, r in zip(g.Date[ela], g.Region[ela])]
    est = np.round(g.loc[ela, "demand"].values * np.array(f))
    for (d, s, r, ship), e in zip(g.loc[ela, ["Date", "SKU_ID", "Region", "demand"]].itertuples(index=False), est):
        if e > ship:
            reg.append(dict(level="key", date=d, sku=s, region=r, type="stockout_estimated", category="stockout",
                            detector="EV-019 window, not in stockout file", observed=ship, expected=e,
                            reason="Chip shortage: listed Electrical keys in this month/region shipped "
                                   f"{ship and e / ship:.2f}x less than requested",
                            evidence="EV-019", action="demand = shipped x uplift (estimated)", units_impact=e - ship))
    g.loc[ela, "demand"] = est
    g.loc[ela, "demand_source"] = "shortage_estimated"

    # ---- 3. errors already fixed by cleaning (only those that changed units or revenue)
    e = issues[(issues.file == "train.csv") & issues.issue_type.isin(UNIT_ERRORS)]
    e = e.merge(rows, left_on="record_id", right_on="Record_ID", how="inner")
    for r in e.itertuples(index=False):
        reg.append(dict(level="key", date=r.Date, sku=r.SKU_ID, region=r.Region, customer=r.Customer_Name,
                        type=r.issue_type, category="error_fixed", detector="clean.repair_row / dedupe",
                        observed=r.old_value, expected=r.new_value, reason=UNIT_ERRORS[r.issue_type],
                        evidence="dq_issues.csv", action="fixed in cleaning", units_impact=None))

    # ---- 4. one-off large orders (real: revenue reconciles) -> keep, cap for training
    g["med12"] = g.groupby(["SKU_ID", "Region"]).demand.transform(
        lambda x: x.where(x > 0).shift(1).rolling(12, min_periods=4).median())
    spike = (g.demand >= 5 * g.med12) & (g.demand >= 20)
    for r in g[spike].itertuples(index=False):
        reg.append(dict(level="key", date=r.Date, sku=r.SKU_ID, region=r.Region, customer=r.Customer_Name,
                        type="one_off_order", category="real_event", detector="demand >= 5x trailing 12-month median",
                        observed=r.demand, expected=round(r.med12, 1),
                        reason="Large order; revenue reconciles with units, so it is real",
                        evidence="units x price = revenue", action="kept in history; capped at 3x median for training",
                        units_impact=r.demand - 3 * r.med12))

    # ---- 5. customer switches, lost accounts, ordering-cycle changes
    first_c = g[~g.is_missing].groupby(["SKU_ID", "Region"])
    for (s, r), x in first_c:
        x = x.sort_values("Date")
        ch = x[x.Customer_Name != x.Customer_Name.shift()].iloc[1:]
        for d, c in zip(ch.Date, ch.Customer_Name):
            before = x[x.Date < d].demand.tail(12).mean(); after = x[x.Date >= d].demand.head(12).mean()
            reg.append(dict(level="key", date=d, sku=s, region=r, customer=c, type="customer_switch",
                            category="structural_break", detector="Customer_Name changes on the key",
                            observed=round(after, 1), expected=round(before, 1),
                            reason=f"Account moved to {c}; 12-month mean {before:.0f} -> {after:.0f}",
                            evidence="train.csv Customer_Name", action="forecast from post-switch history",
                            units_impact=None))
        vals = x.demand.dropna().values
        tz = 0
        for v in vals[::-1]:
            if v == 0:
                tz += 1
            else:
                break
        if tz >= 6:
            reg.append(dict(level="key", date=x.Date.iloc[-tz], sku=s, region=r, customer=x.Customer_Name.iloc[-1],
                            type="lost_account", category="structural_break", detector=">= 6 trailing zero months",
                            observed=0, expected=round(np.nanmean(vals[:-tz][-12:]), 1),
                            reason=f"No orders for the last {tz} months",
                            evidence="clean history", action="forecast 0", units_impact=None))
    cyc = cycle_changes(g)
    reg.extend(cyc)

    # ---- 6. aggregate events: measured effect + register
    eff = event_effects(g, ev)
    eff.to_csv(C.OUT / "event_effects.csv", index=False)
    for r in eff.itertuples(index=False):
        reg.append(dict(level=r.scope_type.lower(), date=r.start, end_date=r.end, scope=r.scope_value,
                        type=r.event_type.lower().replace(" ", "_"), category=r.category, detector="events_calendar.csv",
                        observed=r.scope_units, expected=r.baseline_units,
                        reason=f"{r.description} (measured effect on shipments: " + (f"{r.effect_pct:+.0f}%)" if r.effect_pct == r.effect_pct and r.effect_pct is not None else "n/a)"),
                        evidence=r.event_id, action=r.action, units_impact=r.scope_units - r.baseline_units))
    # pull-forward test: December vs Oct-Nov average, every year
    tot = g.groupby("Date").demand.sum()
    for y in range(2019, 2026):
        dec = tot[f"{y}-12"] / tot[[f"{y}-10", f"{y}-11"]].mean()
        jan = tot[f"{y + 1}-01"] / tot[[f"{y + 1}-02", f"{y + 1}-03"]].mean()
        if dec > 1.0 and jan < 0.95:
            reg.append(dict(level="global", date=f"{y}-12", end_date=f"{y + 1}-01", scope="All", type="pull_forward",
                            category="real_event", detector="Dec / avg(Oct,Nov) and Jan / avg(Feb,Mar)",
                            observed=round(dec, 3), expected=0.9,
                            reason=f"Early buying before the Jan {y + 1} price rise: Dec at {dec:.0%} of Oct-Nov, "
                                   f"Jan at {jan:.0%} of Feb-Mar",
                            evidence="EV-030, EV-031", action="excluded Dec and Jan from training", units_impact=None))
    # master data vs transactions
    first_sale = g[g.demand > 0].groupby("SKU_ID").Date.min()
    for r in sm.itertuples(index=False):
        fs = first_sale.get(r.SKU_ID)
        if fs is not None and r.Launch_Date > "2019-01" and fs < r.Launch_Date:
            reg.append(dict(level="sku", date=fs, sku=r.SKU_ID, type="master_vs_transactions",
                            category="master_data", detector="first sale vs Launch_Date",
                            observed=fs, expected=r.Launch_Date,
                            reason=f"Sold from {fs}, master says launch {r.Launch_Date}",
                            evidence="sku_master.csv", action="kept the sales; flagged master", units_impact=None))
    bu = issues[issues.issue_type == "master_wrong_business_unit"]
    for r in bu.itertuples(index=False):
        reg.append(dict(level="sku", sku=r.record_id, type="master_vs_transactions", category="master_data",
                        detector="family -> business unit rule", observed=r.old_value, expected=r.new_value,
                        reason="Master business unit contradicts the family and all transactions",
                        evidence="sku_master.csv", action="fixed master", units_impact=None))

    # ---- 7. series the models train on
    g["demand_model"] = model_series(g)
    g = g.drop(columns=["med12"])
    g.to_parquet(C.OUT / "demand_history.parquet", index=False)

    R = pd.DataFrame(reg)
    keyinfo = g.drop_duplicates(["SKU_ID", "Region"]).set_index(["SKU_ID", "Region"])
    fam = sm.set_index("SKU_ID").Product_Family
    R["family"] = R.sku.map(fam)
    miss_c = R.customer.isna() & R.sku.notna() & R.region.notna() if "customer" in R else None
    if miss_c is not None:
        R.loc[miss_c, "customer"] = [keyinfo.Customer_Name.get((s, r)) for s, r in zip(R.sku[miss_c], R.region[miss_c])]
    R.insert(0, "anomaly_id", [f"AN-{i:05d}" for i in range(1, len(R) + 1)])
    cols = ["anomaly_id", "level", "date", "end_date", "sku", "region", "customer", "family", "scope", "type",
            "category", "detector", "observed", "expected", "reason", "evidence", "action", "units_impact"]
    R = R.reindex(columns=cols)
    R.to_csv(C.OUT / "anomaly_register.csv", index=False)
    return g, R


def cycle_changes(g):
    """Dominant ordering cycle (1, 2 or 3 months) per key per calendar year; register each change."""
    out = []
    w = _wide(g, "demand")
    months = list(w.columns)
    years = sorted({m[:4] for m in months})
    per = {}
    for y in years:
        cols = [m for m in months if m.startswith(y)]
        per[y] = w[cols].apply(period_of, axis=1)
    P = pd.DataFrame(per)
    for k, row in P.iterrows():
        vals = row.dropna()
        prev = None
        for y, p in vals.items():
            if prev is not None and p != prev[1]:
                out.append(dict(level="key", date=f"{y}-01", sku=k[0], region=k[1], type="cycle_change",
                                category="structural_break", detector="most common gap between order months, per year",
                                observed=int(p), expected=int(prev[1]),
                                reason=f"Ordering cycle changed from every {int(prev[1])} to every {int(p)} month(s)",
                                evidence="clean history", action="forecast from the latest cycle", units_impact=None))
            prev = (y, p)
    P.to_parquet(C.INTERIM / "cycle_by_year.parquet")
    return out


def period_of(row):
    s = row.dropna()
    if len(s) < 8:
        return np.nan
    nz = (s > 0).values
    if 1 - nz.mean() < 0.2:
        return 1
    pos = np.where(nz)[0]
    if len(pos) < 3:
        return np.nan
    gaps = np.diff(pos)
    p = int(pd.Series(gaps).mode().iloc[0])
    return p if p in (1, 2, 3) else np.nan


def event_effects(g, ev):
    """Measured effect of each event on shipped units in its scope.

    Short events (<= 3 months): the span's level vs the months either side of it, compared with the same
    ratio in other years (one-offs) or not (holidays, which recur), and relative to the rest of the business.
    Long events: the span vs the same months a year earlier, relative to the rest of the business.
    """
    tot = g.groupby("Date").Units_Sold.sum()
    months = sorted(g.Date.unique())
    P = lambda m, k: str(pd.Period(m, "M") + k)

    def ratio(series, span):
        a, b = P(span[0], -1), P(span[-1], 1)
        if a not in series.index or b not in series.index:
            return np.nan
        den = (series[a] + series[b]) / 2
        return series.reindex(span).mean() / den if den > 0 else np.nan

    def seasonal_norm(series, span):
        vals = [ratio(series, [P(m, 12 * k) for m in span]) for k in (-3, -2, -1, 1, 2, 3)]
        vals = [v for v in vals if v == v]
        return np.median(vals) if vals else np.nan

    res = []
    for r in ev.itertuples(index=False):
        if r.start_month > C.HIST_END:
            continue
        span = [m for m in months if r.start_month <= m <= min(r.end_month, C.HIST_END)]
        if not span:
            continue
        if r.Scope_Type == "Global":
            mask = pd.Series(True, index=g.index)
        elif r.Scope_Type == "Region":
            mask = g.Region == r.Scope_Value
        elif r.Scope_Type == "Product_Family":
            mask = g.Product_Family == r.Scope_Value
        elif r.Scope_Type == "Channel":
            mask = g.Sales_Channel == r.Scope_Value
        else:
            mask = (g.Customer_Name == r.scope_customer) & (g.Region == r.scope_region)
        sc = g[mask].groupby("Date").Units_Sold.sum()
        rest = None if r.Scope_Type == "Global" else tot - sc.reindex(tot.index).fillna(0)
        holiday = r.Event_Type == "Holiday"
        if r.Event_Type == "Market Entry":
            eff = np.nan
        elif len(span) <= 3:
            e = ratio(sc, span) / (1.0 if holiday else seasonal_norm(sc, span))
            if rest is not None:
                e = e / (ratio(rest, span) / (1.0 if holiday else seasonal_norm(rest, span)))
            eff = 100 * (e - 1)
        else:
            prev = [P(m, -12) for m in span]
            if all(m in sc.index for m in prev):
                e = sc.reindex(span).sum() / sc.reindex(prev).sum()
                if rest is not None:
                    e = e / (rest.reindex(span).sum() / rest.reindex(prev).sum())
                eff = 100 * (e - 1)
            else:
                eff = np.nan
        cur = sc.reindex(span).sum()
        base = cur / (1 + eff / 100) if eff == eff else np.nan
        demand_types = {"Disruption", "Supply Constraint", "Customer Event", "Logistics", "Holiday", "Market Entry"}
        if r.Event_Type in ("Price Change", "Announcement"):
            cat, act = "price", "revenue only; pull-forward tested separately"
        elif "ERP migration" in r.Description:
            cat, act = "data_error", "380 rows lost in migration -> kept as missing, not zero"
        elif r.Event_Type in demand_types:
            cat, act = "real_event", _action(r)
        else:
            cat = "no_effect_expected"
            act = "no adjustment: " + ("no measurable effect" if abs(eff) < 5 else "effect within normal variation")
        res.append(dict(event_id=r.Event_ID, event_type=r.Event_Type, scope_type=r.Scope_Type,
                        scope_value=r.Scope_Value, start=span[0], end=span[-1], months=len(span),
                        description=r.Description, scope_units=round(cur),
                        baseline_units=round(base) if base == base else None,
                        effect_pct=round(eff, 1) if eff == eff else None, category=cat, action=act))
    return pd.DataFrame(res)


def _action(r):
    d = r.Description.lower()
    if "covid" in d:
        return "excluded from training"
    if "semiconductor" in d:
        return "demand rebuilt from requested units"
    if "strike" in d:
        return "excluded from training (one-off)"
    if "red sea" in d:
        return "smoothed across the 3 months"
    if "second indian assembly line" in d:
        return "level shift kept; model uses post-Sep 2025 level"
    if "opens" in d:
        return "region age feature"
    return "seasonal feature"


def model_series(g):
    """Demand as the models should see it: one-offs capped, one-off disruptions removed."""
    d = g.demand.copy()
    cap = 3 * g.med12
    d = np.where((g.med12 > 0) & (d > cap), cap, d)
    d = pd.Series(d, index=g.index)
    d[g.Date.between("2020-03", "2020-08")] = np.nan                      # COVID
    d[g.Date.isin(["2022-12", "2023-01"])] = np.nan                       # pull-forward before the 9% rise
    d[(g.Customer_Name == "Nexon Motor Group") & (g.Region == "Europe") & g.Date.isin(["2023-10", "2023-11"])] = np.nan
    rs = (g.Sales_Channel == "Export") & g.Date.between("2024-01", "2024-03")  # Red Sea: smooth timing
    d[rs] = d[rs].groupby([g.SKU_ID[rs], g.Region[rs]]).transform("mean").round()
    return d


if __name__ == "__main__":
    g, R = run()
    print(R.groupby(["category", "type"]).size())
