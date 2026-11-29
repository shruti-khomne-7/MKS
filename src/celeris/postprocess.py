"""Stage 5: business rules, launches, quantile scaling, revenue, hierarchy and the submission file.

Outputs
  outputs/forecasts.parquet          one row per test row: P10/P50/P90 units and revenue, rule applied
  outputs/forecast_hierarchy.csv     P50 and band at total, business unit, family, region levels
  outputs/launch_ramp.csv            ramp-up curve learned from past replacements
  outputs/submission.csv             Date, SKU_ID, Region, Units_Sold_Forecast
"""
import json

import numpy as np
import pandas as pd

from . import config as C

TEST_ROWS = 58219


def ramp_curve(hist, sm, n=C.HORIZON):
    """Successor demand / predecessor's 12-month average in the successor's own regions,
    by month since the successor's first sale."""
    tot = hist.groupby(["SKU_ID", "Date"]).demand.sum()
    curves = []
    for r in sm.dropna(subset=["Replaces_SKU"]).itertuples(index=False):
        if r.Launch_Date > C.HIST_END or r.SKU_ID not in tot.index.get_level_values(0):
            continue
        new = tot[r.SKU_ID]; new = new[new > 0]
        if r.Replaces_SKU not in tot.index.get_level_values(0) or new.empty:
            continue
        start = new.index[0]
        prev = [str(pd.Period(start, "M") - k) for k in range(1, 13)]
        regions = hist[(hist.SKU_ID == r.SKU_ID) & (hist.demand > 0)].Region.unique()
        old = hist[(hist.SKU_ID == r.Replaces_SKU) & hist.Region.isin(regions)].groupby("Date").demand.sum()
        base = old.reindex(prev).mean()
        if not base > 0:  # predecessor had no demand in those regions before the launch: no usable ratio
            continue
        months = [str(pd.Period(start, "M") + k) for k in range(n)]
        curves.append(tot[r.SKU_ID].reindex(months).values / base)
    if not curves:  # no usable past replacement: flat ramp at 1 (successor = predecessor level)
        return pd.DataFrame({"month": np.arange(1, n + 1), "p50": 1.0, "p10": 1.0, "p90": 1.0, "pairs": 0})
    arr = np.array(curves)
    out = pd.DataFrame({"month": np.arange(1, n + 1),
                        "p50": np.nanmedian(arr, 0), "p10": np.nanpercentile(arr, 10, 0),
                        "p90": np.nanpercentile(arr, 90, 0), "pairs": np.sum(~np.isnan(arr), 0)})
    for c in ["p50", "p10", "p90"]:  # hold the last value where history runs out; smooth from month 3; never fall back
        raw = out[c].ffill()
        sm_ = raw.rolling(3, center=True, min_periods=1).mean()
        sm_[:2] = raw[:2]
        out[c] = sm_.cummax()
    return out


def eol_taper(hist, sm):
    """Average of the last 3 months before EOL relative to the year before, for SKUs already discontinued."""
    tot = hist.groupby(["SKU_ID", "Date"]).demand.sum()
    ratios = []
    for r in sm.dropna(subset=["EOL_Date"]).itertuples(index=False):
        if r.EOL_Date > C.HIST_END or r.SKU_ID not in tot.index.get_level_values(0):
            continue
        e = pd.Period(r.EOL_Date, "M")
        last3 = tot[r.SKU_ID].reindex([str(e - k) for k in range(3)]).mean()
        before = tot[r.SKU_ID].reindex([str(e - k) for k in range(3, 15)]).mean()
        if before > 0 and np.isfinite(last3):  # skip SKUs with no demand in the year before (no denominator)
            ratios.append(last3 / before)
    if not ratios:  # nothing to learn from: no taper
        return 1.0, ratios
    return float(np.median(ratios)), ratios


def run(log=print):
    test = pd.read_csv(C.RAW / "test.csv", dtype=str, keep_default_na=False)
    sm = pd.read_parquet(C.OUT / "sku_master_clean.parquet")
    hist = pd.read_parquet(C.OUT / "demand_history.parquet")
    raw = pd.read_parquet(C.INTERIM / "raw_forecast.parquet")
    cal = json.loads((C.OUT / "quantile_calibration.json").read_text())
    eff = pd.read_csv(C.OUT / "event_effects.csv")
    smi = sm.set_index("SKU_ID")

    fc = test.merge(raw[["Date", "SKU_ID", "Region", "p10", "p50", "p90", "trailing0", "period"]],
                    on=["Date", "SKU_ID", "Region"], how="left")
    fc["rule"] = np.where(fc.p50.notna(), "model", "")
    # quantile scaling from the backtest calibration, per horizon bucket (h = 1 for Nov 2026)
    from .final import h_bucket
    hb = fc.Date.map(lambda d: h_bucket((pd.Period(d, "M") - pd.Period(C.HIST_END, "M")).n))
    fc["p10"] = fc.p10 * hb.map(lambda b: cal["factors"][b]["p10"])
    fc["p90"] = fc.p90 * hb.map(lambda b: cal["factors"][b]["p90"])

    # 1. new launches with no history: predecessor level x ramp-up curve, split by region
    ramp = ramp_curve(hist, sm)
    ramp.to_csv(C.OUT / "launch_ramp.csv", index=False)
    taper, taper_list = eol_taper(hist, sm)
    new = fc[fc.p50.isna()]
    recent = hist[hist.Date > "2025-10"]
    for sku, g in new.groupby("SKU_ID"):
        info = smi.loc[sku]
        pred = info.Replaces_SKU
        launch = pd.Period(info.Launch_Date, "M") if isinstance(info.Launch_Date, str) else pd.Period(C.FC_START, "M")
        regions = sorted(g.Region.unique())
        fam = recent[recent.Product_Family == info.Product_Family]
        fam_mix = fam.groupby("Region").demand.sum()
        # fallback level: median monthly demand of a SKU-region in the same family and region (last 12 months)
        fam_key = fam.groupby(["SKU_ID", "Region", "Date"]).demand.sum().groupby(["SKU_ID", "Region"]).mean()
        fam_reg = fam_key.groupby("Region").median()
        fallback = {r: float(fam_reg.get(r, fam_key.median() if len(fam_key) else 0.0)) for r in regions}
        level, src = {}, "family median"
        if isinstance(pred, str) and pred in smi.index and (hist.SKU_ID == pred).any():
            # predecessor's level in each of the successor's regions: history + its forecast, 12 months before
            # taper. Region-matched, because the successor sells in fewer regions than the predecessor (test.csv);
            # on the 6 past replacements this predicts successor volume about twice as well as moving the total.
            pred_eol = smi.at[pred, "EOL_Date"]
            cutoff = str(pd.Period(pred_eol, "M") - 3) if isinstance(pred_eol, str) else C.FC_END
            ph = hist[hist.SKU_ID == pred].groupby(["Region", "Date"]).demand.sum()
            pf = raw[raw.SKU_ID == pred].groupby(["Region", "Date"]).p50.sum()
            series = pd.concat([ph, pf]).sort_index()
            total = series.groupby("Date").sum()
            total_level = total[total.index <= cutoff].tail(12).mean()
            for reg in regions:
                s_ = series.xs(reg, level="Region") if reg in series.index.get_level_values("Region") else pd.Series(dtype=float)
                v = s_[s_.index <= cutoff].tail(12).mean() if len(s_) else np.nan
                if v > 0:
                    level[reg] = v
                elif total_level > 0 and fam_mix.sum() > 0:
                    # region the predecessor never sold in: family's regional share of the predecessor's total
                    level[reg] = fam_mix.get(reg, 0) / fam_mix.sum() * total_level
                else:
                    level[reg] = fallback[reg]
            src = pred
        for reg in regions:  # guard: never NaN / negative
            if not (level.get(reg, np.nan) >= 0):
                level[reg] = fallback[reg]
        for i, row in g.iterrows():
            k = (pd.Period(row.Date, "M") - launch).n + 1
            rr = ramp.iloc[min(k, len(ramp)) - 1]
            for q in ["p10", "p50", "p90"]:
                fc.at[i, q] = level[row.Region] * rr[q]
            fc.at[i, "rule"] = f"launch_ramp from {src}"
        log(f"  {sku}: level from {src}, {sum(level.values()):.0f}/month in regions {regions}")

    # 2. end of life: taper the last 3 months, zero after EOL (rule 5)
    for sku, eol in smi.EOL_Date.dropna().items():
        if eol <= C.HIST_END:
            continue
        e = pd.Period(eol, "M")
        after = (fc.SKU_ID == sku) & (fc.Date > eol)
        last3 = (fc.SKU_ID == sku) & fc.Date.isin([str(e - k) for k in range(3)])
        fc.loc[after, ["p10", "p50", "p90"]] = 0
        fc.loc[after, "rule"] = "after EOL: 0"
        fc.loc[last3, ["p10", "p50", "p90"]] *= taper
        fc.loc[last3, "rule"] = f"EOL taper x{taper:.2f}"

    # 3. lost accounts: no orders for 6+ months
    lost = (fc.trailing0 >= 6) & fc.rule.eq("model")
    fc.loc[lost, ["p10", "p50"]] = 0
    fc.loc[lost, "rule"] = "lost account: 0"

    # 4. Orion North America retooling shutdown Jul-Aug 2027 (EV-062); factor from the Nexon strike analog
    nexon = eff.loc[eff.event_id == "EV-038", "effect_pct"].iloc[0]
    factor = round(1 + nexon / 100, 2)
    cust, reg, months = C.ORION_SHUTDOWN
    orion = (fc.Customer_Name == cust) & (fc.Region == reg) & fc.Date.isin(months)
    fc.loc[orion, ["p10", "p50", "p90"]] *= factor
    fc.loc[orion, "rule"] = f"Orion shutdown x{factor}"

    # tidy quantiles
    q = np.sort(fc[["p10", "p50", "p90"]].clip(lower=0).values, axis=1)
    fc[["p10", "p50", "p90"]] = q
    fc["Units_Sold_Forecast"] = fc.p50.round().astype(int)

    # revenue: last 2026 price, +4.5% Jan 2027, +4.0% Jan 2028 (EV-059, EV-065)
    p26 = hist.dropna(subset=["Unit_Price_USD"]).sort_values("Date").groupby("SKU_ID").Unit_Price_USD.last()
    for sku in fc.SKU_ID.unique():
        if sku not in p26.index and isinstance(smi.at[sku, "Replaces_SKU"], str):
            p26[sku] = p26[smi.at[sku, "Replaces_SKU"]]
    up = fc.Date.str[:4].map({"2026": 1.0, "2027": 1 + C.PRICE_RISE["2027"],
                              "2028": (1 + C.PRICE_RISE["2027"]) * (1 + C.PRICE_RISE["2028"])})
    fc["price_usd"] = (fc.SKU_ID.map(p26) * up).round(2)
    for c in ["p10", "p50", "p90"]:
        fc[f"revenue_{c}"] = (fc[c] * fc.price_usd).round(2)
    fc["Powertrain"] = fc.SKU_ID.map(smi.Powertrain_Application)
    fc = fc.drop(columns=["trailing0", "period", "Year", "Month"])

    # submission
    sub = fc[["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]]
    validate(sub, test, smi)
    sub.to_csv(C.OUT / "submission.csv", index=False)
    fc.to_parquet(C.OUT / "forecasts.parquet", index=False)
    hierarchy(fc).to_csv(C.OUT / "forecast_hierarchy.csv", index=False)
    import hashlib
    from datetime import datetime, timezone
    summary = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
               "submission_md5": hashlib.md5((C.OUT / "submission.csv").read_bytes()).hexdigest()[:10],
               "rows": len(sub), "units_19m": int(sub.Units_Sold_Forecast.sum()),
               "revenue_19m_usd": float(fc.revenue_p50.sum()), "eol_taper": taper,
               "orion_factor": factor, "rules": fc.rule.str.split(" from| x").str[0].value_counts().to_dict()}
    (C.OUT / "forecast_summary.json").write_text(json.dumps(summary, indent=1))
    return fc, summary


LEVELS = [("total", []), ("business_unit", ["family"]), ("family", ["family"]), ("region", ["region"]),
          ("family_region", ["family", "region"])]


def aggregate_band_ratios():
    """P10/P50/P90 of actual / forecast for sums at each level, measured in the rolling backtest.

    Errors of different keys are correlated (common shocks), so the band of a sum cannot be built from key bands.
    """
    bt = pd.read_parquet(C.OUT / "backtest.parquet")
    rows = []
    for level, cols in LEVELS:
        g = bt.groupby(["origin", "date"] + cols, observed=True)[["actual", "lgbm_rules"]].sum()
        r = (g.actual / g.lgbm_rules).replace([np.inf, -np.inf], np.nan).dropna()
        rows.append(dict(level=level, q10=r.quantile(0.1), q50=r.quantile(0.5), q90=r.quantile(0.9), n=len(r)))
    return pd.DataFrame(rows)


def hierarchy(fc):
    ratios = aggregate_band_ratios()
    ratios.to_csv(C.OUT / "aggregate_band_ratios.csv", index=False)
    rq = ratios.set_index("level")
    parts = []
    for level, cols in [("total", []), ("business_unit", ["Business_Unit"]), ("family", ["Product_Family"]),
                        ("region", ["Region"]), ("family_region", ["Product_Family", "Region"])]:
        b = fc.groupby(["Date"] + cols).agg(p50=("p50", "sum"), revenue_p50=("revenue_p50", "sum")).reset_index()
        b["p10"] = b.p50 * min(rq.at[level, "q10"], 1.0)
        b["p90"] = b.p50 * max(rq.at[level, "q90"], 1.0)
        b["level"] = level
        b["node"] = b[cols].astype(str).agg(" | ".join, axis=1) if cols else "Total"
        parts.append(b[["level", "node", "Date", "p10", "p50", "p90", "revenue_p50"]])
    h = pd.concat(parts, ignore_index=True)
    # coherence check: every level adds up to the total
    tot = h[h.level == "total"].set_index("Date").p50
    for lv in ["business_unit", "family", "region", "family_region"]:
        s = h[h.level == lv].groupby("Date").p50.sum()
        assert np.allclose(s.reindex(tot.index), tot), f"{lv} does not add up"
    return h


def validate(sub, test, smi):
    assert len(sub) == TEST_ROWS == len(test)
    assert (sub[["Date", "SKU_ID", "Region"]].values == test[["Date", "SKU_ID", "Region"]].values).all()
    assert not sub.duplicated(["Date", "SKU_ID", "Region"]).any()
    assert sub.Units_Sold_Forecast.notna().all() and (sub.Units_Sold_Forecast >= 0).all()
    for sku, eol in smi.EOL_Date.dropna().items():
        assert (sub[(sub.SKU_ID == sku) & (sub.Date > eol)].Units_Sold_Forecast == 0).all()


if __name__ == "__main__":
    fc, s = run()
    print(s)
