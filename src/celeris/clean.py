"""Stage 1: clean every input file.

Outputs
  data/interim/train_rows.parquet   one repaired row per Date x SKU x Region (row level, with flags)
  outputs/clean_history.parquet     full monthly grid per key with is_missing flags (shipped units)
  outputs/sku_master_clean.parquet, macro_clean.parquet, stockouts_clean.parquet, events_clean.parquet
  outputs/dq_issues.csv             one line per change
  outputs/dq_report.json            totals by file and issue, before/after metrics
"""
import json
import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from . import config as C
from .dq import ChangeLog, profile

MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
TRAIN = "train.csv"


# ---------------------------------------------------------------- small, testable rules
def parse_date(s: str):
    """Return (YYYY-MM, issue) for any of the 7 formats found in train.csv; issue is None if already standard."""
    s0 = s.strip()
    m = re.fullmatch(r"(\d{4})-(\d{2})", s0)
    if m:
        ym, issue = f"{m[1]}-{m[2]}", None
    elif (m := re.fullmatch(r"(\d{4})[-/](\d{2})(?:[-/]\d{2})?", s0)):
        ym, issue = f"{m[1]}-{m[2]}", "date_format"
    elif (m := re.fullmatch(r"(\d{2})[-/](\d{4})", s0)):
        ym, issue = f"{m[2]}-{m[1]}", "date_format"
    elif (m := re.fullmatch(r"([A-Za-z]{3})[ -](\d{4})", s0)):
        ym, issue = f"{m[2]}-{MONTHS[m[1].lower()]:02d}", "date_format"
    else:
        return None, "date_unparseable"
    if ym[:4] == "2062":  # digit swap of 2026; impossible year, Year column says 2026
        return "2026" + ym[4:], "date_year_typo"
    return ym, issue


def normalise_sku(s: str):
    s0 = s.strip().upper().replace("_", "-")
    m = re.fullmatch(r"([A-Z]{3})-?(\d{1,3})", s0)
    if not m:
        return None
    return f"{m[1]}-{int(m[2]):03d}"


def map_region(s: str):
    return C.REGION_MAP.get(s.strip().lower()) if s.strip() else None


def map_channel(s: str):
    return C.CHANNEL_MAP.get(re.sub(r"[^a-z0-9]", "", s.lower()))


def _cust_key(s: str) -> str:
    s = re.sub(r"\binc\.?\s*$", "", s.strip(), flags=re.I)
    return re.sub(r"\s+", " ", s).strip().lower()


def canon_customer(s: str, canon: list):
    """Fuzzy-match a customer spelling to the canonical list. Returns (name, score)."""
    key = _cust_key(s)
    choices = [c.lower() for c in canon]
    best = process.extractOne(key, choices, scorer=fuzz.ratio)
    nospace = process.extractOne(key.replace(" ", ""), [c.replace(" ", "") for c in choices], scorer=fuzz.ratio)
    if nospace[1] > best[1]:
        best = nospace
    return canon[best[2]], float(best[1])


def to_num(s: str):
    s0 = s.replace(",", "").strip()
    if s0 in ("", "-"):
        return np.nan
    try:
        return float(s0)
    except ValueError:
        return np.nan


# ---------------------------------------------------------------- stage
def run(log: ChangeLog | None = None) -> dict:
    C.ensure_dirs()
    log = log or ChangeLog()
    read = lambda f: pd.read_csv(C.RAW / f, dtype=str, keep_default_na=False)
    tr, te, sm = read(TRAIN), read("test.csv"), read("sku_master.csv")
    mac, so, ev = read("macro_indicators.csv"), read("inventory_stockouts.csv"), read("events_calendar.csv")
    before = {f: profile(d) for f, d in [(TRAIN, tr), ("macro_indicators.csv", mac), ("sku_master.csv", sm),
                                         ("inventory_stockouts.csv", so), ("events_calendar.csv", ev)]}
    raw_rows = len(tr)
    raw_reconcile = _reconcile_share(tr)

    sm = clean_master(sm, log)
    tr = dedupe(tr, log)
    tr = standardise_keys(tr, te, sm, log)
    tr = fill_blank_regions(tr, log)
    tr = repair_numbers(tr, sm, log)
    assert not tr.duplicated(["Date", "SKU_ID", "Region"]).any(), "grain violated"
    so_c = clean_stockouts(so, log)
    grid = build_grid(tr, sm, so_c, log)
    mac_c = clean_macro(mac, log)
    ev_c = clean_events(ev, log)

    tr.to_parquet(C.INTERIM / "train_rows.parquet", index=False)
    grid.to_parquet(C.OUT / "clean_history.parquet", index=False)
    sm.to_parquet(C.OUT / "sku_master_clean.parquet", index=False)
    mac_c.to_parquet(C.OUT / "macro_clean.parquet", index=False)
    so_c.to_parquet(C.OUT / "stockouts_clean.parquet", index=False)
    ev_c.to_parquet(C.OUT / "events_clean.parquet", index=False)

    issues = log.frame()
    issues.to_csv(C.OUT / "dq_issues.csv", index=False)
    after_tr = tr[["Date", "SKU_ID", "Region", "Customer_Name", "Sales_Channel", "Product_Family",
                   "Units_Sold", "Unit_Price_USD", "Revenue_USD"]].astype(str)
    report = {
        "summary": {
            "train_rows_raw": raw_rows,
            "train_rows_after_dedup": int(len(tr)),
            "grid_rows": int(len(grid)),
            "grid_missing_months": int(grid.is_missing.sum()),
            "keys": int(grid[["SKU_ID", "Region"]].drop_duplicates().shape[0]),
            "revenue_reconciles_pct_before": raw_reconcile,
            "revenue_reconciles_pct_after": round(100 * float(np.isclose(
                tr.Revenue_USD, tr.Units_Sold * tr.Unit_Price_USD, atol=0.01)[tr.Units_Sold.notna()].mean()), 2),
            "stockout_shipped_matches_clean_units_pct": _stockout_match(grid, so_c),
            "train_rows_changed": int(issues.loc[(issues.file == TRAIN) & (issues.severity == "error")
                                                 & issues.record_id.str.startswith("CEL-"), "record_id"].nunique()),
        },
        "issues_by_type": issues.groupby(["file", "issue_type", "severity"]).size()
            .reset_index(name="rows").to_dict(orient="records"),
        "distinct_labels": {
            col: {"before": before[TRAIN]["columns"][col]["distinct"], "after": int(after_tr[col].nunique())}
            for col in ["Date", "SKU_ID", "Region", "Customer_Name", "Sales_Channel", "Product_Family"]},
        "blanks": {
            col: {"before": before[TRAIN]["columns"][col]["blanks"],
                  "after": int(tr[col].isna().sum()) if col in tr else 0}
            for col in ["Region", "Product_Family", "SKU_Description", "Units_Sold", "Revenue_USD"]},
        "profile_before": before,
    }
    (C.OUT / "dq_report.json").write_text(json.dumps(report, indent=1, default=str))
    return report


def _stockout_match(grid, so):
    m = so.merge(grid, on=["Date", "SKU_ID", "Region"], how="inner")
    m = m[m.Units_Sold.notna()]
    return round(100 * float((m.Shipped_Units == m.Units_Sold).mean()), 2)


def _reconcile_share(tr):
    u = tr.Units_Sold.map(to_num); p = tr.Unit_Price_USD.map(to_num); r = tr.Revenue_USD.map(to_num)
    ok = np.isclose(r, u * p, rtol=1e-3, atol=0.05)
    return round(100 * float(ok.mean()), 2)


def clean_master(sm, log):
    sm = sm.copy()
    for i, r in sm.iterrows():
        bu = C.FAMILY_BU[r.Product_Family]
        if r.Business_Unit != bu:
            log.add("sku_master.csv", "Business_Unit", "master_wrong_business_unit", r.SKU_ID,
                    r.Business_Unit, bu, "each family belongs to exactly one business unit")
            sm.at[i, "Business_Unit"] = bu
    for c in ["EOL_Date", "Replaces_SKU"]:
        sm[c] = sm[c].replace("", None)
    return sm


def dedupe(tr, log):
    tr = tr.sort_values("Load_Timestamp", kind="stable")
    dup = tr[tr.Record_ID.duplicated(keep="last")]
    keep = tr.drop_duplicates("Record_ID", keep="last")
    latest = keep.set_index("Record_ID")
    for rid, old_units, ts in zip(dup.Record_ID, dup.Units_Sold, dup.Load_Timestamp):
        new_units = latest.at[rid, "Units_Sold"]
        kind = "restatement" if old_units != new_units else "duplicate_load"
        log.add(TRAIN, "Record_ID", kind, rid, f"units={old_units} @ {ts}", f"units={new_units}",
                "rule 2: keep latest Load_Timestamp")
    return keep.reset_index(drop=True)


def standardise_keys(tr, te, sm, log):
    tr = tr.copy()
    # Date
    parsed = tr.Date.map(parse_date)
    ym = parsed.map(lambda x: x[0]); issue = parsed.map(lambda x: x[1])
    for rid, old, new, iss in zip(tr.Record_ID, tr.Date, ym, issue):
        if isinstance(iss, str):
            log.add(TRAIN, "Date", iss, rid, old, new, "parse to YYYY-MM; 2062 is a digit swap of 2026")
    tr["Date"] = ym
    ymm = tr.Year + "-" + tr.Month.str.zfill(2)
    bad = ymm != tr.Date
    for rid, old, new in zip(tr.Record_ID[bad], ymm[bad], tr.Date[bad]):
        log.add(TRAIN, "Year/Month", "year_month_disagree_with_date", rid, old, new, "rule 1: Date is authoritative")
    tr["Year"] = tr.Date.str[:4].astype(int); tr["Month"] = tr.Date.str[5:].astype(int)
    # SKU
    sku = tr.SKU_ID.map(normalise_sku)
    ch = sku != tr.SKU_ID
    for rid, old, new in zip(tr.Record_ID[ch], tr.SKU_ID[ch], sku[ch]):
        log.add(TRAIN, "SKU_ID", "sku_format", rid, old, new, "upper, trim, '_'->'-', zero-pad")
    tr["SKU_ID"] = sku
    # Region
    reg = tr.Region.map(map_region)
    ch = reg.notna() & (reg != tr.Region)
    for rid, old, new in zip(tr.Record_ID[ch], tr.Region[ch], reg[ch]):
        log.add(TRAIN, "Region", "region_label", rid, old, new, "map spelling to the 6 regions")
    tr["Region"] = reg
    # Channel
    chn = tr.Sales_Channel.map(map_channel)
    assert chn.notna().all(), "unmapped channel"
    ch = chn != tr.Sales_Channel
    for rid, old, new in zip(tr.Record_ID[ch], tr.Sales_Channel[ch], chn[ch]):
        log.add(TRAIN, "Sales_Channel", "channel_label", rid, old, new, "map spelling to the 4 channels")
    tr["Sales_Channel"] = chn
    # Customer
    canon = sorted(te.Customer_Name.unique())
    cmap = {c: canon_customer(c, canon) for c in tr.Customer_Name.unique()}
    assert min(v[1] for v in cmap.values()) >= 90, "low-confidence customer match"
    cust = tr.Customer_Name.map(lambda c: cmap[c][0])
    ch = cust != tr.Customer_Name
    for rid, old, new in zip(tr.Record_ID[ch], tr.Customer_Name[ch], cust[ch]):
        log.add(TRAIN, "Customer_Name", "customer_spelling", rid, old, new,
                f"fuzzy match to test.csv names (score {cmap[old][1]:.0f})")
    tr["Customer_Name"] = cust
    # Family, BU, description from the (fixed) master
    m = sm.set_index("SKU_ID")
    for col, issue in [("Product_Family", "family_blank"), ("SKU_Description", "description_blank"),
                       ("Business_Unit", "business_unit_mismatch")]:
        truth = tr.SKU_ID.map(m[col])
        ch = tr[col] != truth
        for rid, old, new in zip(tr.Record_ID[ch], tr[col][ch], truth[ch]):
            kind = issue if old.strip() == "" or issue == "business_unit_mismatch" else col.lower() + "_mismatch"
            log.add(TRAIN, col, kind, rid, old, new, "take from sku_master")
        tr[col] = truth
    tr["rid"] = tr.Record_ID.str[4:].astype(int)
    return tr


def fill_blank_regions(tr, log):
    tr = tr.copy()
    regions_of = tr.dropna(subset=["Region"]).groupby("SKU_ID").Region.agg(set).to_dict()
    present = tr.dropna(subset=["Region"]).groupby(["SKU_ID", "Date"]).Region.agg(set).to_dict()
    by_rid = tr.sort_values("rid").reset_index()
    pos = {i: p for p, i in enumerate(by_rid["index"])}
    blank_idx = list(tr.index[tr.Region.isna()])
    unresolved = []
    for rule in ("slot", "record_id", "customer"):
        nxt = []
        for i in blank_idx:
            s, d, cust = tr.at[i, "SKU_ID"], tr.at[i, "Date"], tr.at[i, "Customer_Name"]
            cands = regions_of.get(s, set()) - present.get((s, d), set())
            pick = None
            if rule == "slot" and len(cands) == 1:
                pick = next(iter(cands))
            elif rule == "record_id" and cands:
                p = pos[i]; neigh = []
                for step in (-1, 1):
                    q = p + step
                    while 0 <= q < len(by_rid) and by_rid.at[q, "SKU_ID"] == s:
                        if pd.notna(by_rid.at[q, "Region"]):
                            neigh.append(by_rid.at[q, "Region"]); break
                        q += step
                if neigh and len(set(neigh)) == 1 and neigh[0] in cands:
                    pick = neigh[0]
            elif rule == "customer" and cands:
                near = tr[(tr.SKU_ID == s) & tr.Region.isin(cands) & (tr.Customer_Name == cust)]
                if near.Region.nunique() == 1:
                    pick = near.Region.iloc[0]
            if pick:
                tr.at[i, "Region"] = pick
                present.setdefault((s, d), set()).add(pick)
                log.add(TRAIN, "Region", "region_blank", tr.at[i, "Record_ID"], "", pick,
                        f"inferred from {'the only free region slot' if rule == 'slot' else 'neighbouring Record_IDs' if rule == 'record_id' else 'customer'}")
            else:
                nxt.append(i)
        blank_idx = nxt
    for i in blank_idx:  # units and revenue kept in the log so the lost volume is visible in Data health
        log.add(TRAIN, "Region", "region_unresolved", tr.at[i, "Record_ID"], "",
                f"units={tr.at[i, 'Units_Sold']}; revenue={tr.at[i, 'Revenue_USD']}", "row dropped")
    return tr.drop(index=blank_idx).reset_index(drop=True)


def build_price_book(tr):
    """True price per SKU and month: one base price per SKU-year, x1.06 in the 2022 surcharge months."""
    t = tr[["SKU_ID", "Date", "Region", "P_raw"]].copy()
    t["Y"] = t.Date.str[:4]
    t = t[t.P_raw > 0]
    sur = t.Date.between(C.SURCHARGE[0], C.SURCHARGE[1])
    special = (t.Region.eq("India") & t.Date.between(*C.INDIA_PACK)) | \
              (t.Region.eq("Europe") & t.Date.between("2022-01", "2022-03"))
    # fallback for SKU-years seen only in surcharge or special months: de-surcharged median
    norm = t.assign(P_raw=t.P_raw / np.where(sur, C.SURCHARGE[2], 1.0))
    fallback = norm.groupby(["SKU_ID", "Y"]).P_raw.median()
    t = t[~sur & ~special]
    med = t.groupby(["SKU_ID", "Y"]).P_raw.transform("median")
    clean = t[(t.P_raw / med - 1).abs() < 0.02]
    base = clean.groupby(["SKU_ID", "Y"]).P_raw.agg(lambda x: x.round(2).mode().iloc[0])
    base = base.reindex(fallback.index).fillna(fallback)
    return base


def price_for(base, sku, date):
    p = base.get((sku, date[:4]))
    if p is None:
        return np.nan
    return round(p * C.SURCHARGE[2], 2) if C.SURCHARGE[0] <= date <= C.SURCHARGE[1] else p


def repair_row(u, p_raw, r_raw, pt, region, date, key_median):
    """Decide true units, price issue and revenue issue for one row.

    u, p_raw, r_raw: parsed raw values (NaN if blank); pt: trusted price; key_median: typical non-zero units.
    Returns (units, [issues]) where issues are (column, issue_type).
    """
    issues = []
    near = lambda a, b, tol=0.01: (b != 0) and abs(a / b - 1) < tol
    r_usd = r_raw
    # price
    if p_raw == 0 or np.isnan(p_raw):
        if (u if not np.isnan(u) else 0) != 0 or (r_raw if not np.isnan(r_raw) else 0) != 0:
            issues.append(("Unit_Price_USD", "price_zero"))
        else:
            issues.append(("Unit_Price_USD", "price_zero_on_no_order"))
    elif near(p_raw, pt, 0.005):
        pass
    elif near(p_raw, 100 * pt, 0.06):
        issues.append(("Unit_Price_USD", "price_x100_cents"))
    elif region == "India" and C.INDIA_PACK[0] <= date <= C.INDIA_PACK[1] and near(p_raw, 10 * pt, 0.06):
        issues.append(("Units_Sold", "pack_of_10_units"))
        return (round(r_raw / pt) if not np.isnan(r_raw) else u * 10), issues + [("Unit_Price_USD", "pack_of_10_price")]
    elif region == "Europe" and near(p_raw, 0.89 * pt, 0.006):
        issues.append(("Unit_Price_USD", "currency_eur"))
        r_usd = r_raw / 0.89 if not np.isnan(r_raw) else r_raw
        if not np.isnan(r_raw):
            issues.append(("Revenue_USD", "currency_eur"))
    else:
        issues.append(("Unit_Price_USD", "price_other"))
    ur = r_usd / pt if (not np.isnan(r_usd) and pt > 0) else np.nan
    # units
    if np.isnan(u):
        if not np.isnan(ur) and ur > 0:
            return round(ur), issues + [("Units_Sold", "units_missing_from_revenue")]
        if not np.isnan(r_usd) and r_usd == 0:
            return 0.0, issues + [("Units_Sold", "units_missing_zero_revenue")]
        if region == "Latin America" and C.LATAM_ERP[0] <= date <= C.LATAM_ERP[1]:
            return np.nan, issues + [("Units_Sold", "erp_migration_not_migrated")]
        return np.nan, issues + [("Units_Sold", "units_unrecoverable")]
    if u < 0:
        issues.append(("Units_Sold", "units_negative"))
        u = -u
        ur = abs(ur) if not np.isnan(ur) else ur
    if np.isnan(r_usd):
        return u, issues + [("Revenue_USD", "revenue_missing")]
    if u == 0 and r_usd == 0:
        return 0.0, issues
    if u > 0 and r_usd == 0:
        return u, issues + [("Revenue_USD", "revenue_zero_units_positive")]
    if u == 0 and r_usd > 0:
        return round(ur), issues + [("Units_Sold", "units_zero_revenue_positive")]
    k = u / ur
    if abs(k - 1) < 0.01 or abs(u - ur) < 0.5:
        return u, issues
    if abs(ur - round(ur)) > 0.02:  # revenue does not imply a whole number of units: revenue is the broken field
        return u, issues + [("Revenue_USD", "revenue_x10" if abs(k - 0.1) < 0.002 else "revenue_mismatch_other")]
    # mismatch: keep whichever of u / implied units is closer to the key's usual level
    med = key_median if key_median and key_median > 0 else ur
    keep_u = abs(np.log(u / med)) <= abs(np.log(max(ur, 0.5) / med))
    label = ("x10" if abs(k - 10) < 0.2 else "x100" if abs(k - 100) < 2 else
             "div10" if abs(k - 0.1) < 0.002 else "other")
    if keep_u:
        rev_label = {"div10": "revenue_x10"}.get(label, "revenue_mismatch_other")
        return u, issues + [("Revenue_USD", rev_label)]
    unit_label = {"x10": "units_x10", "x100": "units_x100", "div10": "units_div10"}.get(label, "units_mismatch_other")
    return round(ur), issues + [("Units_Sold", unit_label)]


def repair_numbers(tr, sm, log):
    tr = tr.copy()
    comma = tr.Units_Sold.str.contains(",")
    for rid, old in zip(tr.Record_ID[comma], tr.Units_Sold[comma]):
        log.add(TRAIN, "Units_Sold", "units_thousands_separator", rid, old, old.replace(",", ""), "strip comma")
    tr["U_raw"] = tr.Units_Sold.map(to_num)
    tr["P_raw"] = tr.Unit_Price_USD.map(to_num)
    tr["R_raw"] = tr.Revenue_USD.map(to_num)
    base = build_price_book(tr)
    tr["P_true"] = [price_for(base, s, d) for s, d in zip(tr.SKU_ID, tr.Date)]
    assert tr.P_true.notna().all(), "SKU-year without a price"
    # typical level per key from rows that already reconcile
    ok = np.isclose(tr.R_raw, tr.U_raw * tr.P_raw, rtol=1e-3) & (tr.U_raw > 0) & np.isclose(tr.P_raw, tr.P_true, rtol=5e-3)
    kmed = tr[ok].groupby(["SKU_ID", "Region"]).U_raw.median()
    units, flags = [], []
    for row in tr[["Record_ID", "SKU_ID", "Region", "Date", "U_raw", "P_raw", "R_raw", "P_true"]].itertuples(index=False):
        u, iss = repair_row(row.U_raw, row.P_raw, row.R_raw, row.P_true, row.Region, row.Date,
                            kmed.get((row.SKU_ID, row.Region)))
        units.append(u)
        flags.append(";".join(t for _, t in iss))
        for col, t in iss:
            old = {"Units_Sold": row.U_raw, "Unit_Price_USD": row.P_raw, "Revenue_USD": row.R_raw}[col]
            new = {"Units_Sold": u, "Unit_Price_USD": row.P_true}.get(col, None)
            sev = "info" if t == "price_zero_on_no_order" else "error"
            log.add(TRAIN, col, t, row.Record_ID, old, new, "units x price = revenue; price book per SKU-year", sev)
    tr["Units_Sold"] = units
    tr["Unit_Price_USD"] = tr.P_true
    tr["Revenue_USD"] = (tr.Units_Sold * tr.Unit_Price_USD).round(2)
    tr["repair_flags"] = flags
    return tr.drop(columns=["P_true"])


def clean_stockouts(so, log):
    so = so.copy()
    for c in ["Requested_Units", "Carried_In_Units", "Shipped_Units", "Backordered_Units", "Lost_Units", "Stockout_Days"]:
        so[c] = so[c].astype(int)
    so["Fill_Rate_Pct_raw"] = so.Fill_Rate_Pct.astype(float)
    den = so.Requested_Units + so.Carried_In_Units
    fr = np.where(den > 0, 100 * so.Shipped_Units / den.where(den > 0, 1), np.nan)
    so["Fill_Rate_Pct"] = np.round(fr, 1)
    bad = ~np.isclose(so.Fill_Rate_Pct.fillna(-1), so.Fill_Rate_Pct_raw, atol=0.15)
    for d, s, r, old, new in zip(so.Date[bad], so.SKU_ID[bad], so.Region[bad], so.Fill_Rate_Pct_raw[bad], so.Fill_Rate_Pct[bad]):
        log.add("inventory_stockouts.csv", "Fill_Rate_Pct", "fill_rate_wrong", f"{d}|{s}|{r}", old, new,
                "recompute Shipped / (Requested + Carried_In)")
    lost = so.Requested_Units + so.Carried_In_Units - so.Shipped_Units - so.Backordered_Units
    assert (lost == so.Lost_Units).all()
    return so


def build_grid(tr, sm, so, log):
    """Full monthly calendar per key; missing months stay NaN (rule 3)."""
    months = pd.period_range(C.HIST_START, C.HIST_END, freq="M").astype(str)
    eol = sm.set_index("SKU_ID").EOL_Date
    span = tr.groupby(["SKU_ID", "Region"]).Date.agg(["min", "max"]).reset_index()
    frames = []
    for s, r, first, _ in span.itertuples(index=False):
        e = eol.get(s)
        end = min(e, C.HIST_END) if isinstance(e, str) else C.HIST_END
        ms = months[(months >= first) & (months <= end)]
        frames.append(pd.DataFrame({"SKU_ID": s, "Region": r, "Date": ms}))
    grid = pd.concat(frames, ignore_index=True)
    cols = ["Date", "SKU_ID", "Region", "Customer_Name", "Sales_Channel", "Product_Family", "Business_Unit",
            "SKU_Description", "Units_Sold", "Unit_Price_USD", "Revenue_USD", "Record_ID", "repair_flags"]
    grid = grid.merge(tr[cols], on=["Date", "SKU_ID", "Region"], how="left")
    grid["is_missing"] = grid.Record_ID.isna()
    grid["flag"] = ""
    # restore rows that the stockout file proves existed
    so_idx = so.set_index(["Date", "SKU_ID", "Region"])
    key = list(zip(grid.Date, grid.SKU_ID, grid.Region))
    restore = [i for i, k in enumerate(key) if grid.at[i, "is_missing"] and k in so_idx.index]
    for i in restore:
        shipped = so_idx.loc[key[i], "Shipped_Units"]
        grid.at[i, "Units_Sold"] = shipped; grid.at[i, "is_missing"] = False
        grid.at[i, "flag"] = "restored_from_stockouts"
        log.add(TRAIN, "(row)", "row_missing_restored_from_stockouts", "|".join(key[i]), "", shipped,
                "stockout file shows the month was shipped")
    # India pack-of-10 rows lost precision (units were rounded to packs); the stockout file has exact counts
    # repaired rows that also appear in the stockout file: its Shipped_Units is the exact answer
    # (India packs of 10 were rounded to whole packs; a few x10 calls are ambiguous in low stockout months)
    fixed = [i for i, k in enumerate(key) if str(grid.at[i, "repair_flags"]) not in ("", "None", "nan")
             and k in so_idx.index]
    for i in fixed:
        exact = so_idx.loc[key[i], "Shipped_Units"]
        if pd.notna(grid.at[i, "Units_Sold"]) and exact != grid.at[i, "Units_Sold"]:
            kind = "pack_of_10_exact_from_stockouts" if "pack_of_10" in grid.at[i, "repair_flags"] \
                else "units_corrected_from_stockouts"
            log.add(TRAIN, "Units_Sold", kind, "|".join(key[i]), grid.at[i, "Units_Sold"], exact,
                    "stockout file has the exact shipped units for this month")
            grid.at[i, "Units_Sold"] = exact
    # rows whose units could not be recovered (EV-033 ERP migration) are missing, not zero
    lost = grid.Units_Sold.isna() & ~grid.is_missing
    grid.loc[lost, "is_missing"] = True
    grid.loc[lost & grid.repair_flags.fillna("").str.contains("erp_migration"), "flag"] = "erp_migration_not_migrated"
    n_missing = int((grid.is_missing & (grid.flag == "")).sum())
    log.add(TRAIN, "(row)", "row_missing_month", "summary", "", n_missing,
            "months with no row inside a key's active span; kept as missing, never 0", "error")
    # carry descriptive columns into missing months
    grid = grid.sort_values(["SKU_ID", "Region", "Date"])
    for c in ["Customer_Name", "Sales_Channel", "Product_Family", "Business_Unit", "SKU_Description"]:
        grid[c] = grid.groupby(["SKU_ID", "Region"])[c].transform(lambda x: x.ffill().bfill())
    grid["Unit_Price_USD"] = grid.groupby(["SKU_ID", "Date"]).Unit_Price_USD.transform("first")
    grid["Revenue_USD"] = (grid.Units_Sold * grid.Unit_Price_USD).round(2)
    return grid.drop(columns=["Record_ID"]).reset_index(drop=True)


def clean_macro(mac, log):
    m = mac.copy()
    ind = [c for c in m.columns if c not in ("Date", "Year", "Month")]
    for c in ind:
        m[c] = m[c].map(to_num)
    # duplicate month: keep the version closest to its neighbours
    dups = m[m.Date.duplicated(keep=False)]
    for d, g in dups.groupby("Date"):
        others = m[m.Date != d].set_index("Date")
        prev, nxt = str(pd.Period(d, "M") - 1), str(pd.Period(d, "M") + 1)
        mid = (others.loc[prev, ind] + others.loc[nxt, ind]) / 2
        score = g[ind].sub(mid).abs().div(others[ind].std()).sum(axis=1)
        drop = score.idxmax()
        log.add("macro_indicators.csv", "(row)", "macro_duplicate_month", d, g.loc[drop, ind].round(2).to_dict(), "dropped",
                "keep the version closest to the neighbouring months")
        m = m.drop(index=drop)
    m = m.sort_values("Date").reset_index(drop=True)
    # Auto production stored as a fraction instead of percent (all of 2019)
    c = "Auto_Production_YoY_Pct"
    frac = m[c].abs().lt(0.1) & m[c].ne(0)
    for d, old in zip(m.Date[frac], m.loc[frac, c]):
        log.add("macro_indicators.csv", c, "macro_fraction_not_percent", d, old, round(old * 100, 2), "x100")
    m.loc[frac, c] = m.loc[frac, c] * 100
    # PMI decimal shift
    c = "ISM_Manufacturing_PMI"
    low = m[c] < 20
    for d, old in zip(m.Date[low], m.loc[low, c]):
        log.add("macro_indicators.csv", c, "macro_decimal_shift", d, old, round(old * 10, 2), "x10")
    m.loc[low, c] = m.loc[low, c] * 10
    for c in ind:
        miss = m[c].isna()
        for d in m.Date[miss]:
            log.add("macro_indicators.csv", c, "macro_blank", d, "", "interpolated", "linear interpolation")
        m[c] = m[c].interpolate(limit_direction="both")
    m["Year"] = m.Date.str[:4].astype(int); m["Month"] = m.Date.str[5:].astype(int)
    return m


def clean_events(ev, log):
    e = ev.copy()
    e["start_month"] = e.Start_Date.str[:7]
    open_ended = e.End_Date.str.strip() == ""
    for i in e.index[open_ended]:
        log.add("events_calendar.csv", "End_Date", "event_open_ended", e.at[i, "Event_ID"], "", C.FC_END,
                "open-ended event continues through the forecast window", "info")
    e["end_month"] = e.End_Date.str[:7].where(~open_ended, C.FC_END)
    mixed = e.Start_Date.str.len() > 7
    for i in e.index[mixed]:
        log.add("events_calendar.csv", "Start_Date", "event_date_format", e.at[i, "Event_ID"], e.at[i, "Start_Date"],
                e.at[i, "start_month"], "store as YYYY-MM plus day span", "info")
    e["scope_customer"] = np.where(e.Scope_Type == "Customer", e.Scope_Value.str.split("|").str[0].str.strip(), None)
    e["scope_region"] = np.where(e.Scope_Type == "Customer", e.Scope_Value.str.split("|").str[1].str.strip(),
                                 np.where(e.Scope_Type == "Region", e.Scope_Value, None))
    return e


if __name__ == "__main__":
    rep = run()
    print(json.dumps(rep["summary"], indent=1))
