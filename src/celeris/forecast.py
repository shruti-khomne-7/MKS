"""Stages 3-4: features, models and the rolling-origin backtest.

Everything is computed on a keys x months matrix. A forecast "origin" T is the last month whose data a model
may see; horizon h = 1..19 forecasts month T + h. Features use data up to T only (no leakage).

Outputs
  data/interim/panel.npz             matrices used by the models
  outputs/backtest.parquet           one row per key x origin x horizon with actual and every model's forecast
  outputs/backtest_metrics.csv       WAPE and bias by model x origin x segment
"""
import json
import warnings
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config as C

H = C.HORIZON
warnings.filterwarnings("ignore", category=RuntimeWarning)
CAT = ["family", "region", "channel", "customer", "powertrain"]
MACRO = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "Vehicle_Inventory_Days", "New_Vehicle_Orders_Index",
         "Industrial_Util_Rate_Pct", "Fuel_Price_Index", "EV_Adoption_Index", "Raw_Material_Cost_Index"]
BACKTEST_ORIGINS = ["2023-04", "2023-10", "2024-04", "2024-10", "2025-03"]
TRAIN_FROM = "2021-06"
LGB_PARAMS = dict(objective="l1", learning_rate=0.08, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0, max_bin=127, verbose=-1, seed=7, num_threads=2)
N_ROUNDS = 350
ORIGIN_STRIDE = 2  # train on every 2nd origin month: halves the table, costs little accuracy


@dataclass
class Panel:
    keys: pd.DataFrame          # one row per key with metadata
    months: list                # 2019-01 .. 2028-05
    Y: np.ndarray               # demand_model (what models learn from), NaN = missing / excluded
    A: np.ndarray               # demand (unconstrained actual) for evaluation
    macro: pd.DataFrame         # indexed by month
    hol: np.ndarray             # holiday days by region x month
    first: np.ndarray           # index of first observed month per key
    eol: np.ndarray             # index of EOL month per key (large if none)

    def idx(self, m):
        return self.months.index(m)


def load_panel() -> Panel:
    g = pd.read_parquet(C.OUT / "demand_history.parquet")
    sm = pd.read_parquet(C.OUT / "sku_master_clean.parquet").set_index("SKU_ID")
    ev = pd.read_parquet(C.OUT / "events_clean.parquet")
    mac = pd.read_parquet(C.OUT / "macro_clean.parquet").set_index("Date")
    months = list(pd.period_range(C.HIST_START, C.FC_END, freq="M").astype(str))
    keys = (g.sort_values("Date").groupby(["SKU_ID", "Region"])
            .agg(family=("Product_Family", "last"), channel=("Sales_Channel", "last"),
                 customer=("Customer_Name", "last"), first=("Date", "min")).reset_index())
    keys["powertrain"] = keys.SKU_ID.map(sm.Powertrain_Application)
    keys["region"] = keys.Region
    keys["eol"] = keys.SKU_ID.map(sm.EOL_Date)
    pos = {m: i for i, m in enumerate(months)}
    kpos = {k: i for i, k in enumerate(zip(keys.SKU_ID, keys.Region))}
    Y = np.full((len(keys), len(months)), np.nan)
    A = np.full_like(Y, np.nan)
    ri = np.array([kpos[k] for k in zip(g.SKU_ID, g.Region)])
    ci = np.array([pos[m] for m in g.Date])
    Y[ri, ci] = g.demand_model.values
    A[ri, ci] = g.demand.values
    hol = holiday_days(ev, months)
    first = np.array([pos[m] for m in keys["first"]])
    eol = np.array([pos.get(e, 10_000) if isinstance(e, str) else 10_000 for e in keys.eol])
    for c in CAT:
        keys[c] = keys[c].astype("category")
    return Panel(keys, months, Y, A, mac.reindex(months), hol, first, eol)


def holiday_days(ev, months):
    """Days of holiday per region per month from the events calendar."""
    out = np.zeros((len(C.REGIONS), len(months)))
    for r in ev[ev.Event_Type == "Holiday"].itertuples(index=False):
        ri = C.REGIONS.index(r.Scope_Value)
        if len(r.Start_Date) > 7:
            days = pd.date_range(r.Start_Date, r.End_Date or r.Start_Date, freq="D")
            for m, n in pd.Series(days.strftime("%Y-%m")).value_counts().items():
                if m in months:
                    out[ri, months.index(m)] += n
        elif r.start_month in months:
            out[ri, months.index(r.start_month)] += 30
    return out


# ------------------------------------------------------------------ features at an origin
def _period_and_phase(win):
    """win: K x 12 recent values. Returns cycle length (1-3), months since last order, mean order size."""
    K = win.shape[0]
    p = np.ones(K); msl = np.full(K, 12.0); size = np.zeros(K)
    pos_mask = win > 0
    valid = ~np.isnan(win)
    zs = np.where(valid.sum(1) > 0, ((win == 0) & valid).sum(1) / np.maximum(valid.sum(1), 1), np.nan)
    for i in range(K):
        nz = np.where(pos_mask[i])[0]
        if len(nz) == 0:
            continue
        msl[i] = 11 - nz[-1]
        size[i] = win[i, nz[-4:]].mean()
        if zs[i] >= 0.2 and len(nz) >= 2:
            gaps = np.diff(nz)
            vals, cnt = np.unique(gaps, return_counts=True)
            q = vals[cnt.argmax()]
            p[i] = q if q in (1, 2, 3) else 1
    return p, msl, size, zs


def features(P: Panel, T: int, rows_keys: np.ndarray):
    """Feature frame for keys rows_keys at origin T, one row per key x h (h = 1..19)."""
    Y = P.Y[rows_keys, : T + 1]
    with np.errstate(all="ignore"):
        w12, w24 = Y[:, -12:], Y[:, -24:]
        mean3, mean6 = np.nanmean(Y[:, -3:], 1), np.nanmean(Y[:, -6:], 1)
        mean12, mean24 = np.nanmean(w12, 1), np.nanmean(w24, 1)
        med12, std12 = np.nanmedian(w12, 1), np.nanstd(w12, 1)
        nzmean12 = np.nanmean(np.where(w12 > 0, w12, np.nan), 1)
    p, msl, size, zs = _period_and_phase(w12)
    scale = np.where(np.isnan(mean12) | (mean12 < 1), np.where(np.isnan(nzmean12), 1, nzmean12 / 3), mean12)
    scale = np.maximum(scale, 1.0)
    trailing0 = _trailing_zeros(Y)
    age = T - P.first[rows_keys]
    base = dict(scale=scale, mean3=mean3 / scale, mean6=mean6 / scale, mean12=mean12 / scale,
                mean24=mean24 / scale, med12=med12 / scale, std12=std12 / scale, nzmean12=nzmean12 / scale,
                zero_share=zs, period=p, msl=msl, order_size=size / scale, trailing0=trailing0, age=age,
                trend=mean12 / np.where(mean24 > 0, mean24, np.nan))
    kmeta = P.keys.iloc[rows_keys]
    reg_idx = np.array([C.REGIONS.index(r) for r in kmeta.Region])
    frames = []
    for h in range(1, H + 1):
        t = T + h
        f = pd.DataFrame(base)
        f["h"] = h
        f["month"] = int(P.months[t][5:])
        same = t - 12 if h <= 12 else t - 24
        f["same_month"] = P.Y[rows_keys, same] / scale
        f["same_month_2"] = P.Y[rows_keys, same - 12] / scale if same - 12 >= 0 else np.nan
        f["on_cycle"] = ((msl + h) % p == 0).astype(float)
        f["exp_cycle"] = np.where(p > 1, f.on_cycle * size / scale, mean12 / scale)
        f["holiday_days"] = P.hol[reg_idx, t]
        f["to_eol"] = np.clip(P.eol[rows_keys] - t, -5, 60)
        # macro at t-3, but never later than the origin T: only values already measured when the forecast is
        # made (no future macro in the backtest; the window's macro path is not used by the model either)
        tm = min(t - 3, T) if C.MACRO_ASOF_ORIGIN else t - 3
        for c in MACRO:
            f[c] = P.macro[c].iloc[tm]
            f[c + "_chg"] = P.macro[c].iloc[tm] - P.macro[c].iloc[T - 3]
        for c in CAT:
            f[c] = kmeta[c].values
        f["key"] = rows_keys
        f["T"] = T
        f["t"] = t
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def _trailing_zeros(Y):
    out = np.zeros(Y.shape[0])
    for i, row in enumerate(Y):
        v = row[~np.isnan(row)]
        n = 0
        for x in v[::-1]:
            if x == 0:
                n += 1
            else:
                break
        out[i] = n
    return out


FEATS = None


def feature_names(f):
    return [c for c in f.columns if c not in ("scale", "key", "T", "t", "y")]


def active_keys(P, T, min_hist=3):
    return np.where((P.first <= T - min_hist + 1) & (P.eol > T))[0]


def training_table(P, origins):
    frames = []
    for T in origins:
        ks = active_keys(P, T)
        f = features(P, T, ks)
        f["y"] = P.Y[f.key.values, f.t.values]
        frames.append(f)
    tab = pd.concat(frames, ignore_index=True)
    return tab


def fit_lgbm(tab, objective="l1", alpha=None, rounds=N_ROUNDS):
    tab = tab[tab.y.notna()]
    X = tab[feature_names(tab)]
    params = dict(LGB_PARAMS, objective=objective)
    if alpha is not None:
        params["alpha"] = alpha
    ds = lgb.Dataset(X, label=tab.y / tab.scale, weight=tab.scale, categorical_feature=CAT, free_raw_data=False)
    return lgb.train(params, ds, num_boost_round=rounds)


# ------------------------------------------------------------------ simple models (K x H arrays per origin)
def model_ma12(f):
    return (f.mean12 * f.scale).fillna(0).values


def model_snaive(f):
    v = f.same_month.where(f.same_month.notna(), f.mean12) * f.scale
    return v.fillna(0).values


def model_cycle(f, season):
    """Order size on the customer's cycle months, 0 in between; monthly keys: level x seasonal factor."""
    fam_reg = list(zip(f.family.astype(str), f.region.astype(str), f.month))
    s = np.array([season.get(k, 1.0) for k in fam_reg])
    monthly = (f.period == 1).values
    level = (f.mean12 * f.scale).values
    cyc = (f.on_cycle * f.order_size * f.scale).values
    out = np.where(monthly, level * s, cyc)
    return np.nan_to_num(out)


def seasonal_factors(P, T, years=3):
    """Month-of-year factor per family x region from the last `years` years before T (leak-free)."""
    lo = max(0, T - 12 * years + 1)
    Y = P.Y[:, lo : T + 1]
    ms = [int(m[5:]) for m in P.months[lo : T + 1]]
    df = pd.DataFrame(Y, columns=range(lo, T + 1))
    df["family"] = P.keys.family.astype(str).values
    df["region"] = P.keys.region.astype(str).values
    agg = df.groupby(["family", "region"]).sum(min_count=1)
    out = {}
    for (fa, re), row in agg.iterrows():
        s = pd.Series(row.values, index=ms)
        mo = s.groupby(level=0).mean()
        if mo.mean() > 0:
            mo = mo / mo.mean()
            for m, v in mo.items():
                out[(fa, re, m)] = float(np.clip(v, 0.3, 1.8))
    return out


# ------------------------------------------------------------------ backtest
def apply_rules(f, pred):
    """Business rules usable at any origin: lost accounts -> 0; after EOL -> 0."""
    pred = pred.copy()
    pred[(f.trailing0 >= 6).values] = 0
    pred[(f.to_eol < 0).values] = 0
    return pred


def backtest(P: Panel, origins=BACKTEST_ORIGINS, log=print):
    out = []
    for o in origins:
        T = P.idx(o)
        tr_origins = list(range(T - 1, P.idx(TRAIN_FROM) - 1, -ORIGIN_STRIDE))[::-1]
        tab = training_table(P, tr_origins)
        tab = tab[tab.t <= T]  # targets must be known at the origin
        model = fit_lgbm(tab)
        ks = active_keys(P, T, min_hist=6)
        f = features(P, T, ks)
        f = f[f.t <= P.idx(C.HIST_END)]
        season = seasonal_factors(P, T)
        res = f[["key", "T", "t", "h", "family", "region", "channel", "period"]].copy()
        res["actual"] = P.A[f.key.values, f.t.values]
        res["ma12"] = model_ma12(f)
        res["snaive"] = model_snaive(f)
        res["cycle"] = model_cycle(f, season)
        res["lgbm"] = np.maximum(model.predict(f[feature_names(f)]) * f.scale.values, 0)
        res["blend"] = 0.5 * res.lgbm + 0.5 * res.cycle
        for m in ["cycle", "lgbm", "blend"]:
            res[m + "_rules"] = apply_rules(f, res[m].values)
        res["origin"] = o
        out.append(res[res.actual.notna()])
        log(f"  origin {o}: trained on {len(tab):,} rows; evaluated {res.actual.notna().sum():,} key-months")
    bt = pd.concat(out, ignore_index=True)
    bt["date"] = [P.months[t] for t in bt.t]
    bt["sku"] = P.keys.SKU_ID.values[bt.key]
    return bt


def wape(a, f):
    return float(np.abs(a - f).sum() / a.sum())


def bias(a, f):
    return float((f.sum() - a.sum()) / a.sum())


MODELS = ["ma12", "snaive", "cycle", "lgbm", "blend", "cycle_rules", "lgbm_rules", "blend_rules"]


def metrics(bt, models=MODELS):
    bt = bt.copy()
    bt["h_bucket"] = pd.cut(bt.h, [0, 3, 6, 12, 19], labels=["1-3", "4-6", "7-12", "13-19"]).astype(str)
    bt["cycle_class"] = np.where(bt.period > 1, "cyclic", "monthly")
    rows = []
    for seg in [None, "origin", "family", "region", "h_bucket", "cycle_class", "channel"]:
        groups = [("All", bt)] if seg is None else bt.groupby(seg, observed=True)
        for name, d in groups:
            for m in models:
                rows.append(dict(segment=seg or "overall", value=str(name), model=m, wape=wape(d.actual, d[m]),
                                 bias=bias(d.actual, d[m]), actual_units=float(d.actual.sum())))
    return pd.DataFrame(rows)


def run_backtest(log=print):
    P = load_panel()
    bt = backtest(P, log=log)
    bt.to_parquet(C.OUT / "backtest.parquet", index=False)
    met = metrics(bt)
    met.to_csv(C.OUT / "backtest_metrics.csv", index=False)
    return bt, met


if __name__ == "__main__":
    bt, met = run_backtest()
    print(met[met.segment == "overall"].to_string())
