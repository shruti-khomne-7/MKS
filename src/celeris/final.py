"""Final models trained on all history, forecasts from Oct 2026, quantile calibration, what-if, macro lead/lag.

Outputs
  data/interim/raw_forecast.parquet     P10/P50/P90 per key-month from the models (before business rules)
  outputs/quantile_calibration.json     P10/P90 scale factors per horizon bucket, fitted on all 5 backtest origins
  outputs/quantile_coverage.csv         held-out P10/P90 coverage by origin and horizon bucket
  outputs/quantile_coverage_region.csv  held-out P10/P90 coverage by region and horizon bucket
  outputs/feature_importance.csv
  outputs/whatif_pmi.parquet            P50 with PMI -3 points in the forecast window
  outputs/macro_leadlag.csv, macro_leadlag_stability.csv
"""
import json

import numpy as np
import pandas as pd

from . import config as C
from . import forecast as F


def train_set(P, T):
    origins = list(range(T - 1, P.idx(F.TRAIN_FROM) - 1, -F.ORIGIN_STRIDE))[::-1]
    tab = F.training_table(P, origins)
    return tab[tab.t <= T]


H_BUCKETS = [(1, 3), (4, 6), (7, 12), (13, 19)]
GRID_LO = np.round(np.arange(0.0, 1.51, 0.01), 2)
GRID_HI = np.round(np.arange(0.8, 3.01, 0.01), 2)


def h_bucket(h):
    return next(f"{a}-{b}" for a, b in H_BUCKETS if a <= h <= b)


def _fit_factors(d):
    """Scale factors so that 10% of actuals fall below P10 and 10% above P90 (conformal-style)."""
    a, lo, hi = d.actual.values, d.p10_raw.values, d.p90_raw.values
    fl = min(GRID_LO, key=lambda k: abs((a < k * lo).mean() - 0.10))
    fh = min(GRID_HI, key=lambda k: abs((a > k * hi).mean() - 0.10))
    return float(fl), float(fh)


def _coverage(d, fl, fh):
    below, above = float((d.actual < fl * d.p10_raw).mean()), float((d.actual > fh * d.p90_raw).mean())
    return {"below_p10": below, "above_p90": above, "inside": 1 - below - above, "n": int(len(d))}


def quantile_calibration(P, log=print):
    """P10/P90 models refit at every backtest origin; one scale factor pair per horizon bucket, fitted on
    all origins pooled. Coverage is reported leave-one-origin-out, so the factors are never scored on the
    origin they were fitted on.

    Writes outputs/quantile_coverage.csv (origin x horizon bucket, raw / held-out / in-sample coverage).
    """
    frames = []
    for o in F.BACKTEST_ORIGINS:
        T = P.idx(o)
        tab = train_set(P, T)
        f = F.features(P, T, F.active_keys(P, T, min_hist=6))
        f = f[f.t <= P.idx(C.HIST_END)]
        d = f[["key", "t", "h"]].copy()
        d["actual"] = P.A[f.key.values, f.t.values]
        for name, alpha in [("p10", 0.1), ("p90", 0.9)]:
            m = F.fit_lgbm(tab, objective="quantile", alpha=alpha)
            d[name + "_raw"] = np.maximum(m.predict(f[F.feature_names(f)]) * f.scale.values, 0)
        d["origin"] = o
        frames.append(d[d.actual.notna()])
        log(f"  calibration origin {o}: {len(frames[-1]):,} key-months")
    d = pd.concat(frames, ignore_index=True)
    d["h_bucket"] = d.h.map(h_bucket)

    factors = {hb: _fit_factors(g) for hb, g in d.groupby("h_bucket")}
    d["region"] = P.keys.Region.values[d.key.values]
    d["fl"], d["fh"] = np.nan, np.nan
    rows = []
    for (o, hb), g in d.groupby(["origin", "h_bucket"]):
        fl_loo, fh_loo = _fit_factors(d[(d.origin != o) & (d.h_bucket == hb)])
        d.loc[g.index, "fl"], d.loc[g.index, "fh"] = fl_loo, fh_loo
        raw, loo = _coverage(g, 1.0, 1.0), _coverage(g, fl_loo, fh_loo)
        rows.append({"origin": o, "h_bucket": hb, "n": raw["n"],
                     "raw_below_p10": raw["below_p10"], "raw_above_p90": raw["above_p90"],
                     "below_p10": loo["below_p10"], "above_p90": loo["above_p90"], "inside": loo["inside"]})
    cov = pd.DataFrame(rows)
    cov.to_csv(C.OUT / "quantile_coverage.csv", index=False)
    # held-out coverage by region and horizon bucket (factors from the other 4 origins)
    d["below"], d["above"] = d.actual < d.fl * d.p10_raw, d.actual > d.fh * d.p90_raw
    reg = d.groupby(["region", "h_bucket"]).agg(below_p10=("below", "mean"), above_p90=("above", "mean"),
                                                n=("below", "size")).reset_index()
    reg["inside"] = 1 - reg.below_p10 - reg.above_p90
    reg.to_csv(C.OUT / "quantile_coverage_region.csv", index=False)

    def wavg(c):
        return float(np.average(cov[c], weights=cov.n))
    res = {"method": "per-horizon scale factors fitted on all 5 backtest origins; coverage leave-one-origin-out",
           "origins": F.BACKTEST_ORIGINS, "key_months": int(len(d)),
           "factors": {hb: {"p10": fl, "p90": fh} for hb, (fl, fh) in factors.items()},
           "raw_share_below_p10": wavg("raw_below_p10"), "raw_share_above_p90": wavg("raw_above_p90"),
           "share_below_p10": wavg("below_p10"), "share_above_p90": wavg("above_p90"), "share_inside": wavg("inside"),
           "inside_by_origin": cov.groupby("origin").apply(lambda g: float(np.average(g.inside, weights=g.n))).to_dict()}
    log(f"  quantile calibration (held-out): {res['share_below_p10']:.1%} below P10 / {res['share_above_p90']:.1%} above P90;"
        f" factors {res['factors']}")
    return res


def run(log=print, calibrate=True):
    P = F.load_panel()
    T = P.idx(C.HIST_END)
    tab = train_set(P, T)
    log(f"  final training table: {len(tab):,} rows")
    ks = np.where(P.eol > T)[0]
    f = F.features(P, T, ks)
    X = f[F.feature_names(f)]
    out = f[["key", "t", "h"]].copy()
    models = {}
    for name, obj, alpha in [("p50", "l1", None), ("p10", "quantile", 0.1), ("p90", "quantile", 0.9)]:
        m = F.fit_lgbm(tab, objective=obj, alpha=alpha)
        models[name] = m
        out[name] = np.maximum(m.predict(X) * f.scale.values, 0)
        log(f"  trained {name}")
    out["cycle"] = F.model_cycle(f, F.seasonal_factors(P, T))
    out["trailing0"] = f.trailing0.values
    out["period"] = f.period.values
    out["SKU_ID"] = P.keys.SKU_ID.values[out.key]
    out["Region"] = P.keys.Region.values[out.key]
    out["Date"] = [P.months[t] for t in out.t]
    out.to_parquet(C.INTERIM / "raw_forecast.parquet", index=False)

    imp = pd.DataFrame({"feature": models["p50"].feature_name(),
                        "gain": models["p50"].feature_importance("gain")}).sort_values("gain", ascending=False)
    imp["share"] = imp.gain / imp.gain.sum()
    imp.to_csv(C.OUT / "feature_importance.csv", index=False)

    # what-if: PMI 3 points lower over the whole forecast window
    Xw = X.copy()
    Xw["ISM_Manufacturing_PMI"] = Xw["ISM_Manufacturing_PMI"] - 3
    Xw["ISM_Manufacturing_PMI_chg"] = Xw["ISM_Manufacturing_PMI_chg"] - 3
    w = out[["SKU_ID", "Region", "Date"]].copy()
    w["p50_base"] = out.p50
    w["p50_pmi_minus3"] = np.maximum(models["p50"].predict(Xw) * f.scale.values, 0)
    w.to_parquet(C.OUT / "whatif_pmi.parquet", index=False)

    if calibrate:
        cal = quantile_calibration(P, log)
        (C.OUT / "quantile_calibration.json").write_text(json.dumps(cal, indent=1))
    macro_leadlag(P)
    return out


def macro_leadlag(P):
    """Correlation of each family's YoY demand growth with each indicator k months earlier (k = 0..12)."""
    hist = P.months.index(C.HIST_END) + 1
    fam = P.keys.family.astype(str).values
    rows, stab = [], []
    mac = P.macro.iloc[:hist]
    for fa in sorted(set(fam)):
        s = pd.Series(np.nansum(P.A[fam == fa, :hist], 0), index=P.months[:hist])
        yoy = (s / s.shift(12) - 1).replace([np.inf, -np.inf], np.nan)
        yoy[[m for m in yoy.index if "2020-03" <= m <= "2021-08"]] = np.nan  # COVID and its rebound
        for ind in F.MACRO:
            x = mac[ind]
            x = x - x.shift(12) if ind not in ("Auto_Production_YoY_Pct",) else x
            for k in range(13):
                c = yoy.corr(x.shift(k))
                rows.append(dict(family=fa, indicator=ind, lag=k, corr=round(c, 3) if c == c else None))
            for lo, hi in [("2019-01", "2021-12"), ("2021-01", "2023-12"), ("2023-01", "2026-10")]:
                cs = [(k, yoy[lo:hi].corr(x.shift(k)[lo:hi])) for k in range(13)]
                cs = [(k, c) for k, c in cs if c == c]
                if cs:
                    k, c = max(cs, key=lambda kc: abs(kc[1]))
                    stab.append(dict(family=fa, indicator=ind, window=f"{lo}..{hi}", best_lag=k, corr=round(c, 3)))
    pd.DataFrame(rows).to_csv(C.OUT / "macro_leadlag.csv", index=False)
    pd.DataFrame(stab).to_csv(C.OUT / "macro_leadlag_stability.csv", index=False)


if __name__ == "__main__":
    run()
