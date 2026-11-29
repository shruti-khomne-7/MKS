"""Final models trained on all history, forecasts from Oct 2026, quantile calibration, what-if, macro lead/lag.

Outputs
  data/interim/raw_forecast.parquet     P10/P50/P90 per key-month from the models (before business rules)
  outputs/quantile_calibration.json     coverage of P10/P90 in the Mar 2025 backtest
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


def quantile_calibration(P, log=print):
    T = P.idx("2025-03")
    tab = train_set(P, T)
    ks = F.active_keys(P, T, min_hist=6)
    f = F.features(P, T, ks)
    f = f[f.t <= P.idx(C.HIST_END)]
    a = P.A[f.key.values, f.t.values]
    ok = ~np.isnan(a)
    res = {}
    preds = {}
    for name, alpha in [("p10", 0.1), ("p90", 0.9)]:
        m = F.fit_lgbm(tab, objective="quantile", alpha=alpha)
        preds[name] = np.maximum(m.predict(f[F.feature_names(f)]) * f.scale.values, 0)
    res["raw_share_below_p10"] = float((a[ok] < preds["p10"][ok]).mean())
    res["raw_share_above_p90"] = float((a[ok] > preds["p90"][ok]).mean())
    # conformal-style scaling so that 10% of actuals fall below P10 and 10% above P90
    grid_lo, grid_hi = np.round(np.arange(0.0, 1.21, 0.02), 2), np.round(np.arange(0.8, 2.01, 0.02), 2)
    below = {k: float((a[ok] < k * preds["p10"][ok]).mean()) for k in grid_lo}
    above = {k: float((a[ok] > k * preds["p90"][ok]).mean()) for k in grid_hi}
    res["p10_factor"] = float(min(below, key=lambda k: abs(below[k] - 0.10)))
    res["p90_factor"] = float(min(above, key=lambda k: abs(above[k] - 0.10)))
    res["share_below_p10"] = below[res["p10_factor"]]
    res["share_above_p90"] = above[res["p90_factor"]]
    res["share_inside"] = 1 - res["share_below_p10"] - res["share_above_p90"]
    res["origin"] = "2025-03"
    res["key_months"] = int(ok.sum())
    log(f"  quantile calibration: raw {res['raw_share_below_p10']:.1%} below P10 / {res['raw_share_above_p90']:.1%} above P90;"
        f" after scaling (x{res['p10_factor']}, x{res['p90_factor']}): {res['share_below_p10']:.1%} / {res['share_above_p90']:.1%}")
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
