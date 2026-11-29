import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from celeris import config as C  # noqa: E402


@pytest.fixture(scope="module")
def sub():
    p = C.OUT / "submission.csv"
    if not p.exists():
        pytest.skip("run the pipeline first")
    return pd.read_csv(p, dtype={"Units_Sold_Forecast": "int64"})


def test_matches_test_file(sub):
    test = pd.read_csv(C.RAW / "test.csv")
    assert list(sub.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]
    assert len(sub) == len(test) == 58219
    assert (sub[["Date", "SKU_ID", "Region"]].values == test[["Date", "SKU_ID", "Region"]].values).all()


def test_values_valid(sub):
    assert sub.Units_Sold_Forecast.notna().all() and (sub.Units_Sold_Forecast >= 0).all()


def test_zero_after_eol(sub):
    for sku, eol in {"PTC-005": "2027-05", "PMP-003": "2027-08", "THM-001": "2027-12"}.items():
        assert (sub[(sub.SKU_ID == sku) & (sub.Date > eol)].Units_Sold_Forecast == 0).all()


def test_launches_forecast(sub):
    for sku in ["PMP-020", "PTC-029", "THM-012"]:
        assert sub[sub.SKU_ID == sku].Units_Sold_Forecast.sum() > 0


def test_hierarchy_adds_up():
    h = pd.read_csv(C.OUT / "forecast_hierarchy.csv")
    tot = h[h.level == "total"].set_index("Date").p50
    for lv in ["business_unit", "family", "region", "family_region"]:
        s = h[h.level == lv].groupby("Date").p50.sum()
        assert (s.reindex(tot.index) - tot).abs().max() < 1e-6


def test_quantiles_ordered():
    fc = pd.read_parquet(C.OUT / "forecasts.parquet")
    assert ((fc.p10 <= fc.p50 + 1e-9) & (fc.p50 <= fc.p90 + 1e-9)).all()


def test_launches_zero_before_launch_and_region_matched():
    """Successor sells in fewer regions than its predecessor (test.csv); each region inherits that region's
    volume, so the regional split follows the predecessor's and the total is not inflated."""
    fc = pd.read_parquet(C.OUT / "forecasts.parquet")
    hist = pd.read_parquet(C.OUT / "demand_history.parquet")
    ramp = pd.read_csv(C.OUT / "launch_ramp.csv")
    for new, old, launch in [("PMP-020", "PMP-003", "2027-06"), ("PTC-029", "PTC-005", "2027-03"),
                             ("THM-012", "THM-001", "2027-10")]:
        f = fc[fc.SKU_ID == new]
        assert f[f.Date < launch].p50.sum() == 0
        last = f[f.Date == f.Date.max()].set_index("Region").p50
        k = (pd.Period(f.Date.max(), "M") - pd.Period(launch, "M")).n + 1
        prev = hist[(hist.SKU_ID == old) & (hist.Date > "2025-10")].groupby("Region").demand.sum() / 12
        assert last.sum() < prev.sum() * ramp.p50.iloc[k - 1]  # subset of regions: below the full predecessor
        assert last.corr(prev.reindex(last.index)) > 0.8


def test_quantile_calibration_all_origins_and_horizons():
    import json
    cal = json.loads((C.OUT / "quantile_calibration.json").read_text())
    cov = pd.read_csv(C.OUT / "quantile_coverage.csv")
    assert set(cal["factors"]) == {"1-3", "4-6", "7-12", "13-19"}
    assert cov.origin.nunique() == 5 and len(cov) == 20
    for hb, g in cov.groupby("h_bucket"):  # held-out, pooled over origins: close to 10% / 10%
        below = (g.below_p10 * g.n).sum() / g.n.sum()
        above = (g.above_p90 * g.n).sum() / g.n.sum()
        assert 0.07 <= below <= 0.13 and 0.07 <= above <= 0.13, hb


def test_quantile_coverage_by_region_and_no_macro_lookahead():
    covr = pd.read_csv(C.OUT / "quantile_coverage_region.csv")
    assert covr.region.nunique() == 6 and covr.h_bucket.nunique() == 4
    assert covr.inside.between(0.6, 0.95).all()
    assert C.MACRO_ASOF_ORIGIN


def test_macro_features_frozen_at_origin():
    from celeris import forecast as F
    P = F.load_panel()
    T = P.idx("2024-04")
    f = F.features(P, T, F.active_keys(P, T)[:5])
    late = f[f.h >= 4]
    assert (late.ISM_Manufacturing_PMI == P.macro.ISM_Manufacturing_PMI.iloc[T]).all()
