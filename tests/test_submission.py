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
