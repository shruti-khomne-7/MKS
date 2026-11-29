import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from celeris import clean, config as C  # noqa: E402

CANON = ["Apex Tier One", "Helios Auto Parts", "Vantara Auto", "Solaris Automotive"]


@pytest.mark.parametrize("raw,expected,issue", [
    ("2019-01", "2019-01", None), ("2019/01", "2019-01", "date_format"), ("2019-01-01", "2019-01", "date_format"),
    ("01/2019", "2019-01", "date_format"), ("01-2019", "2019-01", "date_format"), ("Jan 2019", "2019-01", "date_format"),
    ("Jan-2019", "2019-01", "date_format"), ("2062-05", "2026-05", "date_year_typo"),
])
def test_parse_date(raw, expected, issue):
    assert clean.parse_date(raw) == (expected, issue)


@pytest.mark.parametrize("raw,expected", [
    ("HYD-018", "HYD-018"), ("THM008", "THM-008"), ("HYD_006", "HYD-006"), (" HYD-041", "HYD-041"),
    ("PMP-55", "PMP-055"), ("BSS-6", "BSS-006"),
])
def test_normalise_sku(raw, expected):
    assert clean.normalise_sku(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    ("APAC", "Asia Pacific"), ("NA", "North America"), ("N. America", "North America"), ("EU", "Europe"),
    ("LatAm", "Latin America"), ("ME&A", "Middle East & Africa"), ("India ", "India"), ("", None),
])
def test_map_region(raw, expected):
    assert clean.map_region(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    ("T1 Distributor", "Tier-1 Distributor"), ("OEM Direct", "Direct OEM"), ("After-market", "Aftermarket"),
    ("EXPORT", "Export"),
])
def test_map_channel(raw, expected):
    assert clean.map_channel(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    ("Vantara Auo", "Vantara Auto"), ("HELIOS AUTO PARTS", "Helios Auto Parts"), ("Apex Tier One Inc.", "Apex Tier One"),
    ("SolarisAutomotive", "Solaris Automotive"), ("Apex  Tier One", "Apex Tier One"),
])
def test_canon_customer(raw, expected):
    assert clean.canon_customer(raw, CANON)[0] == expected


# repair_row(u, p_raw, r_raw, pt, region, date, key_median) -> (units, issues)
def kinds(res):
    return {k for _, k in res[1]}


def test_units_x10_fixed_from_revenue():
    res = clean.repair_row(790.0, 846.81, 66897.99, 846.81, "Asia Pacific", "2019-01", 54)
    assert res[0] == 79 and "units_x10" in kinds(res)


def test_revenue_x10_keeps_units():
    res = clean.repair_row(83.0, 309.58, 256951.4, 309.58, "Europe", "2019-01", 86.5)
    assert res[0] == 83 and "revenue_x10" in kinds(res)


def test_negative_units_sign_flip():
    res = clean.repair_row(-35.0, 211.0, -7385.0, 211.0, "North America", "2019-01", 40)
    assert res[0] == 35 and "units_negative" in kinds(res)


def test_price_in_cents():
    res = clean.repair_row(153.0, 67308.0, 102981.24, 673.08, "Europe", "2019-01", 150)
    assert res[0] == 153 and "price_x100_cents" in kinds(res)


def test_india_pack_of_10():
    res = clean.repair_row(2.0, 22327.0, 44654.0, 2232.70, "India", "2021-07", 20)
    assert res[0] == 20 and "pack_of_10_units" in kinds(res)


def test_europe_prices_in_euro():
    res = clean.repair_row(9.0, 850.69, 7656.21, 955.83, "Europe", "2022-01", 10)
    assert res[0] == 9 and "currency_eur" in kinds(res)


def test_blank_units_from_revenue_and_unrecoverable():
    assert clean.repair_row(np.nan, 479.97, 55676.52, 479.97, "Latin America", "2019-01", 100)[0] == 116
    res = clean.repair_row(np.nan, 1117.37, np.nan, 1117.37, "Latin America", "2023-03", 50)
    assert np.isnan(res[0]) and "erp_migration_not_migrated" in kinds(res)


def test_real_spike_is_kept():
    res = clean.repair_row(824.0, 872.5, 718940.0, 872.5, "Latin America", "2020-03", 74)
    assert res[0] == 824 and not res[1]


# ------------------------------------------------------------------ invariants on pipeline outputs
OUT = C.OUT


@pytest.fixture(scope="module")
def grid():
    p = OUT / "clean_history.parquet"
    if not p.exists():
        pytest.skip("run the pipeline first")
    return pd.read_parquet(p)


def test_grain_unique(grid):
    assert not grid.duplicated(["Date", "SKU_ID", "Region"]).any()


def test_units_whole_and_non_negative(grid):
    u = grid.Units_Sold.dropna()
    assert (u >= 0).all() and (u == u.round()).all()


def test_missing_is_never_zero(grid):
    assert grid.loc[grid.is_missing, "Units_Sold"].isna().all()


def test_revenue_reconciles(grid):
    g = grid.dropna(subset=["Units_Sold", "Unit_Price_USD"])
    assert np.allclose(g.Revenue_USD, g.Units_Sold * g.Unit_Price_USD, atol=0.01)


def test_one_price_per_sku_month(grid):
    assert grid.dropna(subset=["Unit_Price_USD"]).groupby(["SKU_ID", "Date"]).Unit_Price_USD.nunique().max() == 1


def test_no_sales_after_eol(grid):
    sm = pd.read_parquet(OUT / "sku_master_clean.parquet").dropna(subset=["EOL_Date"])
    g = grid.merge(sm[["SKU_ID", "EOL_Date"]], on="SKU_ID")
    assert not ((g.Date > g.EOL_Date) & (g.Units_Sold > 0)).any()


def test_labels_are_canonical(grid):
    assert set(grid.Region) <= set(C.REGIONS)
    assert set(grid.Sales_Channel) <= set(C.CHANNELS)
    assert grid.Customer_Name.nunique() == 12


def test_dq_report_written():
    rep = json.loads((OUT / "dq_report.json").read_text())
    assert rep["summary"]["revenue_reconciles_pct_after"] == 100.0
