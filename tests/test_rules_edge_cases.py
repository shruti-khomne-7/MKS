"""Launch ramp and EOL taper must not produce NaN/inf when a denominator is zero or missing."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from celeris import postprocess as PP  # noqa: E402


def _hist(rows):
    return pd.DataFrame(rows, columns=["SKU_ID", "Region", "Date", "demand"])


def _months(a, b):
    return [str(p) for p in pd.period_range(a, b, freq="M")]


def test_ramp_curve_skips_zero_predecessor():
    # predecessor OLD never sold in the successor's region before launch -> no usable ratio -> flat ramp of 1
    rows = [("OLD", "Europe", m, 10.0) for m in _months("2023-01", "2024-12")]
    rows += [("NEW", "India", m, 5.0) for m in _months("2024-01", "2025-06")]
    sm = pd.DataFrame({"SKU_ID": ["OLD", "NEW"], "Replaces_SKU": [np.nan, "OLD"], "Launch_Date": ["2015-01", "2024-01"]})
    r = PP.ramp_curve(_hist(rows), sm)
    assert np.isfinite(r[["p10", "p50", "p90"]].values).all()
    assert (r.p50 == 1.0).all() and (r.pairs == 0).all()


def test_ramp_curve_ignores_missing_predecessor():
    rows = [("NEW", "India", m, 5.0) for m in _months("2024-01", "2025-06")]
    sm = pd.DataFrame({"SKU_ID": ["NEW"], "Replaces_SKU": ["GHOST"], "Launch_Date": ["2024-01"]})
    r = PP.ramp_curve(_hist(rows), sm)
    assert np.isfinite(r[["p10", "p50", "p90"]].values).all()


def test_eol_taper_zero_history_and_missing_sku():
    rows = [("A", "Europe", m, 0.0) for m in _months("2023-01", "2024-06")]  # no demand before EOL
    sm = pd.DataFrame({"SKU_ID": ["A", "B"], "EOL_Date": ["2024-06", "2024-06"]})  # B has no history at all
    taper, ratios = PP.eol_taper(_hist(rows), sm)
    assert taper == 1.0 and ratios == []
