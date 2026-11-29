"""Smoke-test every dashboard page: it must render without exceptions, with and without filters."""
from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = Path(__file__).resolve().parents[1] / "app"
PAGES = [APP / "Home.py"] + sorted((APP / "pages").glob("*.py"))


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_page_renders(page):
    if not (APP.parent / "outputs" / "forecasts.parquet").exists():
        pytest.skip("run the pipeline first")
    at = st_testing.AppTest.from_file(str(page), default_timeout=120)
    at.run()
    assert not at.exception, at.exception


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_page_with_filters(page):
    if not (APP.parent / "outputs" / "forecasts.parquet").exists():
        pytest.skip("run the pipeline first")
    at = st_testing.AppTest.from_file(str(page), default_timeout=120)
    at.session_state["f_family"] = ["Electrical Assemblies"]
    at.session_state["f_region"] = ["India"]
    at.run()
    assert not at.exception, at.exception
