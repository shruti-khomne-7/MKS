"""Paths, label mappings and constants shared by every pipeline stage."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
OUT = ROOT / "outputs"

HIST_START = "2019-01"
HIST_END = "2026-10"
FC_START = "2026-11"
FC_END = "2028-05"
HORIZON = 19

REGIONS = ["North America", "Europe", "Asia Pacific", "India", "Latin America", "Middle East & Africa"]
REGION_MAP = {
    "north america": "North America", "na": "North America", "n. america": "North America",
    "europe": "Europe", "eu": "Europe",
    "asia pacific": "Asia Pacific", "asia-pacific": "Asia Pacific", "apac": "Asia Pacific",
    "india": "India",
    "latin america": "Latin America", "latin-america": "Latin America", "latam": "Latin America",
    "middle east & africa": "Middle East & Africa", "middle east and africa": "Middle East & Africa",
    "mea": "Middle East & Africa", "me&a": "Middle East & Africa",
}
CHANNELS = ["Direct OEM", "Tier-1 Distributor", "Aftermarket", "Export"]
CHANNEL_MAP = {
    "directoem": "Direct OEM", "oemdirect": "Direct OEM",
    "tier1distributor": "Tier-1 Distributor", "t1distributor": "Tier-1 Distributor",
    "aftermarket": "Aftermarket", "export": "Export",
}
FAMILY_BU = {  # rule: each family belongs to exactly one business unit
    "Brake & Safety Systems": "Safety & Compliance",
    "Chassis & Structural": "Advanced Manufacturing",
    "Electrical Assemblies": "Electronics & Controls",
    "Hydraulic Systems": "Fluid Control Group",
    "Powertrain Components": "Power & Drive Systems",
    "Precision Machined Parts": "Advanced Manufacturing",
    "Thermal Management": "Fluid Control Group",
}

# Known windows from the events calendar used by several stages
SURCHARGE = ("2022-07", "2022-12", 1.06)          # EV-027
INDIA_PACK = ("2021-07", "2021-12")               # unit-of-measure error window found in profiling
LATAM_ERP = ("2023-03", "2023-05")                # EV-033
CHIP_SHORTAGE = ("2021-03", "2022-09")            # EV-019, Electrical Assemblies
COVID = ("2020-04", "2020-08")
PRICE_RISE = {"2027": 0.045, "2028": 0.040}       # EV-059, EV-065
ORION_SHUTDOWN = ("Orion Driveline", "North America", ["2027-07", "2027-08"])  # EV-062


def ensure_dirs():
    for p in (INTERIM, OUT):
        p.mkdir(parents=True, exist_ok=True)

# Macro features use only values measured up to the forecast origin (no look-ahead in backtest or forecast).
MACRO_ASOF_ORIGIN = True
