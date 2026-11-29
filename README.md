# Celeris Automobili: demand forecasting & planning control tower

Cleans the raw ERP extract, separates data errors from real events, rebuilds unconstrained demand, forecasts
every SKU x region for Nov 2026 to May 2028 with P10/P50/P90 ranges, and serves a planning dashboard.

**Live dashboard:** https://celeris-control-towerr.streamlit.app

## Run it

```bash
# 1. copy the 7 competition CSVs into data/raw/
pip install -r requirements.txt
python run_pipeline.py          # raw CSVs in data/raw -> everything in outputs/ (about 15 min on 2 cores)
pytest -q                       # 84 tests: cleaning rules, output invariants, submission, edge cases, every dashboard page
streamlit run app/Home.py       # dashboard at http://localhost:8501
```

The zip already contains a full set of `outputs/`, so the dashboard runs straight away, before you rerun anything.

`python run_pipeline.py --stage clean` runs one stage; `--skip-backtest` reuses the last backtest.

## Pipeline

| Stage | Module | Writes |
|---|---|---|
| 1 Clean | `src/celeris/clean.py` | `clean_history.parquet`, `dq_issues.csv` (one line per change), `dq_report.json`, clean macro / master / stockouts / events |
| 2 Anomalies | `src/celeris/anomalies.py` | `demand_history.parquet` (shipped, unconstrained `demand`, `demand_model`), `anomaly_register.csv`, `event_effects.csv` |
| 3-4 Features, models, backtest | `src/celeris/forecast.py` | `backtest.parquet`, `backtest_metrics.csv` |
| 4 Final models | `src/celeris/final.py` | P10/P50/P90 models, `quantile_calibration.json`, `quantile_coverage.csv`, `feature_importance.csv`, `whatif_pmi.parquet`, `macro_leadlag*.csv` |
| 5 Rules and submission | `src/celeris/postprocess.py` | `forecasts.parquet`, `forecast_hierarchy.csv`, `launch_ramp.csv`, `submission.csv` |

Business rules from the brief are in `CLAUDE.md`; every data fix is listed in `docs/issue_catalogue.md`.

## Method in brief

- **Cleaning.** A price book (one price per SKU-year, +6% in the Jul-Dec 2022 surcharge) plus units x price = revenue
  lets the pipeline repair units, price and revenue instead of dropping rows. Revenue reconciles on 97.9% of raw rows
  and 100% after cleaning; cleaned units match the stockout file's shipped units on 100% of overlapping months.
- **Unconstrained demand.** Listed stockout months use requested units; the following month has its carried-in
  backorder removed; chip-shortage months missing from the stockout file are estimated from listed keys.
- **Model.** One global LightGBM (L1 loss, i.e. the median, which minimises WAPE) trained directly for horizons
  1-19 on features known at the forecast origin: recent levels, the customer's ordering cycle and phase, same month
  last year, holiday days by region, months to end of life, macro indicators as last measured at the origin
  (no look-ahead: the window's macro path is never fed to the model), and family / region / channel /
  customer / powertrain. Targets are scaled by each key's level and weighted by it, so the loss matches WAPE.
- **Backtest.** 5 rolling origins (Apr 2023 to Mar 2025), 19 months each, scored on unconstrained demand:
  LightGBM 29.6% WAPE (bias -3.7%) vs seasonal naive 37.0%, cycle-aware 35.4%, 12-month average 49.8%.
  Leak-free: with future macro values the same backtest would read 29.0% (`outputs/backtest_macro_check.csv`).
- **Business rules.** New launches = predecessor's level *in each of the successor's regions* x ramp-up curve
  learned from 6 past replacements (successors sell in only 3-4 of the predecessor's 6 regions in test.csv; region-matched
  transfer predicted past successors about twice as well as moving the total);
  end of life tapered then 0 (rule 5); lost accounts 0; Orion North America Jul-Aug 2027 shutdown x0.2
  (the measured Nexon strike analog).
- **Ranges.** Quantile models for P10/P90, refit at all 5 backtest origins and rescaled per horizon bucket
  (1-3, 4-6, 7-12, 13-19 months). Scored leave-one-origin-out: 10.3% of actuals below P10, 10.4% above P90,
  79% inside, on target in every horizon bucket; by region 75-81% inside (`outputs/quantile_coverage*.csv`).
  Totals use ranges measured on totals in the backtest, because errors are correlated across SKUs. P50 adds up
  exactly across business unit, family and region.

## Validation checks

| Check | Result |
|---|---|
| No future data in the backtest | Macro features frozen at the forecast origin (`MACRO_ASOF_ORIGIN`); all other features use data up to the origin or the calendar/master. WAPE 29.0% -> 29.6% once fixed |
| P10/P90 calibrated across horizons and origins | Held-out coverage 10.3% below P10 / 10.4% above P90; each horizon bucket within 10.1-10.6%; inside-range by origin 77-83%, by region 75-81% (MEA lowest) |
| Every new SKU has a valid predecessor | PMP-020 <- PMP-003, PTC-029 <- PTC-005, THM-012 <- THM-001; all EOL Announced, zero before launch, region-matched |
| Zero / missing denominators | Ramp skips pairs with no predecessor base; EOL taper skips SKUs with no prior demand (defaults to no taper); launches fall back to the family median when the predecessor is missing; 3 edge-case tests |
| Rows dropped in cleaning | 737 blank regions, all inferred (529 only free slot, 205 neighbouring records, 3 customer); 0 dropped. Shown in Data health |
| Price escalation | One price per SKU in 2026; x1.045 from Jan 2027 and x1.045 x 1.040 from Jan 2028 (events EV-059, EV-065); past rises matched the calendar within 0.05 pt |
| Dashboard shows the latest outputs | Cache keyed on file timestamp and size; sidebar shows the forecast run time and the md5 of submission.csv |

## Dashboard (one app, two parts, shared filters: family, SKU, region, channel, customer)

`streamlit run app/Home.py` opens one app whose sidebar is grouped the way the brief asks:

- **Both parts:** Executive overview (units and revenue from history into the forecast on one timeline, mix by family, region and channel, headline 19-month forecast)
- **Training data:** Data health, Demand explorer (drill-down family → SKU → region → customer, seasonality, zero months, lifecycle), Anomaly monitor (flagged points on the series with type, reason and action)
- **Prediction:** Forecast & accuracy (forecast vs history, backtest WAPE and bias by family, region and horizon)
- **Optional views:** Procurement plan (P90), Exception list, Lifecycle, Stockouts and lost sales, Macro lead/lag, What-if PMI -3, Data download

Every number is read from `outputs/`; history and forecast always share one timeline with the forecast window shaded.
