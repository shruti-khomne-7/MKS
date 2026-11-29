# Issue catalogue: what the pipeline fixes, and how

Counts are after de-duplication unless marked raw. The authoritative list is `outputs/dq_issues.csv`.

## train.csv
| Issue | Rows | Fix |
|---|---|---|
| Duplicate loads (same Record_ID) | 3,682 IDs (raw); 732 with different units | keep latest Load_Timestamp (rule 2) |
| 7 date formats | 9,821 | parse to YYYY-MM |
| Year 2062 (digit swap of 2026) | 30 | map to 2026 |
| Year/Month disagree with Date | 246 | recompute from Date (rule 1) |
| SKU_ID formats (THM008, HYD_006, PMP-55, leading space) | 3,683 | normalise to FAM-NNN |
| Region spellings (31 variants) | 6,117 | map to 6 regions |
| Blank region | 737 | free region slot that month, else neighbouring Record_IDs, else customer |
| Channel spellings (17 variants) | 3,683 | map to 4 channels |
| Customer spellings (220 variants of 12 names) | 2,455 | fuzzy match to test.csv names (score >= 90) |
| Blank family / description | 1,228 / 982 | from sku_master |
| Blank units | 3,544 | revenue / price (2,545); 0 if revenue is 0 (619); missing if revenue blank too (380) |
| Units with thousands separator | 44 | strip comma |
| Negative units (sign error) | 491 | absolute value |
| Units x10 / x100 / div10 | 282 / 75 / 13 | revenue / price |
| India Jul-Dec 2021 in packs of 10 (price x10, units /10) | 385 | units from revenue; exact count from stockout file where listed |
| Europe Jan-Mar 2022 priced in EUR (price and revenue x0.89) | 498 | convert to USD |
| Price x100 (cents) | 614 | price book |
| Price 0 with units > 0 | 295 | price book |
| Revenue x10 / other mismatch / blank | 412 / 169 / 380 | revenue = units x price |
| ERP migration, Latin America Mar-May 2023: units and revenue blank | 380 | kept as missing, never zero |
| Missing months inside a key's span | 946 | kept as missing; 26 restored from stockout file |

## Other files
| File | Issue | Fix |
|---|---|---|
| macro_indicators.csv | 2022-06 duplicated with different values | keep version closest to neighbours |
| macro_indicators.csv | Auto_Production_YoY_Pct 2019 stored as fraction | x100 |
| macro_indicators.csv | PMI 4.79 in 2023-05 | x10 |
| macro_indicators.csv | 5 blank cells | linear interpolation |
| sku_master.csv | PMP-004 business unit wrong | Advanced Manufacturing (family rule) |
| sku_master.csv | BSS-018 sells 4 months before Launch_Date | keep sales; flag |
| inventory_stockouts.csv | Fill_Rate_Pct inconsistent with its formula | recompute |
| inventory_stockouts.csv | covers ~80% of chip-shortage months | estimate the rest (anomalies stage) |
| events_calendar.csv | mixed date formats; one open-ended event | parse; open-ended runs to May 2028 |
