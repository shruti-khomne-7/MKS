# Celeris forecasting project: rules for every task

## Business rules (from the brief)
1. Date is authoritative. If Year or Month disagree with it, trust Date.
2. A repeated Record_ID means the row was loaded twice. Keep the row with the latest Load_Timestamp.
3. Units_Sold = 0 means no order. A missing row is NOT a zero.
4. Prices are per SKU, in USD, the same in every region, and change on 1 January, apart from surcharges in the events calendar.
5. No sales after an SKU's EOL_Date, or before a planned launch's Launch_Date.
6. Customers order on their own cycle (monthly, every 2nd month, quarterly) and the cycle can change.
7. The forecast window has no supply limits: forecast unconstrained demand, not shipments.

## Conventions
- Raw files in data/raw are never edited. Every stage reads its inputs and writes Parquet/CSV to data/interim or outputs.
- Every data change is logged (file, column, issue_type, record_id, old, new, rule) in outputs/dq_issues.csv.
- Model features are computed only from data up to the forecast origin (no leakage).
- The dashboard reads only files in outputs/. No hand-typed numbers.
- Known issues are catalogued in docs/issue_catalogue.md.
