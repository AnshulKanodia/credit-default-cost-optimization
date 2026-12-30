# Before vs. After Database Cleaning Summary

Dataset: **UCI Default of Credit Card Clients (Taiwan, ID 350)**

| Metric | Before Cleaning | After Cleaning | Action / Note |
| --- | --- | --- | --- |
| Total Records (Rows) | 30,000 | 29,965 | -35 exact duplicates removed |
| Columns (Features + Target) | 25 (incl. ID) | 24 (ID dropped) | Renamed PAY_0 -> PAY_1, target -> DEFAULT |
| Missing Values (NaN Cells) | 0 | 0 | No imputation required |
| Exact Duplicate Rows (excl. ID) | 35 | 0 | Deduplicated (keep='first') |
| Feature-Only Conflicting-Label Rows | 21 | 21 | Retained (valid coarse-feature collisions) |
| Undocumented EDUCATION {0,5,6} | 345 | 0 | Consolidated to code 4 (Others) |
| Undocumented MARRIAGE {0} | 54 | 0 | Consolidated to code 3 (Others) |
| PAY_* Code -2 / 0 (Rows w/ Any) | 6,561 / 21,173 | 6,531 / 21,173 | Preserved (inactive / revolving signal) |
| Negative BILL_AMT Rows (Credit Bal.) | 1,930 | 1,930 | Preserved; signed log1p handles negatives |
| Non-Default Class (DEFAULT = 0) | 23,364 (77.88%) | 23,335 (77.87%) | -29 rows |
| Default Class (DEFAULT = 1) | 6,636 (22.12%) | 6,630 (22.13%) | -6 rows |
| Imbalance Ratio (Non-Def : Def) | 3.52 : 1 | 3.52 : 1 | Class balance preserved |
| Max |Skewness| (Monetary Cols) | 30.45 | 2.09 (log1p) | Mean |skew|: 8.85 -> 1.37 |

> **Note on Scaling & Leakage:** The canonical file `credit_card_default_cleaned.csv` retains raw monetary magnitudes (TWD) for cost-sensitive dollar-loss calculations and tree-based models. The companion file `credit_card_default_log_transformed.csv` applies only stateless monotonic transforms (`log1p` / `signed_log1p`). Stateful scalers such as `RobustScaler` are fit exclusively inside the training split during Weeks 2–3.
