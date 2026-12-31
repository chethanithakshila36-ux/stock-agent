# Data notes

Source: Yahoo Finance (not an official CSE source). Period ends 2025-12-31 because
the 2026 data is broken.

Removed rows:
- days with zero volume
- copied rows: same close and same volume as the previous trading day
  (Yahoo showed these on days when the CSE was closed, e.g. March-May 2020)

| Stock | First date | Rows | Notes |
|---|---|---|---|
| JKH | 2015-01-02 | 2560 | Adjusted for 10-for-1 split on 2024-10-31 (ratio confirmed; rows during the trading halt removed) |
| COMB | 2015-01-02 | 2576 | No jumps over 20% |
| SAMP | 2015-01-02 | 2565 | Yahoo prices already adjusted for the 2021 3-for-1 split |
| LIOC | 2015-12-15 | 2340 | 228 earlier rows repeat one price, so they are not reliable |
| MELS | 2017-01-05 | 2068 | Listed 30 Dec 2016; older rows are Distilleries (DIST) prices |

Quality counts for each stock: outputs/tables/data_quality.csv
(gaps are counted in weekdays, so public holidays are included).
