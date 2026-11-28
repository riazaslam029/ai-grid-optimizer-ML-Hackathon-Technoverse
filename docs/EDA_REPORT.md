# FEEDER-24 — Exploratory Data Analysis Report

All findings below are verified directly against `data/feeders.csv`, `data/calendar.csv`, `data/train/*`, and `data/test/*`, and visualized in `notebooks/01_data_understanding_and_eda.ipynb` (`outputs/eda/`).

## 1. Dataset Coverage & Schema Summary
- **Feeders (`feeders.csv`, 40 rows):** `8` feeders each on `GS1`, `GS3`, `GS4`; `9` on `GS2`; `7` on `GS5`. Categories: `residential`, `commercial`, `mixed`, `industrial`. Rated capacities span `3.37–10.89 MW`. Five critical feeders (`F04, F05, F08, F16, F22`) carry `priority_weight = 10.0`. `F40` was commissioned `2026-02-01` (all others `1993–2022`).
- **Train (`2025-03-01` to `2026-06-30` PKT, 487 days):** `456,963` meter readings, `24,312` shedding records, `4,298` trip records, `11,688` weather hours, `76,572` Task A block labels (`5.30%` positive rate).
- **Test (`15` windows `0..14`, target dates `2026-07-08` to `2026-10-28`):** `100,303` meter readings, `6,635` shedding records, `1,174` trip records, `2,880` weather rows (`2,520` observed + `360` forecast), `1,800` station supply rows, `2,400` Task A rows, `14,400` Task B rows.

## 2. Verified Data Traps & Empirical Discoveries
1. **kW → MW Unit Reconfigurations:** 7 train feeders (`F04, F05, F13, F15, F24, F26, F33`) report in kW (max `11,123.0`) before discrete mid-series reconfiguration dates (`Aug 2025 – Jan 2026`), dropping cleanly by `1000×` thereafter. After per-feeder reconfiguration scaling, uncensored `load_mw / capacity_mw` lies within `[0.025, 1.538]` (train) and `[0.000, 1.650]` (test).
2. **UTC vs PKT Offset:** Train meter `ts` starts at `2025-02-28 19:00:00` UTC (`= 2025-03-01 00:00:00` PKT), matching `weather.ts_local` (`2025-03-01 00:00` PKT). Shifting meter `ts` by `+5h` aligns daily peaks and outage windows.
3. **Duplicates & Missing Hours:** `2,273` duplicate `(feeder_id, ts)` rows in train and `495` in test (`0` conflicting values among duplicate groups). Reindexing onto hourly grids reveals `4,742` train and `992` test missing slots.
4. **Censoring & Pick-up Surges:** `32,369` train rows have `load = 0` and `voltage_kv = 0` identically; `shed_frac == 0.5` reduces mean load factor to `0.263`. In uncensored hours immediately after shedding, median `load / load_lag24` jumps to **`1.1190`** (`k=1`) and **`1.2552`** (`k=2`) vs **`1.0005`** (`k=0`), empirically confirming Rule 3 (`1 + 0.12 × min(k, 3)`).
5. **Log Format Quirks:** `shedding_log.csv` uses `dd/mm/yyyy` dates, `1.0–2.0h` durations with `00`/`30`-min starts, and `1,078` train / `302` test overnight (`end < start`) intervals. `trip_log.csv` durations span `0.67–4.00h` (mean `2.33h`), with `892` train / `243` test missing `cause` entries; Task A labels match `trip_log.csv` with `0 / 76,572` mismatches.
6. **`complaints_24h` Leakage:** In train, `complaints_24h` varies across blocks within the same day (`17,083 / 19,143` days) and jumps during tripped blocks (univariate AUC `0.884`). In test, `complaints_24h` is identical across all 4 blocks of a target day (`0 / 600` vary), confirming it is a `00:00` pre-target snapshot. Using `D-1 block 3` in train recovers the clean snapshot (`mean 2.61` in Jul–Oct vs `2.84` in test, adversarial AUC `0.504`).
7. **Supply Tightness (Task C):** Test `available_mw / predicted_station_demand` has mean `0.990`, min `0.666`, 25th percentile `0.867`—requiring active peak-hour load shedding, while `available_mw >= critical_demand` holds in `1,800 / 1,800` hours.

## 3. Generated Visualizations (`outputs/eda/`)
20 labeled visualizations (`01_meter_load_distributions.png` through `20_correlation_matrix.png`) are saved in `outputs/eda/` with full interpretations in `notebooks/01_data_understanding_and_eda.ipynb`.
