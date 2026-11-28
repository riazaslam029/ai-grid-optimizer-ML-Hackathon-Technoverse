# FEEDER-24 — Problem Analysis & Technical Architecture

## 1. Problem Understanding
Lahore Distribution Company (LDC) operates **40 radial 11 kV electricity distribution feeders** supplied by **5 grid stations (`GS1`–`GS5`)**. Every evening, the control room must make three operational decisions for the upcoming 24-hour target day (00:00–24:00 PKT):
1. **Task B — Counterfactual Demand Forecasting:** Estimate how much MW each feeder *would* draw every hour if it stayed switched ON for the entire hour (unconstrained demand, not censored meter flow).
2. **Task A — Unplanned Trip Risk Classification:** Estimate the probability (`trip_prob`) and binary alert (`trip_flag`) that at least one unplanned outage starts in each 6-hour block (`0: 00-06`, `1: 06-12`, `2: 12-18`, `3: 18-24`).
3. **Task C — Optimal Load-Shedding Schedule:** Decide a binary `shed` plan (`0/1`) per feeder-hour so station load stays within `available_mw` while minimizing unserved load cost, pick-up surge risks, and operational penalties.

---

## 2. Dataset Inventory & CSV Meanings

| File | Rows (Train / Test) | Columns | Description |
|---|---:|---|---|
| `feeders.csv` | 40 | `feeder_id, grid_station, category, critical, capacity_mw, transformer_age_years, loss_band, priority_weight, commissioned` | Static feeder registry (`8` feeders on GS1/GS3/GS4, `9` on GS2, `7` on GS5; `5` critical feeders with `priority_weight=10.0`). |
| `calendar.csv` | 640 | `date, is_holiday, ramadan` | Daily public holiday and Ramadan indicators (`2025-03-01` to `2026-11-30`). |
| `meter_readings.csv` | 456,963 / 100,303 | `(window_id), feeder_id, ts, load, voltage_kv` | Hourly meter telemetry. `ts` is **UTC** (`2025-02-28 19:00 UTC` = `2025-03-01 00:00 PKT`). |
| `shedding_log.csv` | 24,312 / 6,635 | `(window_id), feeder_id, date, start_time, end_time, type` | Hand-typed scheduled load-shedding intervals (`dd/mm/yyyy`, `HH:MM`, 30-min offsets, midnight crossings). |
| `trip_log.csv` | 4,298 / 1,174 | `(window_id), feeder_id, trip_time, restored_time, cause` | Unplanned outage timestamps (PKT) and optional cause (`overload`, `equipment`, `weather`, or missing). |
| `weather.csv` | 11,688 / 2,880 | `(window_id), ts_local, temp_c, humidity, wind_kmh, rain_mm, cloud_pct, source` | Hourly city weather in PKT. Train is 100% `observed`; test has 168h `observed` + 24h `forecast` per window. |
| `task_a_labels.csv` | 76,572 (train) | `feeder_id, date, block, complaints_24h, trip` | Binary trip start labels (`5.30%` positive rate) + archive `complaints_24h`. |
| `task_a_rows.csv` | 2,400 (test) | `row_id, window_id, feeder_id, date, block, complaints_24h` | 15 windows × 40 feeders × 4 blocks; `complaints_24h` is a `00:00` target-day snapshot. |
| `task_b_rows.csv` | 14,400 (test) | `row_id, window_id, feeder_id, date, hour` | 15 windows × 40 feeders × 24 hours. |
| `station_supply.csv` | 1,800 (test) | `window_id, grid_station, date, hour, available_mw` | Target-day hourly MW generation/supply cap per grid station (`15 × 5 × 24`). |

---

## 3. Relationships & Train/Test Window Structure
- **Relational keys:** `feeder_id` links `meter_readings`, `shedding_log`, `trip_log`, `task_a_*`, and `task_b_rows` to `feeders.csv`; `grid_station` links feeders to `station_supply.csv`; local PKT `date` links to `calendar.csv`; `ts_local` / `ts_pkt` links to `weather.csv`.
- **Training span:** Continuous `2025-03-01` to `2026-06-30` PKT (`487` days; `F40` commissioned `2026-02-01`).
- **Testing span:** `15` independent windows (`window_id` `0..14`), target dates `2026-07-08` through `2026-10-28` (every 8 days). Each window provides **strictly 7 days** (`168` hours) of pre-target history followed by **1 target day** with only weather forecast, `00:00` `complaints_24h`, and `station_supply.csv`.

---

## 4. Target Variables & Official Evaluation Metrics
- **Task A (`submission_a.csv`: `row_id, trip_prob, trip_flag`):** Scored by **ROC-AUC** on `trip_prob` and **F1-score** on `trip_flag` (threshold fixed on local validation before test inference).
- **Task B (`submission_b.csv`: `row_id, demand_mw`):** Scored by **RMSE (MW)** with **$R^2$** reported alongside. Target is unconstrained demand if ON for the entire hour.
- **Task C (`submission_c.csv`: `row_id, shed`):** Replayed against real target-day demand under 6 rules (lower total cost wins):
  1. **Unserved cost:** `real_demand_mw × priority_weight` per shed feeder-hour.
  2. **Overload:** If ON station load exceeds `available_mw`, the station breaker opens; **every** feeder on that station (critical included) loses that hour and pays Rule 1 cost.
  3. **Pick-up surge:** Returning after `k` consecutive intentional shed hours draws `demand × (1 + 0.12 × min(k, 3))` in the first hour back (counts toward overload; overload-lost hours do **not** increment `k`).
  4. **Critical feeders (`critical = 1`):** Shedding is ignored and penalized `+30/hr`.
  5. **Daily limit:** `> 6` shed hours/feeder/day costs `+15` per extra hour.
  6. **Consecutive limit:** `> 2` consecutive shed hours costs `+15` per extra hour.

---

## 5. Identified Data-Quality Traps & Leakage Risks
1. **Unit Reconfigurations (kW vs MW):** 7 train feeders (`F04, F05, F13, F15, F24, F26, F33`) report in kW (up to `11,123`) before mid-series meter reconfiguration cutoffs.
2. **Timezone Offset:** Meter `ts` is UTC while all other files are PKT (`UTC+5`).
3. **Duplicates & Missing Grid Slots:** `2,273` train / `495` test duplicate `(feeder_id, ts)` rows; unsorted order; missing hours (`4,742` train / `992` test slots after reindexing, plus `F40` starting `2026-02-01`).
4. **Censored Zeroes & Partial Hours:** `32,369` train zero-load/zero-voltage rows plus half-hour shedding (`13:30–14:30`) and trip outages attenuate meter flow, while post-shedding hours carry `+12%/+24%/+36%` pick-up spikes.
5. **Hand-Typed Logs:** `shedding_log.csv` uses `dd/mm/yyyy` and contains `1,078` train / `302` test midnight-crossing rows (`end_time < start_time`); `trip_log.csv` has `892` train / `243` test missing `cause` values.
6. **`complaints_24h` Target Leakage:** In train, `complaints_24h` comes from the post-hoc archive (jumps during tripped blocks; univariate AUC `0.884`), whereas in test it is a fixed `00:00` snapshot (identical across all 4 blocks of a day).
7. **Observed vs Forecast Weather:** Train uses `observed` weather while test target days use `forecast` weather.

---

## 6. Proposed Technical Architecture & Model Selection Strategy
- **Shared Cleaning & Feature Layer (`clean.py`, `features.py`):** One code path converts UTC→PKT, detects kW→MW reconfigurations per feeder-period against `capacity_mw`, builds fractional outage masks, strips pick-up surges via `load_mw_nopickup`, and constructs strictly 7-day pre-target window features (`complaints_snap` = `D-1 block 3` in train).
- **Chronological Validation:** 4 rolling time-based folds (`Nov–Dec 25`, `Jan–Feb 26`, `Mar–Apr 26`, `May–Jun 26` holdout), injecting Gaussian weather noise during training to prevent oracle-weather optimism.
- **Model Comparison:** Compare naive baselines, linear models (`Ridge`, `LogisticRegression`), ensemble trees (`RandomForest`, `ExtraTrees`, `HistGradientBoosting`, `LightGBM`), and blends strictly on out-of-time CV metrics, keeping models compact (`< 50 MB`) and inference `< 60 s` CPU.
- **Task C Optimizer:** Exact 6-rule replay simulator (`simulator.py`) + warm-started OR-Tools CP-SAT MILP (`optimizer.py`) modeling Rule 3 pick-up surges, tuned via historical supply-ratio replay sweep (`tune_margin.py`).
