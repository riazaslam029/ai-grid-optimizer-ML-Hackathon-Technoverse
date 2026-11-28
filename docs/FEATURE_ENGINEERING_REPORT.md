# FEEDER-24 — Feature Engineering Report

## 1. Strict Non-Leakage Window Contract
For any target day $D$, **all** dynamic meter, voltage, shedding, and trip features are computed strictly from the 7-day pre-target window $[D - 7\text{d } 00:00,\; D - 1\text{d } 23:00]$ PKT. Target-day inputs are restricted to static feeder specs (`feeders.csv`), calendar flags (`calendar.csv`), target-day weather (`weather.csv`), and the `00:00` complaints snapshot (`complaints_snap`).

## 2. Task B Feature Set (68 Features, `feeder24/features.py`)
- **Static Feeder (9):** `feeder_id`, `grid_station`, `category`, `loss_band` (categorical), `critical`, `capacity_mw`, `transformer_age_years`, `priority_weight`, `days_since_commissioned`.
- **Calendar & Cyclical Time (11):** `hour`, `hour_sin`, `hour_cos`, `dow`, `is_weekend`, `is_friday`, `month`, `doy_sin`, `doy_cos`, `is_holiday`, `ramadan`.
- **Target-Day Weather & Thermal Interactions (15):** `temp_c`, `humidity`, `wind_kmh`, `rain_mm`, `cloud_pct`, daily aggregates (`day_temp_mean/max/min`, `day_humidity_mean`, `day_rain_sum`), `cdd = max(temp_c - 22, 0)`, `hdd = max(18 - temp_c, 0)`, `heat_index_proxy`, `temp_x_hour`, `cdd_x_ramadan`.
- **Weather-vs-History Deltas (5):** `temp_diff_7d`, `day_temp_diff_7d`, `day_temp_diff_d1`, `temp_diff_d1`, `temp_diff_d7`.
- **7-Day Base Load Factor Lags & Stats (23):** Computed on `lf_base = load_mw_nopickup / capacity_mw` (pick-up surges stripped): `lf_7d_mean`, `lf_7d_std`, `lf_7d_max`, `lf_7d_min`, `lf_7d_p90`, `lf_last24h_mean/max`, `lf_recent_trend`, `lf_7d_hr_mean/median/max`, `lf_7d_daytype_hr_mean`, `lf_3d_hr_mean`, `lf_d1`, `lf_d2`, `lf_d3`, `lf_d7`, `lf_d1_m1`, `lf_d1_p1`, plus hierarchical fallback-filled lags (`lf_7d_hr_mean_filled`, `lf_7d_daytype_hr_filled`, `lf_d1_filled`, `lf_d7_filled`).
- **7-Day Telemetry Health (5):** `hist_7d_volt_mean`, `hist_7d_volt_min`, `hist_7d_shed_hours`, `hist_7d_trip_hours`, `hist_7d_uncensored_frac`.

## 3. Task A Feature Set (62 Features, `feeder24/features.py`)
- **Static & Calendar (15):** Same static feeder metadata + `block (0..3)`, `dow`, `is_weekend`, `month`, `is_holiday`, `ramadan`.
- **Leak-Free Complaints Snapshot (1):** `complaints_snap` (`D-1 block 3` in train, `complaints_24h` at `00:00` in test). Raw archive `complaints_24h` was explicitly excluded due to post-hoc target leakage (`0.884` fake univariate AUC vs `0.622` clean `complaints_snap`).
- **Target Block & Daily Weather (14):** `blk_temp_mean/max`, `blk_humidity_mean`, `blk_wind_max/mean`, `blk_rain_sum/max`, `blk_cloud_mean`, `day_temp_max/wind_max/rain_sum`, `blk_temp_diff_7d`, `blk_heat_index`, `is_storm_blk`.
- **Out-of-Fold Task B Demand Stress (3):** `pred_blk_lf_mean`, `pred_blk_lf_max`, `pred_day_lf_max` (generated strictly out-of-fold during CV).
- **7-Day Electrical & Outage History (29):** `lf_7d_mean/max/p90`, `lf_last24h_max`, `hist_blk_lf_mean`, `hist_7d_volt_mean/min/std`, `hist_1d_volt_min`, `hist_blk_volt_min`, `hist_7d_low_volt_hours`, `hist_7d_overload_hours`, `hist_7d_shed_hours`, `shed_hours_1d`, `hist_7d_trip_hours`, `hist_7d_zero_hours`, `trips_7d_count`, `trips_3d_count`, `trips_1d_count`, `trip_dur_7d_sum`, cause counts (`overload`, `equipment`, `weather`, `unknown`), `station_trips_7d/1d_count`, `trips_same_block_7d/1d`, and `hours_since_last_trip`.

## 4. Top Observed Feature Importances
- **Task B (LightGBM split counts):** `feeder_id` (10,478), `day_temp_diff_7d` (2,805), `lf_recent_trend` (2,331), `day_temp_diff_d1` (2,263), `day_humidity_mean` (1,984), `lf_last24h_max` (1,878), `lf_last24h_mean` (1,834).
- **Task A (LightGBM split counts):** `feeder_id` (601), `pred_blk_lf_max` (262), `hours_since_last_trip` (183), `pred_blk_lf_mean` (160), `day_wind_max` (128), `blk_wind_max` (125), `blk_humidity_mean` (111).
- Tree-based and permutation importance charts are saved in `outputs/model_comparison/`.
