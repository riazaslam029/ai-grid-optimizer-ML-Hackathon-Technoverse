# FEEDER-24 — Preprocessing & Data Quality Engineering Report

## 1. Shared Pipeline Architecture (`feeder24/clean.py`, `src/preprocessing/`)
Both model training and inference (`predict.py`, `run.py`, `app.py`) invoke the exact same `load_and_clean(data_dir, mode)` pipeline to eliminate train/serve skew.

### A. Schema & Input Validation
- Validates presence of `feeders.csv`, `calendar.csv`, `meter_readings.csv`, `shedding_log.csv`, `trip_log.csv`, `weather.csv`, plus inference tables (`station_supply.csv`, `task_a_rows.csv`, `task_b_rows.csv`).
- Enforces exact required column sets and verifies grid-station consistency between `feeders.csv` and `station_supply.csv`.

### B. Timestamp Normalization (UTC → PKT) & Overnight Intervals
- **Meter telemetry:** `meter_readings.ts` is recorded in UTC (`2025-02-28 19:00:00` UTC corresponds to `2025-03-01 00:00:00` PKT). Converted via `+5h` offset to `ts_pkt` (`Asia/Karachi`, UTC+5).
- **Logs & weather:** `weather.ts_local`, `trip_log.trip_time`, `trip_log.restored_time`, and `shedding_log` are already in PKT.
- **Shedding logs:** Parsed `dd/mm/yyyy` dates cleanly (`0` parse failures). Identified `1,078` train and `302` test midnight-crossing intervals (`end_time <= start_time`), adding `+1 day` to `end_dt`.

### C. Deduplication, Reindexing & Unit Conversion
- **Duplicates:** Removed `2,273` train and `495` test duplicate `(window_id?, feeder_id, ts_pkt)` records (`0` conflicting load/voltage values among duplicate groups).
- **Hourly grid alignment:** Reindexed every feeder across its active span (`2025-03-01 00:00` to `2026-06-30 23:00` in train, respecting `F40` commissioning on `2026-02-01`; `168h` pre-target grid per test window), flagging `4,742` train and `992` test missing slots.
- **Per-feeder unit reconfiguration (kW → MW):** Algorithmically detected segments where positive loads exceed `3.5 × capacity_mw` and rolling/segment medians confirm kW units, converting **7 train feeder-periods** back to MW:
  - `F04` (`≤ 2025-11-01 04:00`, `5,489` rows), `F05` (`≤ 2025-09-08 22:00`, `4,347` rows), `F13` (`≤ 2025-10-27 12:00`, `5,552` rows), `F15` (`≤ 2026-01-21 17:00`, `7,261` rows), `F24` (`≤ 2025-08-21 04:00`, `3,860` rows), `F26` (`≤ 2025-10-26 01:00`, `4,904` rows), `F33` (`≤ 2025-09-21 08:00`, `4,295` rows).
  - Post-fix uncensored `load_mw / capacity_mw` range: `[0.025, 1.538]` (train), `[0.0, 1.650]` (test).
- **Weather bounds & trip causes:** Clamped impossible weather values (`0` clamped in train/test) and imputed missing `trip_log.cause` (`892` train, `243` test) as `"unknown"`.

---

## 2. Outage-Aware Demand Target Reconstruction (Task B)
Meter `load` reflects actual delivered energy, NOT counterfactual unconstrained demand:
1. **Fractional Outage Masking:** Computed exact hourly overlap fractions `shed_frac ∈ [0, 1]` and `trip_frac ∈ [0, 1]` (capturing 30-minute starts such as `13:30–14:30`, where meter flow drops to ~50% of demand).
2. **Link Drops / Zero-Outages:** Flagged `is_zero_outage = (load <= 0) | (voltage_kv <= 0) | missing` (`36,960` train rows including gaps).
3. **Uncensored Training Set:** Kept strictly **fully uncensored hours** (`is_uncensored`: `load > 0`, `voltage_kv > 0`, `shed_frac == 0`, `trip_frac == 0`) yielding **`401,134` reliable hours** (`395,277` with ≥24h prior history). Ambiguous/censored hours are never fabricated as `0` demand targets.
4. **Pick-up Surge Normalization (`k_prev_shed`):** Verified empirically that returning after `k` shed hours boosts meter load by `1.119x` (`k=1`) and `1.255x` (`k=2`), matching `1 + 0.12 × min(k, 3)`. Computed `load_mw_nopickup = load_mw / (1 + 0.12 × k_prev_shed)` so Task B predicts clean base demand and historical lags are free of pick-up inflation.
