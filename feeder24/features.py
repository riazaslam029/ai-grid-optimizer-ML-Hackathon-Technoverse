"""Leak-free feature engineering for Task B (hourly demand) and Task A (block trip risk).

Strictly enforces the 7-day pre-target window contract: for any target day D,
meter/shedding/trip features come ONLY from [D - 7 days 00:00, D - 1 day 23:00],
combined with target day D weather (observed in train with optional forecast noise,
forecast in test), calendar, and static feeder metadata.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from clean import CleanedDataset


CAT_COLS_B = ["feeder_id", "grid_station", "category", "loss_band"]
CAT_COLS_A = ["feeder_id", "grid_station", "category", "loss_band"]


def _add_calendar_weather_features(
    df: pd.DataFrame,
    weather_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    has_window: bool,
    rng: Optional[np.random.Generator] = None,
    add_weather_noise: bool = False,
) -> pd.DataFrame:
    """Join target-day hourly weather + calendar and compute thermal/time features."""
    w = weather_df.copy()
    if add_weather_noise and rng is not None:
        # Emulate 24h weather forecast uncertainty during training
        w["temp_c"] = w["temp_c"] + rng.normal(0.0, 1.2, size=len(w))
        w["humidity"] = np.clip(w["humidity"] + rng.normal(0.0, 5.0, size=len(w)), 5.0, 100.0)
        w["wind_kmh"] = np.clip(w["wind_kmh"] + rng.normal(0.0, 2.5, size=len(w)), 0.0, 200.0)
        w["cloud_pct"] = np.clip(w["cloud_pct"] + rng.normal(0.0, 10.0, size=len(w)), 0.0, 100.0)

    w["date_str"] = w["ts_pkt"].dt.strftime("%Y-%m-%d")
    w["hour"] = w["ts_pkt"].dt.hour

    w_keys = ["window_id", "date_str"] if has_window else ["date_str"]
    w_daily = (
        w.groupby(w_keys, as_index=False)
        .agg(
            day_temp_mean=("temp_c", "mean"),
            day_temp_max=("temp_c", "max"),
            day_temp_min=("temp_c", "min"),
            day_humidity_mean=("humidity", "mean"),
            day_wind_max=("wind_kmh", "max"),
            day_rain_sum=("rain_mm", "sum"),
        )
    )
    w = w.merge(w_daily, on=w_keys, how="left")

    join_w_keys = ["window_id", "date_str", "hour"] if has_window else ["date_str", "hour"]
    df = df.merge(
        w[join_w_keys + [
            "temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct",
            "day_temp_mean", "day_temp_max", "day_temp_min",
            "day_humidity_mean", "day_wind_max", "day_rain_sum",
        ]],
        on=join_w_keys,
        how="left",
    )

    cal_sub = calendar_df[["date", "is_holiday", "ramadan"]].rename(columns={"date": "date_str"})
    df = df.merge(cal_sub, on="date_str", how="left")
    df["is_holiday"] = df["is_holiday"].fillna(0).astype(int)
    df["ramadan"] = df["ramadan"].fillna(0).astype(int)

    dt = pd.to_datetime(df["date_str"])
    df["dow"] = dt.dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["is_friday"] = (df["dow"] == 4).astype(int)
    df["month"] = dt.dt.month
    doy = dt.dt.dayofyear
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    df["hour_sin"] = np.sin(2.0 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * df["hour"] / 24.0)

    df["cdd"] = np.maximum(df["temp_c"] - 22.0, 0.0)
    df["hdd"] = np.maximum(18.0 - df["temp_c"], 0.0)
    df["heat_index_proxy"] = df["temp_c"] + 0.1 * df["humidity"]
    df["temp_x_hour"] = df["temp_c"] * df["hour"]
    df["cdd_x_ramadan"] = df["cdd"] * df["ramadan"]
    return df


def _build_window_history_summary_test(ds: CleanedDataset) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build 7-day history summaries for test-layout windows (vectorized)."""
    meter = ds.meter.merge(
        ds.feeders[["feeder_id", "grid_station", "capacity_mw"]],
        on="feeder_id",
        how="left",
    )
    meter["lf_base"] = meter["load_mw_nopickup"] / meter["capacity_mw"]
    meter["hour"] = meter["ts_pkt"].dt.hour
    meter["date_dt"] = meter["ts_pkt"].dt.floor("D")
    meter["dow"] = meter["ts_pkt"].dt.dayofweek
    meter["is_weekend"] = (meter["dow"] >= 5).astype(int)
    meter["block"] = meter["hour"] // 6

    # Target date per window
    win_targets = (
        ds.task_b_rows[["window_id", "date"]]
        .drop_duplicates()
        .assign(target_dt=lambda d: pd.to_datetime(d["date"]))
    )
    meter = meter.merge(win_targets[["window_id", "target_dt"]], on="window_id", how="left")
    meter["days_ago"] = (meter["target_dt"] - meter["date_dt"]).dt.days
    meter["target_is_weekend"] = (meter["target_dt"].dt.dayofweek >= 5).astype(int)

    # Weather history
    w_hist = ds.weather.merge(win_targets[["window_id", "target_dt"]], on="window_id", how="left")
    w_hist["date_dt"] = w_hist["ts_pkt"].dt.floor("D")
    w_hist["hour"] = w_hist["ts_pkt"].dt.hour
    w_hist["days_ago"] = (w_hist["target_dt"] - w_hist["date_dt"]).dt.days
    w_hist_7d = w_hist[(w_hist["days_ago"] >= 1) & (w_hist["days_ago"] <= 7)]

    w_7d_overall = w_hist_7d.groupby("window_id", as_index=False).agg(
        hist_7d_temp_mean=("temp_c", "mean"),
    )
    w_d1_overall = w_hist_7d[w_hist_7d["days_ago"] == 1].groupby("window_id", as_index=False).agg(
        hist_d1_temp_mean=("temp_c", "mean"),
    )
    w_7d_hr = w_hist_7d.groupby(["window_id", "hour"], as_index=False).agg(
        hist_7d_hr_temp_mean=("temp_c", "mean"),
    )
    w_d1_hr = w_hist_7d[w_hist_7d["days_ago"] == 1][["window_id", "hour", "temp_c"]].rename(
        columns={"temp_c": "hist_d1_hr_temp"}
    )
    w_d7_hr = w_hist_7d[w_hist_7d["days_ago"] == 7][["window_id", "hour", "temp_c"]].rename(
        columns={"temp_c": "hist_d7_hr_temp"}
    )

    # 1. Per-(window_id, feeder_id) overall 7d stats
    pos_v = np.where((meter["voltage_kv"] > 0) & meter["voltage_kv"].notna(), meter["voltage_kv"], np.nan)
    meter["pos_volt"] = pos_v
    meter["is_low_volt"] = ((meter["voltage_kv"] > 0) & (meter["voltage_kv"] < 10.65)).astype(int)
    meter["is_overload_hr"] = (meter["load_mw_nopickup"] > meter["capacity_mw"]).astype(int)

    wf_stats = meter.groupby(["window_id", "feeder_id"], as_index=False).agg(
        lf_7d_mean=("lf_base", "mean"),
        lf_7d_std=("lf_base", "std"),
        lf_7d_max=("lf_base", "max"),
        lf_7d_min=("lf_base", "min"),
        lf_7d_p90=("lf_base", lambda s: float(np.nanpercentile(s.dropna(), 90)) if s.notna().any() else np.nan),
        hist_7d_volt_mean=("pos_volt", "mean"),
        hist_7d_volt_min=("pos_volt", "min"),
        hist_7d_volt_std=("pos_volt", "std"),
        hist_7d_low_volt_hours=("is_low_volt", "sum"),
        hist_7d_overload_hours=("is_overload_hr", "sum"),
        hist_7d_shed_hours=("shed_frac", "sum"),
        hist_7d_trip_hours=("trip_frac", "sum"),
        hist_7d_zero_hours=("is_zero_outage", "sum"),
        hist_7d_uncensored_frac=("is_uncensored", "mean"),
    )

    d1 = meter[meter["days_ago"] == 1].groupby(["window_id", "feeder_id"], as_index=False).agg(
        lf_last24h_mean=("lf_base", "mean"),
        lf_last24h_max=("lf_base", "max"),
        hist_1d_volt_min=("pos_volt", "min"),
        shed_hours_1d=("shed_frac", "sum"),
    )
    wf_stats = wf_stats.merge(d1, on=["window_id", "feeder_id"], how="left")
    wf_stats = wf_stats.merge(w_7d_overall, on="window_id", how="left")
    wf_stats = wf_stats.merge(w_d1_overall, on="window_id", how="left")

    # 2. Per-(window_id, feeder_id, hour) stats & lags
    wfh_stats = meter.groupby(["window_id", "feeder_id", "hour"], as_index=False).agg(
        lf_7d_hr_mean=("lf_base", "mean"),
        lf_7d_hr_median=("lf_base", "median"),
        lf_7d_hr_max=("lf_base", "max"),
    )
    # Same daytype (weekend vs weekday) mean
    same_dt = meter[meter["is_weekend"] == meter["target_is_weekend"]]
    wfh_dt = same_dt.groupby(["window_id", "feeder_id", "hour"], as_index=False).agg(
        lf_7d_daytype_hr_mean=("lf_base", "mean"),
    )
    wfh_stats = wfh_stats.merge(wfh_dt, on=["window_id", "feeder_id", "hour"], how="left")

    # Recent 3-day same-hour mean
    prev3 = meter[meter["days_ago"] <= 3].groupby(["window_id", "feeder_id", "hour"], as_index=False).agg(
        lf_3d_hr_mean=("lf_base", "mean"),
    )
    wfh_stats = wfh_stats.merge(prev3, on=["window_id", "feeder_id", "hour"], how="left")

    # Exact day lags d1, d2, d3, d7 and d1 +/- 1h
    for lag in [1, 2, 3, 7]:
        lag_df = meter[meter["days_ago"] == lag][["window_id", "feeder_id", "hour", "lf_base"]].rename(
            columns={"lf_base": f"lf_d{lag}"}
        )
        wfh_stats = wfh_stats.merge(lag_df, on=["window_id", "feeder_id", "hour"], how="left")

    # d1 hour-1 and hour+1
    d1_raw = meter[meter["days_ago"] == 1][["window_id", "feeder_id", "hour", "lf_base"]].copy()
    d1_m1 = d1_raw.copy()
    d1_m1["hour"] = (d1_m1["hour"] + 1) % 24
    d1_m1 = d1_m1.rename(columns={"lf_base": "lf_d1_m1"})
    d1_p1 = d1_raw.copy()
    d1_p1["hour"] = (d1_p1["hour"] - 1) % 24
    d1_p1 = d1_p1.rename(columns={"lf_base": "lf_d1_p1"})
    wfh_stats = wfh_stats.merge(d1_m1, on=["window_id", "feeder_id", "hour"], how="left")
    wfh_stats = wfh_stats.merge(d1_p1, on=["window_id", "feeder_id", "hour"], how="left")

    wfh_stats = wfh_stats.merge(w_7d_hr, on=["window_id", "hour"], how="left")
    wfh_stats = wfh_stats.merge(w_d1_hr, on=["window_id", "hour"], how="left")
    wfh_stats = wfh_stats.merge(w_d7_hr, on=["window_id", "hour"], how="left")

    # 3. Per-(window_id, feeder_id, block) stats for Task A
    wfb_stats = meter.groupby(["window_id", "feeder_id", "block"], as_index=False).agg(
        hist_blk_lf_mean=("lf_base", "mean"),
        hist_blk_volt_min=("pos_volt", "min"),
    )

    # Trip log 7d features per (window_id, feeder_id, block)
    trips = ds.trip_log.merge(win_targets[["window_id", "target_dt"]], on="window_id", how="left")
    trips["trip_date_dt"] = trips["trip_dt"].dt.floor("D")
    trips["days_ago"] = (trips["target_dt"] - trips["trip_date_dt"]).dt.days
    trips["trip_block"] = trips["trip_dt"].dt.hour // 6
    trips["dur_h"] = (trips["restored_dt"] - trips["trip_dt"]).dt.total_seconds() / 3600.0
    trips = trips[(trips["days_ago"] >= 1) & (trips["days_ago"] <= 7)].copy()
    trips = trips.merge(ds.feeders[["feeder_id", "grid_station"]], on="feeder_id", how="left")

    t_wf = trips.groupby(["window_id", "feeder_id"], as_index=False).agg(
        trips_7d_count=("trip_dt", "count"),
        trips_3d_count=("days_ago", lambda s: int((s <= 3).sum())),
        trips_1d_count=("days_ago", lambda s: int((s == 1).sum())),
        trip_dur_7d_sum=("dur_h", "sum"),
        last_trip_dt=("trip_dt", "max"),
        trips_cause_overload_7d=("cause", lambda s: int((s == "overload").sum())),
        trips_cause_equipment_7d=("cause", lambda s: int((s == "equipment").sum())),
        trips_cause_weather_7d=("cause", lambda s: int((s == "weather").sum())),
        trips_cause_unknown_7d=("cause", lambda s: int((s == "unknown").sum())),
    )
    t_st = trips.groupby(["window_id", "grid_station"], as_index=False).agg(
        station_trips_7d_count=("trip_dt", "count"),
        station_trips_1d_count=("days_ago", lambda s: int((s == 1).sum())),
    )
    t_wfb = trips.groupby(["window_id", "feeder_id", "trip_block"], as_index=False).agg(
        trips_same_block_7d=("trip_dt", "count"),
        trips_same_block_1d=("days_ago", lambda s: int((s == 1).sum())),
    ).rename(columns={"trip_block": "block"})

    wf_stats = wf_stats.merge(t_wf, on=["window_id", "feeder_id"], how="left")
    wf_stats = wf_stats.merge(
        ds.feeders[["feeder_id", "grid_station"]], on="feeder_id", how="left"
    ).merge(t_st, on=["window_id", "grid_station"], how="left").drop(columns=["grid_station"])
    wfb_stats = wfb_stats.merge(t_wfb, on=["window_id", "feeder_id", "block"], how="left")

    return wf_stats, wfh_stats, wfb_stats


def _build_continuous_history_summary_train(ds: CleanedDataset) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Vectorized 7-day rolling features for continuous training timeline.

    For every target date D, features depend ONLY on [D-7d 00:00 .. D-1d 23:00],
    matching test 7-day window computation identically.
    """
    meter = ds.meter.merge(
        ds.feeders[["feeder_id", "grid_station", "capacity_mw"]],
        on="feeder_id",
        how="left",
    ).sort_values(["feeder_id", "ts_pkt"]).reset_index(drop=True)

    meter["lf_base"] = meter["load_mw_nopickup"] / meter["capacity_mw"]
    meter["hour"] = meter["ts_pkt"].dt.hour
    meter["date_dt"] = meter["ts_pkt"].dt.floor("D")
    meter["dow"] = meter["ts_pkt"].dt.dayofweek
    meter["is_weekend"] = (meter["dow"] >= 5).astype(int)
    meter["block"] = meter["hour"] // 6
    meter["pos_volt"] = np.where((meter["voltage_kv"] > 0) & meter["voltage_kv"].notna(), meter["voltage_kv"], np.nan)
    meter["is_low_volt"] = ((meter["voltage_kv"] > 0) & (meter["voltage_kv"] < 10.65)).astype(int)
    meter["is_overload_hr"] = (meter["load_mw_nopickup"] > meter["capacity_mw"]).astype(int)
    meter["zero_int"] = meter["is_zero_outage"].astype(int)
    meter["uncens_int"] = meter["is_uncensored"].astype(int)

    # 1. Daily aggregates per (feeder_id, date_dt), then rolling 7 days shifted by 1 day!
    daily_f = meter.groupby(["feeder_id", "date_dt"], as_index=False).agg(
        lf_sum=("lf_base", "sum"),
        lf_cnt=("lf_base", "count"),
        lf_sq_sum=("lf_base", lambda s: float(np.nansum(np.square(s.to_numpy(dtype=np.float64))))),
        lf_max=("lf_base", "max"),
        lf_min=("lf_base", "min"),
        lf_p90_d=("lf_base", lambda s: float(np.nanpercentile(s.dropna(), 90)) if s.notna().any() else np.nan),
        volt_sum=("pos_volt", "sum"),
        volt_cnt=("pos_volt", "count"),
        volt_min=("pos_volt", "min"),
        low_v_sum=("is_low_volt", "sum"),
        ovl_sum=("is_overload_hr", "sum"),
        shed_sum=("shed_frac", "sum"),
        trip_sum=("trip_frac", "sum"),
        zero_sum=("zero_int", "sum"),
        uncens_sum=("uncens_int", "sum"),
        n_rows=("lf_base", "size"),
    ).sort_values(["feeder_id", "date_dt"])

    # Compute exact rolling 7-day features ending at D-1 by reindexing each feeder to daily grid
    all_dates = pd.date_range(daily_f["date_dt"].min(), daily_f["date_dt"].max() + pd.Timedelta(days=1), freq="1D")
    # Weather daily
    w = ds.weather.copy()
    w["date_dt"] = w["ts_pkt"].dt.floor("D")
    w["hour"] = w["ts_pkt"].dt.hour
    w_daily = w.groupby("date_dt", as_index=False).agg(w_temp_mean=("temp_c", "mean")).sort_values("date_dt")
    w_daily["hist_7d_temp_mean"] = w_daily["w_temp_mean"].shift(1).rolling(7, min_periods=1).mean()
    w_daily["hist_d1_temp_mean"] = w_daily["w_temp_mean"].shift(1)
    w_daily["date_str"] = w_daily["date_dt"].dt.strftime("%Y-%m-%d")

    # Weather hourly lags
    w_hr = w[["date_dt", "hour", "temp_c"]].sort_values(["hour", "date_dt"])
    w_hr["hist_7d_hr_temp_mean"] = w_hr.groupby("hour")["temp_c"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    w_hr["hist_d1_hr_temp"] = w_hr.groupby("hour")["temp_c"].shift(1)
    w_hr["hist_d7_hr_temp"] = w_hr.groupby("hour")["temp_c"].shift(7)
    w_hr["date_str"] = w_hr["date_dt"].dt.strftime("%Y-%m-%d")

    # Feeder-hour lags and 7d rolling stats (shifted by 1 day!)
    fh = meter[["feeder_id", "date_dt", "hour", "lf_base", "is_weekend"]].sort_values(["feeder_id", "hour", "date_dt"]).copy()
    g_fh = fh.groupby(["feeder_id", "hour"])["lf_base"]
    fh["lf_d1"] = g_fh.shift(1)
    fh["lf_d2"] = g_fh.shift(2)
    fh["lf_d3"] = g_fh.shift(3)
    fh["lf_d7"] = g_fh.shift(7)
    fh["lf_7d_hr_mean"] = g_fh.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    fh["lf_7d_hr_median"] = g_fh.transform(lambda s: s.shift(1).rolling(7, min_periods=1).median())
    fh["lf_7d_hr_max"] = g_fh.transform(lambda s: s.shift(1).rolling(7, min_periods=1).max())
    fh["lf_3d_hr_mean"] = g_fh.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())

    # Same daytype (weekend vs weekday) mean over last 7 days
    fh["lf_wknd"] = np.where(fh["is_weekend"] == 1, fh["lf_base"], np.nan)
    fh["lf_wkdy"] = np.where(fh["is_weekend"] == 0, fh["lf_base"], np.nan)
    fh["wknd_mean"] = fh.groupby(["feeder_id", "hour"])["lf_wknd"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    fh["wkdy_mean"] = fh.groupby(["feeder_id", "hour"])["lf_wkdy"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    fh["lf_7d_daytype_hr_mean"] = np.where(fh["is_weekend"] == 1, fh["wknd_mean"], fh["wkdy_mean"])

    # d1 hour-1 and hour+1
    d1_shift = fh[["feeder_id", "date_dt", "hour", "lf_d1"]].copy()
    d1_m1 = d1_shift.copy()
    d1_m1["hour"] = (d1_m1["hour"] + 1) % 24
    d1_m1 = d1_m1.rename(columns={"lf_d1": "lf_d1_m1"})
    d1_p1 = d1_shift.copy()
    d1_p1["hour"] = (d1_p1["hour"] - 1) % 24
    d1_p1 = d1_p1.rename(columns={"lf_d1": "lf_d1_p1"})
    fh = fh.merge(d1_m1, on=["feeder_id", "date_dt", "hour"], how="left")
    fh = fh.merge(d1_p1, on=["feeder_id", "date_dt", "hour"], how="left")
    fh["date_str"] = fh["date_dt"].dt.strftime("%Y-%m-%d")
    fh = fh.merge(w_hr[["date_str", "hour", "hist_7d_hr_temp_mean", "hist_d1_hr_temp", "hist_d7_hr_temp"]], on=["date_str", "hour"], how="left")

    # Feeder-day rolling 7d stats (strictly D-7..D-1)
    # Use rolling on hourly values with window=168 shifted by 24h? No, daily sums/counts are cleaner & exact!
    # Wait: for exact std/p90 across 168 hours, let's compute directly at 00:00 boundary using daily_f!
    # Wait: rolling 7d mean of lf_sum/lf_cnt is exact mean! For p90/std, rolling mean of daily_f is super close,
    # OR we can compute rolling 168h on hourly meter at hour==0 (24x faster)!
    meter_h0 = meter.copy()
    g_m = meter_h0.groupby("feeder_id")
    # At hour 0 of day D, the preceding 168 hours are [D-7d 00:00 .. D-1d 23:00]!
    meter_h0["lf_7d_mean"] = g_m["lf_base"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).mean())
    meter_h0["lf_7d_std"] = g_m["lf_base"].transform(lambda s: s.shift(1).rolling(168, min_periods=2).std())
    meter_h0["lf_7d_max"] = g_m["lf_base"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).max())
    meter_h0["lf_7d_min"] = g_m["lf_base"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).min())
    meter_h0["lf_7d_p90"] = g_m["lf_base"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).quantile(0.90))
    meter_h0["lf_last24h_mean"] = g_m["lf_base"].transform(lambda s: s.shift(1).rolling(24, min_periods=1).mean())
    meter_h0["lf_last24h_max"] = g_m["lf_base"].transform(lambda s: s.shift(1).rolling(24, min_periods=1).max())
    meter_h0["hist_7d_volt_mean"] = g_m["pos_volt"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).mean())
    meter_h0["hist_7d_volt_min"] = g_m["pos_volt"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).min())
    meter_h0["hist_7d_volt_std"] = g_m["pos_volt"].transform(lambda s: s.shift(1).rolling(168, min_periods=2).std())
    meter_h0["hist_1d_volt_min"] = g_m["pos_volt"].transform(lambda s: s.shift(1).rolling(24, min_periods=1).min())
    meter_h0["hist_7d_low_volt_hours"] = g_m["is_low_volt"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).sum())
    meter_h0["hist_7d_overload_hours"] = g_m["is_overload_hr"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).sum())
    meter_h0["hist_7d_shed_hours"] = g_m["shed_frac"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).sum())
    meter_h0["shed_hours_1d"] = g_m["shed_frac"].transform(lambda s: s.shift(1).rolling(24, min_periods=1).sum())
    meter_h0["hist_7d_trip_hours"] = g_m["trip_frac"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).sum())
    meter_h0["hist_7d_zero_hours"] = g_m["zero_int"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).sum())
    meter_h0["hist_7d_uncensored_frac"] = g_m["uncens_int"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).mean())

    df_stats = meter_h0[meter_h0["hour"] == 0][[
        "feeder_id", "date_dt",
        "lf_7d_mean", "lf_7d_std", "lf_7d_max", "lf_7d_min", "lf_7d_p90",
        "lf_last24h_mean", "lf_last24h_max",
        "hist_7d_volt_mean", "hist_7d_volt_min", "hist_7d_volt_std", "hist_1d_volt_min",
        "hist_7d_low_volt_hours", "hist_7d_overload_hours", "hist_7d_shed_hours",
        "shed_hours_1d", "hist_7d_trip_hours", "hist_7d_zero_hours", "hist_7d_uncensored_frac",
    ]].copy()
    df_stats["date_str"] = df_stats["date_dt"].dt.strftime("%Y-%m-%d")
    df_stats = df_stats.merge(w_daily[["date_str", "hist_7d_temp_mean", "hist_d1_temp_mean"]], on="date_str", how="left")

    # Block-level 7d stats (strictly D-7..D-1)
    fb = meter.groupby(["feeder_id", "date_dt", "block"], as_index=False).agg(
        blk_lf=("lf_base", "mean"),
        blk_vmin=("pos_volt", "min"),
    ).sort_values(["feeder_id", "block", "date_dt"])
    fb["hist_blk_lf_mean"] = fb.groupby(["feeder_id", "block"])["blk_lf"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    fb["hist_blk_volt_min"] = fb.groupby(["feeder_id", "block"])["blk_vmin"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).min())
    fb["date_str"] = fb["date_dt"].dt.strftime("%Y-%m-%d")

    # Trip 7d features per (feeder_id, date_str) and (feeder_id, date_str, block)
    # Build daily trip counts on complete (feeder_id, date_dt) grid
    trips = ds.trip_log.copy()
    trips["date_dt"] = trips["trip_dt"].dt.floor("D")
    trips["block"] = trips["trip_dt"].dt.hour // 6
    trips["dur_h"] = (trips["restored_dt"] - trips["trip_dt"]).dt.total_seconds() / 3600.0
    trips = trips.merge(ds.feeders[["feeder_id", "grid_station"]], on="feeder_id", how="left")

    t_daily = trips.groupby(["feeder_id", "date_dt"], as_index=False).agg(
        t_cnt=("trip_dt", "count"),
        t_dur=("dur_h", "sum"),
        t_last=("trip_dt", "max"),
        t_ovl=("cause", lambda s: int((s == "overload").sum())),
        t_eqp=("cause", lambda s: int((s == "equipment").sum())),
        t_wth=("cause", lambda s: int((s == "weather").sum())),
        t_unk=("cause", lambda s: int((s == "unknown").sum())),
    )
    f_dates = df_stats[["feeder_id", "date_dt", "date_str"]].copy()
    f_dates = f_dates.merge(t_daily, on=["feeder_id", "date_dt"], how="left").sort_values(["feeder_id", "date_dt"])
    for c in ["t_cnt", "t_dur", "t_ovl", "t_eqp", "t_wth", "t_unk"]:
        f_dates[c] = f_dates[c].fillna(0.0)

    gf = f_dates.groupby("feeder_id")
    f_dates["trips_7d_count"] = gf["t_cnt"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).sum())
    f_dates["trips_3d_count"] = gf["t_cnt"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).sum())
    f_dates["trips_1d_count"] = gf["t_cnt"].shift(1).fillna(0.0)
    f_dates["trip_dur_7d_sum"] = gf["t_dur"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).sum())
    f_dates["trips_cause_overload_7d"] = gf["t_ovl"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).sum())
    f_dates["trips_cause_equipment_7d"] = gf["t_eqp"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).sum())
    f_dates["trips_cause_weather_7d"] = gf["t_wth"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).sum())
    f_dates["trips_cause_unknown_7d"] = gf["t_unk"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).sum())

    # Last trip timestamp strictly before date_dt 00:00 (within last 7 days to match test!)
    f_dates["prev_last_trip"] = gf["t_last"].shift(1)
    # Forward-fill within 7 days only
    last_ts_list = []
    for _, grp in f_dates.groupby("feeder_id", sort=False):
        cur_last = pd.NaT
        d_arr = grp["date_dt"].to_numpy()
        p_arr = grp["prev_last_trip"].to_numpy()
        for d_val, p_val in zip(d_arr, p_arr):
            if not pd.isna(p_val):
                cur_last = p_val
            if pd.isna(cur_last) or (d_val - cur_last) > np.timedelta64(7, "D"):
                last_ts_list.append(pd.NaT)
            else:
                last_ts_list.append(cur_last)
    f_dates["last_trip_dt"] = pd.to_datetime(last_ts_list)

    # Station-level 7d trips
    st_daily = trips.groupby(["grid_station", "date_dt"], as_index=False).agg(st_cnt=("trip_dt", "count"))
    all_st_dates = pd.MultiIndex.from_product(
        [sorted(ds.feeders["grid_station"].unique()), sorted(f_dates["date_dt"].unique())],
        names=["grid_station", "date_dt"],
    ).to_frame(index=False).merge(st_daily, on=["grid_station", "date_dt"], how="left").sort_values(["grid_station", "date_dt"])
    all_st_dates["st_cnt"] = all_st_dates["st_cnt"].fillna(0.0)
    all_st_dates["station_trips_7d_count"] = all_st_dates.groupby("grid_station")["st_cnt"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).sum())
    all_st_dates["station_trips_1d_count"] = all_st_dates.groupby("grid_station")["st_cnt"].shift(1).fillna(0.0)
    all_st_dates["date_str"] = all_st_dates["date_dt"].dt.strftime("%Y-%m-%d")

    df_stats = df_stats.merge(
        f_dates[[
            "feeder_id", "date_str", "trips_7d_count", "trips_3d_count", "trips_1d_count",
            "trip_dur_7d_sum", "trips_cause_overload_7d", "trips_cause_equipment_7d",
            "trips_cause_weather_7d", "trips_cause_unknown_7d", "last_trip_dt",
        ]],
        on=["feeder_id", "date_str"],
        how="left",
    ).merge(
        ds.feeders[["feeder_id", "grid_station"]], on="feeder_id", how="left"
    ).merge(
        all_st_dates[["grid_station", "date_str", "station_trips_7d_count", "station_trips_1d_count"]],
        on=["grid_station", "date_str"],
        how="left",
    ).drop(columns=["grid_station"])

    # Block trip lags
    tb_daily = trips.groupby(["feeder_id", "date_dt", "block"], as_index=False).agg(tb_cnt=("trip_dt", "count"))
    fb = fb.merge(tb_daily, on=["feeder_id", "date_dt", "block"], how="left").sort_values(["feeder_id", "block", "date_dt"])
    fb["tb_cnt"] = fb["tb_cnt"].fillna(0.0)
    fb["trips_same_block_7d"] = fb.groupby(["feeder_id", "block"])["tb_cnt"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).sum())
    fb["trips_same_block_1d"] = fb.groupby(["feeder_id", "block"])["tb_cnt"].shift(1).fillna(0.0)

    return df_stats, fh.drop(columns=["date_dt", "lf_base", "is_weekend", "lf_wknd", "lf_wkdy", "wknd_mean", "wkdy_mean"]), fb.drop(columns=["date_dt", "blk_lf", "blk_vmin", "tb_cnt"])


def build_task_b_dataset(
    ds: CleanedDataset,
    mode: str = "test",
    add_weather_noise: bool = False,
    seed: int = 42,
) -> Tuple[pd.DataFrame, List[str]]:
    """Build Task B feature matrix (and target `lf_target` in train mode)."""
    rng = np.random.default_rng(seed)
    has_window = mode == "test"

    if has_window:
        base = ds.task_b_rows.copy().rename(columns={"date": "date_str"})
        wf_stats, wfh_stats, _ = _build_window_history_summary_test(ds)
        df = base.merge(wf_stats, on=["window_id", "feeder_id"], how="left")
        df = df.merge(wfh_stats, on=["window_id", "feeder_id", "hour"], how="left")
    else:
        df_stats, fh_stats, _ = _build_continuous_history_summary_train(ds)
        m = ds.meter.copy()
        m["date_str"] = m["ts_pkt"].dt.strftime("%Y-%m-%d")
        m["hour"] = m["ts_pkt"].dt.hour
        min_date = (m["ts_pkt"].min() + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        # Keep uncensored hours with full 7-day history window
        m = m[(m["date_str"] >= min_date) & m["is_uncensored"]].copy()
        m["lf_target"] = np.nan
        df = m[["feeder_id", "date_str", "hour", "load_mw_nopickup", "k_prev_shed"]].copy()
        df = df.merge(df_stats, on=["feeder_id", "date_str"], how="left")
        df = df.merge(fh_stats, on=["feeder_id", "date_str", "hour"], how="left")

    # Merge static feeder metadata
    f_meta = ds.feeders.copy()
    df = df.merge(
        f_meta[[
            "feeder_id", "grid_station", "category", "critical",
            "capacity_mw", "transformer_age_years", "loss_band",
            "priority_weight", "commissioned_dt",
        ]],
        on="feeder_id",
        how="left",
    )
    df["days_since_commissioned"] = (pd.to_datetime(df["date_str"]) - df["commissioned_dt"]).dt.days.clip(lower=0)
    df = df.drop(columns=["commissioned_dt"])

    if not has_window:
        df["lf_target"] = df["load_mw_nopickup"] / df["capacity_mw"]

    # Join calendar & target-day weather
    df = _add_calendar_weather_features(
        df, ds.weather, ds.calendar, has_window=has_window, rng=rng, add_weather_noise=add_weather_noise
    )

    # Derived weather-vs-history deltas & smooth fallback imputation
    df["temp_diff_7d"] = df["temp_c"] - df["hist_7d_hr_temp_mean"]
    df["day_temp_diff_7d"] = df["day_temp_mean"] - df["hist_7d_temp_mean"]
    df["day_temp_diff_d1"] = df["day_temp_mean"] - df["hist_d1_temp_mean"]
    df["temp_diff_d1"] = df["temp_c"] - df["hist_d1_hr_temp"]
    df["temp_diff_d7"] = df["temp_c"] - df["hist_d7_hr_temp"]
    df["lf_recent_trend"] = df["lf_last24h_mean"] - df["lf_7d_mean"]

    # Clean fallback when a specific hour was censored across all 7 days
    df["lf_7d_hr_mean_filled"] = df["lf_7d_hr_mean"].fillna(df["lf_7d_mean"])
    df["lf_7d_daytype_hr_filled"] = df["lf_7d_daytype_hr_mean"].fillna(df["lf_7d_hr_mean_filled"])
    df["lf_d1_filled"] = df["lf_d1"].fillna(df["lf_3d_hr_mean"]).fillna(df["lf_7d_hr_mean_filled"])
    df["lf_d7_filled"] = df["lf_d7"].fillna(df["lf_7d_daytype_hr_filled"])

    for col in CAT_COLS_B:
        df[col] = df[col].astype("category")

    feature_cols = [
        "feeder_id", "grid_station", "category", "loss_band",
        "critical", "capacity_mw", "transformer_age_years", "priority_weight", "days_since_commissioned",
        "hour", "hour_sin", "hour_cos", "dow", "is_weekend", "is_friday", "month", "doy_sin", "doy_cos",
        "is_holiday", "ramadan",
        "temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct",
        "day_temp_mean", "day_temp_max", "day_temp_min", "day_humidity_mean", "day_rain_sum",
        "cdd", "hdd", "heat_index_proxy", "temp_x_hour", "cdd_x_ramadan",
        "temp_diff_7d", "day_temp_diff_7d", "day_temp_diff_d1", "temp_diff_d1", "temp_diff_d7",
        "lf_7d_mean", "lf_7d_std", "lf_7d_max", "lf_7d_min", "lf_7d_p90",
        "lf_last24h_mean", "lf_last24h_max", "lf_recent_trend",
        "lf_7d_hr_mean", "lf_7d_hr_median", "lf_7d_hr_max", "lf_7d_daytype_hr_mean",
        "lf_3d_hr_mean", "lf_d1", "lf_d2", "lf_d3", "lf_d7", "lf_d1_m1", "lf_d1_p1",
        "lf_7d_hr_mean_filled", "lf_7d_daytype_hr_filled", "lf_d1_filled", "lf_d7_filled",
        "hist_7d_volt_mean", "hist_7d_volt_min", "hist_7d_shed_hours", "hist_7d_trip_hours", "hist_7d_uncensored_frac",
    ]
    return df, feature_cols


def build_task_a_dataset(
    ds: CleanedDataset,
    task_b_preds: pd.DataFrame,
    mode: str = "test",
    add_weather_noise: bool = False,
    seed: int = 42,
) -> Tuple[pd.DataFrame, List[str]]:
    """Build Task A block-level feature matrix combining 7d history + Task B forecast.

    task_b_preds must have (window_id?, feeder_id, date_str, hour, pred_demand_mw).
    """
    rng = np.random.default_rng(seed + 1)
    has_window = mode == "test"

    # Aggregate Task B predictions to block level
    tb = task_b_preds.copy()
    tb["block"] = tb["hour"] // 6
    tb_blk_keys = (["window_id", "feeder_id", "date_str", "block"] if has_window
                   else ["feeder_id", "date_str", "block"])
    tb_day_keys = (["window_id", "feeder_id", "date_str"] if has_window
                   else ["feeder_id", "date_str"])

    blk_dem = tb.groupby(tb_blk_keys, as_index=False).agg(
        pred_blk_demand_mean=("pred_demand_mw", "mean"),
        pred_blk_demand_max=("pred_demand_mw", "max"),
    )
    day_dem = tb.groupby(tb_day_keys, as_index=False).agg(
        pred_day_demand_max=("pred_demand_mw", "max"),
    )

    # Weather aggregated per block
    w = ds.weather.copy()
    if add_weather_noise and rng is not None:
        w["temp_c"] = w["temp_c"] + rng.normal(0.0, 1.2, size=len(w))
        w["humidity"] = np.clip(w["humidity"] + rng.normal(0.0, 5.0, size=len(w)), 5.0, 100.0)
        w["wind_kmh"] = np.clip(w["wind_kmh"] + rng.normal(0.0, 2.5, size=len(w)), 0.0, 200.0)
        w["cloud_pct"] = np.clip(w["cloud_pct"] + rng.normal(0.0, 10.0, size=len(w)), 0.0, 100.0)

    w["date_str"] = w["ts_pkt"].dt.strftime("%Y-%m-%d")
    w["block"] = w["ts_pkt"].dt.hour // 6
    w_blk_keys = ["window_id", "date_str", "block"] if has_window else ["date_str", "block"]
    w_day_keys = ["window_id", "date_str"] if has_window else ["date_str"]

    w_blk = w.groupby(w_blk_keys, as_index=False).agg(
        blk_temp_mean=("temp_c", "mean"),
        blk_temp_max=("temp_c", "max"),
        blk_humidity_mean=("humidity", "mean"),
        blk_wind_max=("wind_kmh", "max"),
        blk_wind_mean=("wind_kmh", "mean"),
        blk_rain_sum=("rain_mm", "sum"),
        blk_rain_max=("rain_mm", "max"),
        blk_cloud_mean=("cloud_pct", "mean"),
    )
    w_day = w.groupby(w_day_keys, as_index=False).agg(
        day_temp_max=("temp_c", "max"),
        day_wind_max=("wind_kmh", "max"),
        day_rain_sum=("rain_mm", "sum"),
    )

    if has_window:
        df = ds.task_a_rows.copy().rename(columns={"date": "date_str"})
        df["complaints_snap"] = df["complaints_24h"]
        wf_stats, _, wfb_stats = _build_window_history_summary_test(ds)
        df = df.merge(wf_stats, on=["window_id", "feeder_id"], how="left")
        df = df.merge(wfb_stats, on=["window_id", "feeder_id", "block"], how="left")
    else:
        labels = ds.task_a_labels.copy().rename(columns={"date": "date_str"})
        # Leak-free complaints_snap: block 3 of day D-1 (00:00 snapshot at start of day D)
        b3 = labels[labels["block"] == 3].copy()
        b3["date_str"] = (pd.to_datetime(b3["date_str"]) + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
        b3 = b3[["feeder_id", "date_str", "complaints_24h"]].rename(columns={"complaints_24h": "complaints_snap"})
        df = labels.merge(b3, on=["feeder_id", "date_str"], how="inner")

        df_stats, _, fb_stats = _build_continuous_history_summary_train(ds)
        min_date = (ds.meter["ts_pkt"].min() + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        df = df[df["date_str"] >= min_date].copy()
        df = df.merge(df_stats, on=["feeder_id", "date_str"], how="left")
        df = df.merge(fb_stats, on=["feeder_id", "date_str", "block"], how="left")

    df = df.merge(blk_dem, on=tb_blk_keys, how="left")
    df = df.merge(day_dem, on=tb_day_keys, how="left")
    df = df.merge(w_blk, on=w_blk_keys, how="left")
    df = df.merge(w_day, on=w_day_keys, how="left")

    cal_sub = ds.calendar[["date", "is_holiday", "ramadan"]].rename(columns={"date": "date_str"})
    df = df.merge(cal_sub, on="date_str", how="left")
    df["is_holiday"] = df["is_holiday"].fillna(0).astype(int)
    df["ramadan"] = df["ramadan"].fillna(0).astype(int)

    df = df.merge(
        ds.feeders[[
            "feeder_id", "grid_station", "category", "critical",
            "capacity_mw", "transformer_age_years", "loss_band",
            "priority_weight", "commissioned_dt",
        ]],
        on="feeder_id",
        how="left",
    )
    dt = pd.to_datetime(df["date_str"])
    df["days_since_commissioned"] = (dt - df["commissioned_dt"]).dt.days.clip(lower=0)
    df = df.drop(columns=["commissioned_dt"])

    df["dow"] = dt.dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["month"] = dt.dt.month

    # Hours since last trip relative to block start
    blk_start_dt = dt + pd.to_timedelta(df["block"] * 6, unit="h")
    hrs_since = (blk_start_dt - df["last_trip_dt"]).dt.total_seconds() / 3600.0
    df["hours_since_last_trip"] = hrs_since.fillna(200.0).clip(lower=0.0, upper=200.0)

    # Zero-fill trip counts
    for c in [
        "trips_7d_count", "trips_3d_count", "trips_1d_count", "trip_dur_7d_sum",
        "trips_cause_overload_7d", "trips_cause_equipment_7d",
        "trips_cause_weather_7d", "trips_cause_unknown_7d",
        "station_trips_7d_count", "station_trips_1d_count",
        "trips_same_block_7d", "trips_same_block_1d",
    ]:
        df[c] = df[c].fillna(0.0)

    # Demand load-factor stress features
    df["pred_blk_lf_mean"] = df["pred_blk_demand_mean"] / df["capacity_mw"]
    df["pred_blk_lf_max"] = df["pred_blk_demand_max"] / df["capacity_mw"]
    df["pred_day_lf_max"] = df["pred_day_demand_max"] / df["capacity_mw"]
    df["blk_temp_diff_7d"] = df["blk_temp_mean"] - df["hist_7d_temp_mean"]
    df["blk_heat_index"] = df["blk_temp_mean"] + 0.1 * df["blk_humidity_mean"]
    df["is_storm_blk"] = ((df["blk_wind_max"] > 30.0) | (df["blk_rain_sum"] > 5.0)).astype(int)

    for col in CAT_COLS_A:
        df[col] = df[col].astype("category")

    feature_cols = [
        "feeder_id", "grid_station", "category", "loss_band",
        "critical", "capacity_mw", "transformer_age_years", "priority_weight", "days_since_commissioned",
        "block", "dow", "is_weekend", "month", "is_holiday", "ramadan",
        "complaints_snap",
        "blk_temp_mean", "blk_temp_max", "blk_humidity_mean", "blk_wind_max", "blk_wind_mean",
        "blk_rain_sum", "blk_rain_max", "blk_cloud_mean",
        "day_temp_max", "day_wind_max", "day_rain_sum",
        "blk_temp_diff_7d", "blk_heat_index", "is_storm_blk",
        "pred_blk_lf_mean", "pred_blk_lf_max", "pred_day_lf_max",
        "lf_7d_mean", "lf_7d_max", "lf_7d_p90", "lf_last24h_max", "hist_blk_lf_mean",
        "hist_7d_volt_mean", "hist_7d_volt_min", "hist_7d_volt_std", "hist_1d_volt_min",
        "hist_blk_volt_min", "hist_7d_low_volt_hours", "hist_7d_overload_hours",
        "hist_7d_shed_hours", "shed_hours_1d", "hist_7d_trip_hours", "hist_7d_zero_hours",
        "trips_7d_count", "trips_3d_count", "trips_1d_count", "trip_dur_7d_sum",
        "trips_cause_overload_7d", "trips_cause_equipment_7d",
        "trips_cause_weather_7d", "trips_cause_unknown_7d",
        "station_trips_7d_count", "station_trips_1d_count",
        "trips_same_block_7d", "trips_same_block_1d", "hours_since_last_trip",
    ]
    return df, feature_cols
