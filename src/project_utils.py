"""Shared AIC354 Task A utilities: cleaning, leak-free 7d features, chronological split, validation."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

RANDOM_STATE = 42

TRAIN_END = "2026-02-28"
VAL_START = "2026-03-01"
VAL_END = "2026-04-30"
TEST_START = "2026-05-01"
TEST_END = "2026-06-30"

CAT_FEATURES = ["feeder_id", "grid_station", "category", "loss_band"]
NUM_FEATURES = [
    "block", "critical", "capacity_mw", "transformer_age_years", "priority_weight",
    "dow", "is_weekend", "month", "is_holiday", "ramadan",
    "complaints_snap",
    "blk_temp_mean", "blk_temp_max", "blk_humidity_mean", "blk_wind_max",
    "blk_rain_sum", "blk_cloud_mean", "day_temp_max",
    "lf_7d_mean", "lf_7d_max", "lf_7d_p90", "hist_blk_lf_mean",
    "hist_7d_volt_mean", "hist_7d_volt_min", "hist_7d_low_volt_hours",
    "hist_7d_shed_hours", "shed_hours_1d", "hist_7d_trip_hours",
    "trips_7d_count", "trips_3d_count", "trips_1d_count",
    "trips_same_block_7d", "hours_since_last_trip", "station_trips_7d_count",
]
ALL_FEATURES = CAT_FEATURES + NUM_FEATURES


def fix_kw_units(meter: pd.DataFrame, feeders: pd.DataFrame) -> pd.DataFrame:
    """Convert pre-reconfiguration kW meter series to MW per feeder against capacity."""
    meter = meter.copy()
    cap_map = dict(zip(feeders["feeder_id"], feeders["capacity_mw"]))
    for fid, idx in meter.groupby("feeder_id", sort=False).groups.items():
        cap = cap_map.get(fid, 10.0)
        sub = meter.loc[idx].sort_values("ts_pkt")
        pos = sub[sub["load"] > 0]
        if len(pos) == 0 or pos["load"].max() <= 3.0 * cap:
            continue
        high = pos[pos["load"] > 3.5 * cap]
        if len(high) == 0:
            continue
        last_high = high["ts_pkt"].max()
        after = pos[pos["ts_pkt"] > last_high]
        up_to = pos[pos["ts_pkt"] <= last_high]
        if len(after) == 0 and up_to["load"].median() > 3.0 * cap:
            mask = (meter["feeder_id"] == fid) & (meter["load"] > 0)
            meter.loc[mask, "load"] = meter.loc[mask, "load"] / 1000.0
        elif len(after) > 0 and after["load"].max() <= 3.0 * cap and up_to["load"].median() > 3.0 * cap:
            mask = (meter["feeder_id"] == fid) & (meter["ts_pkt"] <= last_high) & (meter["load"] > 0)
            meter.loc[mask, "load"] = meter.loc[mask, "load"] / 1000.0
    return meter


def load_and_clean_raw(data_dir: str | Path) -> Dict[str, pd.DataFrame]:
    """Load CSVs, convert UTC meter ts to PKT (+5h), fix units, and build complaints_snap."""
    data_path = Path(data_dir)
    feeders = pd.read_csv(data_path / "feeders.csv")
    calendar = pd.read_csv(data_path / "calendar.csv")
    meter = pd.read_csv(data_path / "train" / "meter_readings.csv")
    shedding = pd.read_csv(data_path / "train" / "shedding_log.csv")
    trips = pd.read_csv(data_path / "train" / "trip_log.csv")
    weather = pd.read_csv(data_path / "train" / "weather.csv")
    labels = pd.read_csv(data_path / "train" / "task_a_labels.csv")

    meter["ts_pkt"] = pd.to_datetime(meter["ts"]) + pd.Timedelta(hours=5)
    meter = meter.drop_duplicates(subset=["feeder_id", "ts_pkt"]).sort_values(["feeder_id", "ts_pkt"]).reset_index(drop=True)
    meter = fix_kw_units(meter, feeders)

    s_dt = pd.to_datetime(shedding["date"], format="%d/%m/%Y")
    s_start = s_dt + pd.to_timedelta(shedding["start_time"] + ":00")
    s_end = s_dt + pd.to_timedelta(shedding["end_time"] + ":00")
    s_end = s_end.where(s_end > s_start, s_end + pd.Timedelta(days=1))
    shedding["start_dt"] = s_start
    shedding["end_dt"] = s_end

    trips["cause"] = trips["cause"].fillna("unknown")
    trips["trip_dt"] = pd.to_datetime(trips["trip_time"])
    trips["restored_dt"] = pd.to_datetime(trips["restored_time"])

    weather["ts_pkt"] = pd.to_datetime(weather["ts_local"])
    weather = weather.drop_duplicates(subset=["ts_pkt"]).sort_values("ts_pkt").reset_index(drop=True)

    b3 = labels[labels["block"] == 3].copy()
    b3["date"] = (pd.to_datetime(b3["date"]) + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    b3 = b3[["feeder_id", "date", "complaints_24h"]].rename(columns={"complaints_24h": "complaints_snap"})
    labels_clean = labels.drop(columns=["complaints_24h"]).merge(b3, on=["feeder_id", "date"], how="left")
    labels_clean["is_incomplete_window"] = (labels_clean["date"] < "2025-03-08").astype(int)

    return {
        "feeders": feeders,
        "calendar": calendar,
        "meter": meter,
        "shedding": shedding,
        "trips": trips,
        "weather": weather,
        "labels": labels_clean,
    }


def _hourly_overlap_map(events: pd.DataFrame, start_col: str, end_col: str) -> pd.DataFrame:
    rows = []
    for r in events.itertuples(index=False):
        st, en = getattr(r, start_col), getattr(r, end_col)
        if pd.isna(st) or pd.isna(en) or en <= st:
            continue
        cur = st.floor("h")
        end_h = (en - pd.Timedelta(seconds=1)).floor("h")
        while cur <= end_h:
            nxt = cur + pd.Timedelta(hours=1)
            ov = (min(en, nxt) - max(st, cur)).total_seconds() / 3600.0
            if ov > 0:
                rows.append((r.feeder_id, cur, ov))
            cur = nxt
    if not rows:
        return pd.DataFrame(columns=["feeder_id", "ts_pkt", "frac"])
    out = pd.DataFrame(rows, columns=["feeder_id", "ts_pkt", "frac"])
    return out.groupby(["feeder_id", "ts_pkt"], as_index=False)["frac"].sum().assign(frac=lambda d: d["frac"].clip(0, 1))


def build_feature_table(cleaned: Dict[str, pd.DataFrame], drop_first_7_days: bool = True) -> pd.DataFrame:
    """Construct leak-free Task A feature table strictly from [D-7d, D-1d] history + target weather."""
    feeders = cleaned["feeders"]
    calendar = cleaned["calendar"]
    meter = cleaned["meter"].copy()
    shedding = cleaned["shedding"]
    trips = cleaned["trips"]
    weather = cleaned["weather"].copy()
    labels = cleaned["labels"].copy()

    hrs = pd.date_range(meter["ts_pkt"].min().floor("D"), meter["ts_pkt"].max(), freq="1h")
    grid = pd.MultiIndex.from_product([sorted(feeders["feeder_id"].unique()), hrs], names=["feeder_id", "ts_pkt"]).to_frame(index=False)
    m = grid.merge(meter[["feeder_id", "ts_pkt", "load", "voltage_kv"]], on=["feeder_id", "ts_pkt"], how="left")
    m = m.merge(feeders[["feeder_id", "grid_station", "capacity_mw"]], on="feeder_id", how="left")

    shed_frac = _hourly_overlap_map(shedding, "start_dt", "end_dt").rename(columns={"frac": "shed_frac"})
    trip_frac = _hourly_overlap_map(trips, "trip_dt", "restored_dt").rename(columns={"frac": "trip_frac"})
    m = m.merge(shed_frac, on=["feeder_id", "ts_pkt"], how="left").merge(trip_frac, on=["feeder_id", "ts_pkt"], how="left")
    m["shed_frac"] = m["shed_frac"].fillna(0.0)
    m["trip_frac"] = m["trip_frac"].fillna(0.0)
    m = m.sort_values(["feeder_id", "ts_pkt"]).reset_index(drop=True)

    uncensored = (m["load"] > 0) & (m["voltage_kv"] > 0) & (m["shed_frac"] == 0) & (m["trip_frac"] == 0)
    m["lf_base"] = np.where(uncensored, m["load"] / m["capacity_mw"], np.nan)
    m["pos_volt"] = np.where(m["voltage_kv"] > 0, m["voltage_kv"], np.nan)
    m["is_low_volt"] = ((m["voltage_kv"] > 0) & (m["voltage_kv"] < 10.65)).astype(int)
    m["hour"] = m["ts_pkt"].dt.hour
    m["date_dt"] = m["ts_pkt"].dt.floor("D")
    m["block"] = m["hour"] // 6

    gm = m.groupby("feeder_id")
    m["lf_7d_mean"] = gm["lf_base"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).mean())
    m["lf_7d_max"] = gm["lf_base"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).max())
    m["lf_7d_p90"] = gm["lf_base"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).quantile(0.90))
    m["hist_7d_volt_mean"] = gm["pos_volt"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).mean())
    m["hist_7d_volt_min"] = gm["pos_volt"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).min())
    m["hist_7d_low_volt_hours"] = gm["is_low_volt"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).sum())
    m["hist_7d_shed_hours"] = gm["shed_frac"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).sum())
    m["shed_hours_1d"] = gm["shed_frac"].transform(lambda s: s.shift(1).rolling(24, min_periods=1).sum())
    m["hist_7d_trip_hours"] = gm["trip_frac"].transform(lambda s: s.shift(1).rolling(168, min_periods=1).sum())

    daily_stats = m[m["hour"] == 0][[
        "feeder_id", "date_dt", "lf_7d_mean", "lf_7d_max", "lf_7d_p90",
        "hist_7d_volt_mean", "hist_7d_volt_min", "hist_7d_low_volt_hours",
        "hist_7d_shed_hours", "shed_hours_1d", "hist_7d_trip_hours",
    ]].copy()
    daily_stats["date"] = daily_stats["date_dt"].dt.strftime("%Y-%m-%d")

    fb = m.groupby(["feeder_id", "date_dt", "block"], as_index=False)["lf_base"].mean().sort_values(["feeder_id", "block", "date_dt"])
    fb["hist_blk_lf_mean"] = fb.groupby(["feeder_id", "block"])["lf_base"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    fb["date"] = fb["date_dt"].dt.strftime("%Y-%m-%d")

    t = trips.copy()
    t["date_dt"] = t["trip_dt"].dt.floor("D")
    t["block"] = t["trip_dt"].dt.hour // 6
    t = t.merge(feeders[["feeder_id", "grid_station"]], on="feeder_id", how="left")
    td = t.groupby(["feeder_id", "date_dt"], as_index=False).agg(t_cnt=("trip_dt", "count"), t_last=("trip_dt", "max"))
    fd = daily_stats[["feeder_id", "date_dt", "date"]].merge(td, on=["feeder_id", "date_dt"], how="left").sort_values(["feeder_id", "date_dt"])
    fd["t_cnt"] = fd["t_cnt"].fillna(0.0)
    gf = fd.groupby("feeder_id")
    fd["trips_7d_count"] = gf["t_cnt"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).sum())
    fd["trips_3d_count"] = gf["t_cnt"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).sum())
    fd["trips_1d_count"] = gf["t_cnt"].shift(1).fillna(0.0)
    fd["prev_last"] = gf["t_last"].shift(1)

    last_list = []
    for _, grp in fd.groupby("feeder_id", sort=False):
        cur = pd.NaT
        for dv, pv in zip(grp["date_dt"].to_numpy(), grp["prev_last"].to_numpy()):
            if not pd.isna(pv):
                cur = pv
            last_list.append(pd.NaT if (pd.isna(cur) or (dv - cur) > np.timedelta64(7, "D")) else cur)
    fd["last_trip_dt"] = pd.to_datetime(last_list)

    tb = t.groupby(["feeder_id", "date_dt", "block"], as_index=False).agg(tb_cnt=("trip_dt", "count"))
    fb = fb.merge(tb, on=["feeder_id", "date_dt", "block"], how="left").sort_values(["feeder_id", "block", "date_dt"])
    fb["tb_cnt"] = fb["tb_cnt"].fillna(0.0)
    fb["trips_same_block_7d"] = fb.groupby(["feeder_id", "block"])["tb_cnt"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).sum())

    sd = t.groupby(["grid_station", "date_dt"], as_index=False).agg(st_cnt=("trip_dt", "count"))
    st_grid = pd.MultiIndex.from_product([sorted(feeders["grid_station"].unique()), sorted(fd["date_dt"].unique())], names=["grid_station", "date_dt"]).to_frame(index=False)
    st_grid = st_grid.merge(sd, on=["grid_station", "date_dt"], how="left").sort_values(["grid_station", "date_dt"])
    st_grid["st_cnt"] = st_grid["st_cnt"].fillna(0.0)
    st_grid["station_trips_7d_count"] = st_grid.groupby("grid_station")["st_cnt"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).sum())
    st_grid["date"] = st_grid["date_dt"].dt.strftime("%Y-%m-%d")

    weather["date"] = weather["ts_pkt"].dt.strftime("%Y-%m-%d")
    weather["block"] = weather["ts_pkt"].dt.hour // 6
    w_blk = weather.groupby(["date", "block"], as_index=False).agg(
        blk_temp_mean=("temp_c", "mean"), blk_temp_max=("temp_c", "max"),
        blk_humidity_mean=("humidity", "mean"), blk_wind_max=("wind_kmh", "max"),
        blk_rain_sum=("rain_mm", "sum"), blk_cloud_mean=("cloud_pct", "mean"),
    )
    w_day = weather.groupby("date", as_index=False).agg(day_temp_max=("temp_c", "max"))

    df = labels.copy()
    if drop_first_7_days:
        df = df[df["is_incomplete_window"] == 0].copy()

    df = df.merge(feeders, on="feeder_id", how="left")
    df = df.merge(calendar, on="date", how="left")
    df["is_holiday"] = df["is_holiday"].fillna(0).astype(int)
    df["ramadan"] = df["ramadan"].fillna(0).astype(int)

    dt = pd.to_datetime(df["date"])
    df["dow"] = dt.dt.day_of_week
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["month"] = dt.dt.month

    df = df.merge(daily_stats.drop(columns=["date_dt"]), on=["feeder_id", "date"], how="left")
    df = df.merge(fb[["feeder_id", "date", "block", "hist_blk_lf_mean", "trips_same_block_7d"]], on=["feeder_id", "date", "block"], how="left")
    df = df.merge(fd[["feeder_id", "date", "trips_7d_count", "trips_3d_count", "trips_1d_count", "last_trip_dt"]], on=["feeder_id", "date"], how="left")
    df = df.merge(st_grid[["grid_station", "date", "station_trips_7d_count"]], on=["grid_station", "date"], how="left")
    df = df.merge(w_blk, on=["date", "block"], how="left").merge(w_day, on="date", how="left")

    blk_start = dt + pd.to_timedelta(df["block"] * 6, unit="h")
    df["hours_since_last_trip"] = ((blk_start - df["last_trip_dt"]).dt.total_seconds() / 3600.0).fillna(200.0).clip(0.0, 200.0)
    df = df.drop(columns=["last_trip_dt"])
    return df.sort_values(["date", "feeder_id", "block"]).reset_index(drop=True)


def split_chronological(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strict chronological Train / Val / Test split without shuffling."""
    train_df = df[df["date"] <= TRAIN_END].copy()
    val_df = df[(df["date"] >= VAL_START) & (df["date"] <= VAL_END)].copy()
    test_df = df[(df["date"] >= TEST_START) & (df["date"] <= TEST_END)].copy()
    return train_df, val_df, test_df


def select_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """Select single threshold maximizing F1 strictly on validation probabilities."""
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.05, 0.80, 151):
        score = float(f1_score(y_true, (y_prob >= thr).astype(int), zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(round(thr, 4))
    return best_thr, best_f1


def validate_app_inputs(temp_c: float, humidity: float, lf_mean: float, complaints: int) -> List[str]:
    """Validate interactive user inputs."""
    errors = []
    if not (-5.0 <= temp_c <= 55.0):
        errors.append("Temperature must be between -5°C and 55°C.")
    if not (0.0 <= humidity <= 100.0):
        errors.append("Humidity must be between 0% and 100%.")
    if not (0.0 <= lf_mean <= 2.0):
        errors.append("7-day Load Factor must be between 0.0 and 2.0.")
    if complaints < 0 or complaints > 100:
        errors.append("Complaints snapshot must be between 0 and 100.")
    return errors


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) with uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def build_feature_row(
    feeder_id: str,
    date_str: str,
    block: int,
    cleaned: Dict[str, pd.DataFrame],
    overrides: Dict[str, float] | None = None,
) -> pd.DataFrame:
    """Build a complete single-row feature DataFrame for (feeder_id, date_str, block)
    directly from cleaned dataset tables using strictly [D-7d, D-1d] history + target weather.
    """
    feeders = cleaned["feeders"]
    f_row = feeders[feeders["feeder_id"] == feeder_id]
    if f_row.empty:
        raise ValueError(f"Unknown feeder_id: {feeder_id}")
    f_meta = f_row.iloc[0]

    target_dt = pd.to_datetime(date_str)
    hist_start = target_dt - pd.Timedelta(days=7)
    hist_end = target_dt - pd.Timedelta(seconds=1)

    # 1. 7-day meter history (strictly [D-7d 00:00 .. D-1d 23:00])
    m_sub = cleaned["meter"]
    m_win = m_sub[(m_sub["feeder_id"] == feeder_id) & (m_sub["ts_pkt"] >= hist_start) & (m_sub["ts_pkt"] <= hist_end)].copy()
    hrs = pd.date_range(hist_start, target_dt - pd.Timedelta(hours=1), freq="1h")
    grid = pd.DataFrame({"ts_pkt": hrs}).merge(m_win[["ts_pkt", "load", "voltage_kv"]], on="ts_pkt", how="left")

    shed_sub = cleaned["shedding"]
    shed_win = shed_sub[(shed_sub["feeder_id"] == feeder_id) & (shed_sub["end_dt"] > hist_start) & (shed_sub["start_dt"] <= hist_end)]
    shed_df = _hourly_overlap_map(shed_win, "start_dt", "end_dt").rename(columns={"frac": "shed_frac"})

    trip_sub = cleaned["trips"]
    trip_win = trip_sub[(trip_sub["feeder_id"] == feeder_id) & (trip_sub["restored_dt"] > hist_start) & (trip_sub["trip_dt"] <= hist_end)]
    trip_df = _hourly_overlap_map(trip_win, "trip_dt", "restored_dt").rename(columns={"frac": "trip_frac"})

    grid = grid.merge(shed_df[["ts_pkt", "shed_frac"]] if not shed_df.empty else pd.DataFrame(columns=["ts_pkt", "shed_frac"]), on="ts_pkt", how="left")
    grid = grid.merge(trip_df[["ts_pkt", "trip_frac"]] if not trip_df.empty else pd.DataFrame(columns=["ts_pkt", "trip_frac"]), on="ts_pkt", how="left")
    grid["shed_frac"] = grid["shed_frac"].fillna(0.0)
    grid["trip_frac"] = grid["trip_frac"].fillna(0.0)

    cap = float(f_meta["capacity_mw"])
    unc = (grid["load"] > 0) & (grid["voltage_kv"] > 0) & (grid["shed_frac"] == 0) & (grid["trip_frac"] == 0)
    grid["lf_base"] = np.where(unc, grid["load"] / cap, np.nan)
    grid["pos_volt"] = np.where(grid["voltage_kv"] > 0, grid["voltage_kv"], np.nan)
    grid["is_low_volt"] = ((grid["voltage_kv"] > 0) & (grid["voltage_kv"] < 10.65)).astype(int)
    grid["block"] = grid["ts_pkt"].dt.hour // 6

    lf_vals = grid["lf_base"].dropna().to_numpy()
    lf_7d_mean = float(np.mean(lf_vals)) if len(lf_vals) else np.nan
    lf_7d_max = float(np.max(lf_vals)) if len(lf_vals) else np.nan
    lf_7d_p90 = float(np.percentile(lf_vals, 90)) if len(lf_vals) else np.nan
    blk_lf_vals = grid.loc[grid["block"] == block, "lf_base"].dropna().to_numpy()
    hist_blk_lf_mean = float(np.mean(blk_lf_vals)) if len(blk_lf_vals) else lf_7d_mean

    pv_vals = grid["pos_volt"].dropna().to_numpy()
    hist_7d_volt_mean = float(np.mean(pv_vals)) if len(pv_vals) else np.nan
    hist_7d_volt_min = float(np.min(pv_vals)) if len(pv_vals) else np.nan
    hist_7d_low_volt_hours = float(grid["is_low_volt"].sum())
    hist_7d_shed_hours = float(grid["shed_frac"].sum())
    d1_start = target_dt - pd.Timedelta(days=1)
    shed_hours_1d = float(grid.loc[grid["ts_pkt"] >= d1_start, "shed_frac"].sum())
    hist_7d_trip_hours = float(grid["trip_frac"].sum())

    # 2. 7-day trip history (feeder + station)
    t_f_7d = trip_sub[(trip_sub["feeder_id"] == feeder_id) & (trip_sub["trip_dt"] >= hist_start) & (trip_sub["trip_dt"] < target_dt)]
    trips_7d_count = float(len(t_f_7d))
    trips_3d_count = float((t_f_7d["trip_dt"] >= (target_dt - pd.Timedelta(days=3))).sum())
    trips_1d_count = float((t_f_7d["trip_dt"] >= d1_start).sum())
    trips_same_block_7d = float((t_f_7d["trip_dt"].dt.hour // 6 == block).sum())
    blk_start_dt = target_dt + pd.Timedelta(hours=block * 6)
    if len(t_f_7d) > 0:
        hours_since_last_trip = float(np.clip((blk_start_dt - t_f_7d["trip_dt"].max()).total_seconds() / 3600.0, 0.0, 200.0))
    else:
        hours_since_last_trip = 200.0

    gs_feeders = set(feeders.loc[feeders["grid_station"] == f_meta["grid_station"], "feeder_id"])
    t_st_7d = trip_sub[(trip_sub["feeder_id"].isin(gs_feeders)) & (trip_sub["trip_dt"] >= hist_start) & (trip_sub["trip_dt"] < target_dt)]
    station_trips_7d_count = float(len(t_st_7d))

    # 3. Target-day weather & calendar + 00:00 complaints_snap
    w_day = cleaned["weather"][cleaned["weather"]["ts_pkt"].dt.floor("D") == target_dt].copy()
    w_blk = w_day[w_day["ts_pkt"].dt.hour // 6 == block]
    cal_row = cleaned["calendar"][cleaned["calendar"]["date"] == date_str]
    is_hol = int(cal_row["is_holiday"].iloc[0]) if not cal_row.empty else 0
    ramadan = int(cal_row["ramadan"].iloc[0]) if not cal_row.empty else 0

    lbl_row = cleaned["labels"][(cleaned["labels"]["feeder_id"] == feeder_id) & (cleaned["labels"]["date"] == date_str) & (cleaned["labels"]["block"] == block)]
    comp_snap = float(lbl_row["complaints_snap"].iloc[0]) if (not lbl_row.empty and pd.notna(lbl_row["complaints_snap"].iloc[0])) else 0.0

    row_dict = {
        "feeder_id": str(f_meta["feeder_id"]),
        "grid_station": str(f_meta["grid_station"]),
        "category": str(f_meta["category"]),
        "loss_band": str(f_meta["loss_band"]),
        "block": int(block),
        "critical": int(f_meta["critical"]),
        "capacity_mw": float(f_meta["capacity_mw"]),
        "transformer_age_years": int(f_meta["transformer_age_years"]),
        "priority_weight": float(f_meta["priority_weight"]),
        "dow": int(target_dt.day_of_week),
        "is_weekend": int(target_dt.day_of_week >= 5),
        "month": int(target_dt.month),
        "is_holiday": is_hol,
        "ramadan": ramadan,
        "complaints_snap": comp_snap,
        "blk_temp_mean": float(w_blk["temp_c"].mean()) if not w_blk.empty else np.nan,
        "blk_temp_max": float(w_blk["temp_c"].max()) if not w_blk.empty else np.nan,
        "blk_humidity_mean": float(w_blk["humidity"].mean()) if not w_blk.empty else np.nan,
        "blk_wind_max": float(w_blk["wind_kmh"].max()) if not w_blk.empty else np.nan,
        "blk_rain_sum": float(w_blk["rain_mm"].sum()) if not w_blk.empty else np.nan,
        "blk_cloud_mean": float(w_blk["cloud_pct"].mean()) if not w_blk.empty else np.nan,
        "day_temp_max": float(w_day["temp_c"].max()) if not w_day.empty else np.nan,
        "lf_7d_mean": lf_7d_mean,
        "lf_7d_max": lf_7d_max,
        "lf_7d_p90": lf_7d_p90,
        "hist_blk_lf_mean": hist_blk_lf_mean,
        "hist_7d_volt_mean": hist_7d_volt_mean,
        "hist_7d_volt_min": hist_7d_volt_min,
        "hist_7d_low_volt_hours": hist_7d_low_volt_hours,
        "hist_7d_shed_hours": hist_7d_shed_hours,
        "shed_hours_1d": shed_hours_1d,
        "hist_7d_trip_hours": hist_7d_trip_hours,
        "trips_7d_count": trips_7d_count,
        "trips_3d_count": trips_3d_count,
        "trips_1d_count": trips_1d_count,
        "trips_same_block_7d": trips_same_block_7d,
        "hours_since_last_trip": hours_since_last_trip,
        "station_trips_7d_count": station_trips_7d_count,
    }
    if overrides:
        for k, v in overrides.items():
            if k in row_dict:
                row_dict[k] = v
    return pd.DataFrame([row_dict])[ALL_FEATURES]
