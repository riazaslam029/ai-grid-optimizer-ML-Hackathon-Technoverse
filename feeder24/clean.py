"""Shared data loading, validation, and cleaning pipeline for FEEDER-24.

Used identically during training, local validation, CLI inference (run.py),
and the Streamlit control-room app (app.py) to guarantee zero train/serve skew.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


REQUIRED_FEEDER_COLS = {
    "feeder_id", "grid_station", "category", "critical",
    "capacity_mw", "transformer_age_years", "loss_band",
    "priority_weight", "commissioned",
}
REQUIRED_CALENDAR_COLS = {"date", "is_holiday", "ramadan"}
REQUIRED_METER_COLS = {"feeder_id", "ts", "load", "voltage_kv"}
REQUIRED_SHED_COLS = {"feeder_id", "date", "start_time", "end_time", "type"}
REQUIRED_TRIP_COLS = {"feeder_id", "trip_time", "restored_time", "cause"}
REQUIRED_WEATHER_COLS = {
    "ts_local", "temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct", "source"
}
REQUIRED_SUPPLY_COLS = {"window_id", "grid_station", "date", "hour", "available_mw"}
REQUIRED_TASK_A_TEST_COLS = {
    "row_id", "window_id", "feeder_id", "date", "block", "complaints_24h"
}
REQUIRED_TASK_B_TEST_COLS = {"row_id", "window_id", "feeder_id", "date", "hour"}


@dataclass
class CleanedDataset:
    """Container for cleaned, aligned tables and data-quality diagnostics."""
    feeders: pd.DataFrame
    calendar: pd.DataFrame
    meter: pd.DataFrame
    shedding_log: pd.DataFrame
    trip_log: pd.DataFrame
    weather: pd.DataFrame
    station_supply: Optional[pd.DataFrame] = None
    task_a_rows: Optional[pd.DataFrame] = None
    task_b_rows: Optional[pd.DataFrame] = None
    task_a_labels: Optional[pd.DataFrame] = None
    warnings: List[str] = field(default_factory=list)
    stats: Dict[str, int] = field(default_factory=dict)


def _check_columns(df: pd.DataFrame, required: set, name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"File '{name}' is missing required columns: {sorted(missing)}")


def _read_csv_checked(path: Path, required_cols: set, label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    df = pd.read_csv(path)
    _check_columns(df, required_cols, label)
    return df


def _fix_kw_units_per_group(
    df: pd.DataFrame,
    group_cols: List[str],
    cap_map: Dict[str, float],
) -> Tuple[pd.DataFrame, List[str]]:
    """Detect and convert kW->MW per feeder-period without hardcoding feeder IDs.

    Handles whole-period kW, kW->MW meter reconfiguration step changes, and
    isolated kW spikes by checking loads against feeder rated capacity.
    """
    df = df.copy()
    notes: List[str] = []

    for key, idx in df.groupby(group_cols, sort=False).groups.items():
        fid = key[-1] if isinstance(key, tuple) else key
        cap = cap_map.get(fid, 10.0)
        sub = df.loc[idx].sort_values("ts_pkt")
        pos_mask = sub["load"].notna() & (sub["load"] > 0)
        if not pos_mask.any():
            continue

        pos_sub = sub.loc[pos_mask]
        loads = pos_sub["load"]
        if loads.max() <= 3.0 * cap:
            continue

        high_pos = pos_sub[pos_sub["load"] > 3.5 * cap]
        if len(high_pos) == 0:
            continue

        last_high_ts = high_pos["ts_pkt"].max()
        first_high_ts = high_pos["ts_pkt"].min()
        after_high = pos_sub[pos_sub["ts_pkt"] > last_high_ts]
        before_high = pos_sub[pos_sub["ts_pkt"] < first_high_ts]

        # Case 1: Entire series is in kW (no valid MW segment after or before)
        if len(after_high) == 0 and len(before_high) == 0:
            mask = sub["load"].notna() & (sub["load"] > 0)
            n_fix = int(mask.sum())
            df.loc[sub.index[mask], "load"] = df.loc[sub.index[mask], "load"] / 1000.0
            notes.append(f"{key}: entire series ({n_fix} rows) converted kW->MW")
            continue

        # Case 2: kW -> MW reconfiguration at last_high_ts
        up_to_last = pos_sub[pos_sub["ts_pkt"] <= last_high_ts]
        if (
            len(after_high) > 0
            and after_high["load"].max() <= 3.0 * cap
            and len(up_to_last) >= 3
            and up_to_last["load"].median() > 3.0 * cap
        ):
            fix_mask = (sub["ts_pkt"] <= last_high_ts) & sub["load"].notna() & (sub["load"] > 0)
            n_fix = int(fix_mask.sum())
            df.loc[sub.index[fix_mask], "load"] = df.loc[sub.index[fix_mask], "load"] / 1000.0
            notes.append(
                f"{key}: kW->MW reconfiguration at {last_high_ts} ({n_fix} rows converted)"
            )
            continue

        # Case 3: MW -> kW reconfiguration at first_high_ts
        from_first = pos_sub[pos_sub["ts_pkt"] >= first_high_ts]
        if (
            len(before_high) > 0
            and before_high["load"].max() <= 3.0 * cap
            and len(from_first) >= 3
            and from_first["load"].median() > 3.0 * cap
        ):
            fix_mask = (sub["ts_pkt"] >= first_high_ts) & sub["load"].notna() & (sub["load"] > 0)
            n_fix = int(fix_mask.sum())
            df.loc[sub.index[fix_mask], "load"] = df.loc[sub.index[fix_mask], "load"] / 1000.0
            notes.append(
                f"{key}: MW->kW reconfiguration at {first_high_ts} ({n_fix} rows converted)"
            )
            continue

        # Case 4: Fallback for isolated kW readings
        spike_mask = sub["load"].notna() & (sub["load"] > 3.5 * cap)
        n_fix = int(spike_mask.sum())
        df.loc[sub.index[spike_mask], "load"] = df.loc[sub.index[spike_mask], "load"] / 1000.0
        notes.append(f"{key}: {n_fix} high-ratio rows converted kW->MW")

    return df, notes


def _compute_hourly_overlap_fraction(
    events: pd.DataFrame,
    start_col: str,
    end_col: str,
    has_window: bool,
    valid_hours_min: Optional[pd.Timestamp] = None,
    valid_hours_max: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Compute fractional coverage in [0, 1] for each (window_id?, feeder_id, ts_pkt)."""
    rows: List[Tuple] = []
    for row in events.itertuples(index=False):
        st = getattr(row, start_col)
        en = getattr(row, end_col)
        if pd.isna(st) or pd.isna(en) or en <= st:
            continue
        if valid_hours_min is not None and en <= valid_hours_min:
            continue
        if valid_hours_max is not None and st >= valid_hours_max + pd.Timedelta(hours=1):
            continue

        h0 = st.floor("h")
        h1 = (en - pd.Timedelta(seconds=1)).floor("h")
        if valid_hours_min is not None:
            h0 = max(h0, valid_hours_min)
        if valid_hours_max is not None:
            h1 = min(h1, valid_hours_max)
        if h1 < h0:
            continue

        wid = getattr(row, "window_id", None) if has_window else None
        fid = getattr(row, "feeder_id")
        cur = h0
        while cur <= h1:
            nxt = cur + pd.Timedelta(hours=1)
            ov = (min(en, nxt) - max(st, cur)).total_seconds() / 3600.0
            if ov > 0:
                if has_window:
                    rows.append((wid, fid, cur, ov))
                else:
                    rows.append((fid, cur, ov))
            cur = nxt

    cols = (["window_id", "feeder_id", "ts_pkt", "frac"] if has_window
            else ["feeder_id", "ts_pkt", "frac"])
    if not rows:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(rows, columns=cols)
    grp_cols = ["window_id", "feeder_id", "ts_pkt"] if has_window else ["feeder_id", "ts_pkt"]
    out = out.groupby(grp_cols, as_index=False)["frac"].sum()
    out["frac"] = out["frac"].clip(0.0, 1.0)
    return out


def _compute_pickup_k(df: pd.DataFrame, group_cols: List[str]) -> np.ndarray:
    """Compute k_prev_shed in {0,1,2,3} for uncensored hours right after shedding."""
    k_arr = np.zeros(len(df), dtype=np.int32)
    # df must already be sorted by group_cols + ["ts_pkt"]
    shed_frac = df["shed_frac"].to_numpy()
    trip_frac = df["trip_frac"].to_numpy()
    load_vals = df["load"].fillna(0.0).to_numpy()

    for _, idx in df.groupby(group_cols, sort=False).groups.items():
        pos = df.index.get_indexer(idx)
        k = 0
        for p in pos:
            if shed_frac[p] >= 0.5 or (shed_frac[p] > 0 and load_vals[p] <= 0):
                k = min(3, k + 1)
                k_arr[p] = 0
            elif trip_frac[p] > 0 or load_vals[p] <= 0:
                # Trips and zero-outages do NOT count towards pickup k
                k = 0
                k_arr[p] = 0
            else:
                k_arr[p] = k
                k = 0
    return k_arr


def load_and_clean(
    data_dir: str | Path,
    mode: str = "test",
    root_dir: Optional[str | Path] = None,
) -> CleanedDataset:
    """Load and clean either 'train' or 'test'-layout directory.

    Parameters
    ----------
    data_dir : path to train/ or test-layout folder.
    mode     : 'train' or 'test'.
    root_dir : parent directory containing feeders.csv and calendar.csv
               (defaults to data_dir.parent, or data_dir if present inside).
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_path}")

    if root_dir is None:
        candidates = [
            data_path,
            data_path.parent,
            Path(__file__).resolve().parent.parent / "data",
            Path.cwd() / "data",
        ]
        root_path = next((p for p in candidates if (p / "feeders.csv").exists()), data_path.parent)
    else:
        root_path = Path(root_dir)

    warnings: List[str] = []
    stats: Dict[str, int] = {}

    feeders = _read_csv_checked(root_path / "feeders.csv", REQUIRED_FEEDER_COLS, "feeders.csv")
    calendar = _read_csv_checked(root_path / "calendar.csv", REQUIRED_CALENDAR_COLS, "calendar.csv")
    feeders["commissioned_dt"] = pd.to_datetime(feeders["commissioned"])
    calendar["date_dt"] = pd.to_datetime(calendar["date"])

    has_window = mode == "test"
    meter_req = REQUIRED_METER_COLS | ({"window_id"} if has_window else set())
    shed_req = REQUIRED_SHED_COLS | ({"window_id"} if has_window else set())
    trip_req = REQUIRED_TRIP_COLS | ({"window_id"} if has_window else set())
    weather_req = REQUIRED_WEATHER_COLS | ({"window_id"} if has_window else set())

    meter = _read_csv_checked(data_path / "meter_readings.csv", meter_req, "meter_readings.csv")
    shed_log = _read_csv_checked(data_path / "shedding_log.csv", shed_req, "shedding_log.csv")
    trip_log = _read_csv_checked(data_path / "trip_log.csv", trip_req, "trip_log.csv")
    weather = _read_csv_checked(data_path / "weather.csv", weather_req, "weather.csv")

    station_supply = None
    task_a_rows = None
    task_b_rows = None
    task_a_labels = None

    if has_window:
        station_supply = _read_csv_checked(
            data_path / "station_supply.csv", REQUIRED_SUPPLY_COLS, "station_supply.csv"
        )
        task_a_rows = _read_csv_checked(
            data_path / "task_a_rows.csv", REQUIRED_TASK_A_TEST_COLS, "task_a_rows.csv"
        )
        task_b_rows = _read_csv_checked(
            data_path / "task_b_rows.csv", REQUIRED_TASK_B_TEST_COLS, "task_b_rows.csv"
        )
        # Verify station mapping consistency
        known_stations = set(feeders["grid_station"].unique())
        sup_stations = set(station_supply["grid_station"].unique())
        if sup_stations != known_stations:
            warnings.append(
                f"Station mismatch between feeders.csv {sorted(known_stations)} "
                f"and station_supply.csv {sorted(sup_stations)}"
            )
    else:
        task_a_labels = _read_csv_checked(
            data_path / "task_a_labels.csv",
            {"feeder_id", "date", "block", "complaints_24h", "trip"},
            "task_a_labels.csv",
        )

    # 1. Timestamps: meter ts is UTC -> PKT (UTC+5)
    meter["ts_pkt"] = pd.to_datetime(meter["ts"]) + pd.Timedelta(hours=5)
    dup_keys = (["window_id", "feeder_id", "ts_pkt"] if has_window else ["feeder_id", "ts_pkt"])
    n_before = len(meter)
    meter = meter.drop_duplicates(subset=dup_keys, keep="first")
    n_dups = n_before - len(meter)
    stats["duplicates_removed"] = int(n_dups)
    if n_dups > 0:
        warnings.append(f"Removed {n_dups} duplicate meter readings")

    # 2. Unit conversion (kW -> MW) per feeder/window-feeder
    cap_map = dict(zip(feeders["feeder_id"], feeders["capacity_mw"]))
    grp_cols = ["window_id", "feeder_id"] if has_window else ["feeder_id"]
    meter, unit_notes = _fix_kw_units_per_group(meter, grp_cols, cap_map)
    stats["unit_conversions"] = len(unit_notes)
    if unit_notes:
        warnings.append(
            f"Converted kW->MW in {len(unit_notes)} feeder-series: " + "; ".join(unit_notes[:5])
            + ("..." if len(unit_notes) > 5 else "")
        )

    # 3. Reindex to complete hourly grid
    all_feeders = sorted(feeders["feeder_id"].unique())
    if has_window:
        # Each window has 7 history days ending at target_date - 1d 23:00
        win_targets = (
            task_b_rows[["window_id", "date"]].drop_duplicates()
            .assign(target_dt=lambda d: pd.to_datetime(d["date"]))
            .sort_values("window_id")
        )
        grid_parts = []
        for row in win_targets.itertuples(index=False):
            h_end = row.target_dt - pd.Timedelta(hours=1)
            h_start = row.target_dt - pd.Timedelta(days=7)
            hrs = pd.date_range(h_start, h_end, freq="1h")
            w_grid = pd.MultiIndex.from_product(
                [[row.window_id], all_feeders, hrs],
                names=["window_id", "feeder_id", "ts_pkt"],
            ).to_frame(index=False)
            grid_parts.append(w_grid)
        full_grid = pd.concat(grid_parts, ignore_index=True)
        meter_full = full_grid.merge(
            meter[["window_id", "feeder_id", "ts_pkt", "load", "voltage_kv"]],
            on=["window_id", "feeder_id", "ts_pkt"],
            how="left",
        )
        min_ts, max_ts = meter_full["ts_pkt"].min(), meter_full["ts_pkt"].max()
    else:
        min_ts = meter["ts_pkt"].min().floor("D")
        max_ts = meter["ts_pkt"].max()
        hrs = pd.date_range(min_ts, max_ts, freq="1h")
        full_grid = pd.MultiIndex.from_product(
            [all_feeders, hrs], names=["feeder_id", "ts_pkt"]
        ).to_frame(index=False)
        # Respect commissioning date (e.g. F40 commissioned 2026-02-01)
        full_grid = full_grid.merge(
            feeders[["feeder_id", "commissioned_dt"]], on="feeder_id", how="left"
        )
        full_grid = full_grid[full_grid["ts_pkt"] >= full_grid["commissioned_dt"]].drop(
            columns=["commissioned_dt"]
        )
        meter_full = full_grid.merge(
            meter[["feeder_id", "ts_pkt", "load", "voltage_kv"]],
            on=["feeder_id", "ts_pkt"],
            how="left",
        )

    n_gaps = int(meter_full["load"].isna().sum())
    stats["missing_hours_filled"] = n_gaps
    if n_gaps > 0:
        warnings.append(f"Detected {n_gaps} missing hourly meter slots (flagged in censoring mask)")

    # 4. Clean shedding_log & compute fractional hour coverage
    shed_clean = shed_log.copy()
    shed_dt = pd.to_datetime(shed_clean["date"], format="%d/%m/%Y", errors="coerce")
    bad_shed_dates = int(shed_dt.isna().sum())
    if bad_shed_dates > 0:
        warnings.append(f"Dropped {bad_shed_dates} shedding_log rows with invalid dd/mm/yyyy dates")
        shed_clean = shed_clean[shed_dt.notna()].copy()
        shed_dt = shed_dt[shed_dt.notna()]

    st_td = pd.to_timedelta(shed_clean["start_time"].astype(str) + ":00", errors="coerce")
    en_td = pd.to_timedelta(shed_clean["end_time"].astype(str) + ":00", errors="coerce")
    valid_t = st_td.notna() & en_td.notna()
    if not valid_t.all():
        n_bad_t = int((~valid_t).sum())
        warnings.append(f"Dropped {n_bad_t} shedding_log rows with invalid time strings")
        shed_clean = shed_clean[valid_t].copy()
        shed_dt = shed_dt[valid_t]
        st_td = st_td[valid_t]
        en_td = en_td[valid_t]

    shed_clean["start_dt"] = shed_dt + st_td
    shed_clean["end_dt"] = shed_dt + en_td
    cross_midnight = shed_clean["end_dt"] <= shed_clean["start_dt"]
    shed_clean.loc[cross_midnight, "end_dt"] += pd.Timedelta(days=1)
    stats["shedding_midnight_crossings"] = int(cross_midnight.sum())

    shed_frac_df = _compute_hourly_overlap_fraction(
        shed_clean, "start_dt", "end_dt", has_window, min_ts, max_ts
    ).rename(columns={"frac": "shed_frac"})

    # 5. Clean trip_log & compute fractional hour coverage
    trip_clean = trip_log.copy()
    n_missing_cause = int(trip_clean["cause"].isna().sum())
    trip_clean["cause"] = trip_clean["cause"].fillna("unknown").astype(str)
    stats["trip_missing_causes"] = n_missing_cause
    trip_clean["trip_dt"] = pd.to_datetime(trip_clean["trip_time"])
    trip_clean["restored_dt"] = pd.to_datetime(trip_clean["restored_time"])
    bad_trip = trip_clean["restored_dt"] <= trip_clean["trip_dt"]
    if bad_trip.any():
        warnings.append(f"Clamped {int(bad_trip.sum())} trip rows where restored_time <= trip_time")
        trip_clean.loc[bad_trip, "restored_dt"] = trip_clean.loc[bad_trip, "trip_dt"] + pd.Timedelta(hours=1)

    trip_frac_df = _compute_hourly_overlap_fraction(
        trip_clean, "trip_dt", "restored_dt", has_window, min_ts, max_ts
    ).rename(columns={"frac": "trip_frac"})

    # 6. Merge censoring masks & compute pickup k
    merge_keys = ["window_id", "feeder_id", "ts_pkt"] if has_window else ["feeder_id", "ts_pkt"]
    meter_full = meter_full.merge(shed_frac_df, on=merge_keys, how="left")
    meter_full = meter_full.merge(trip_frac_df, on=merge_keys, how="left")
    meter_full["shed_frac"] = meter_full["shed_frac"].fillna(0.0)
    meter_full["trip_frac"] = meter_full["trip_frac"].fillna(0.0)

    meter_full = meter_full.sort_values(merge_keys).reset_index(drop=True)
    meter_full["is_zero_outage"] = (
        meter_full["load"].isna()
        | (meter_full["load"] <= 0)
        | meter_full["voltage_kv"].isna()
        | (meter_full["voltage_kv"] <= 0)
    )
    meter_full["is_uncensored"] = (
        (~meter_full["is_zero_outage"])
        & (meter_full["shed_frac"] == 0.0)
        & (meter_full["trip_frac"] == 0.0)
    )
    meter_full["k_prev_shed"] = _compute_pickup_k(meter_full, grp_cols)
    meter_full["load_mw"] = meter_full["load"]
    meter_full["load_mw_nopickup"] = np.where(
        meter_full["is_uncensored"],
        meter_full["load_mw"] / (1.0 + 0.12 * meter_full["k_prev_shed"]),
        np.nan,
    )

    n_zero = int((meter_full["load"].fillna(0) <= 0).sum())
    stats["zero_or_missing_rows"] = n_zero
    stats["uncensored_rows"] = int(meter_full["is_uncensored"].sum())

    # 7. Clean weather
    weather_clean = weather.copy()
    weather_clean["ts_pkt"] = pd.to_datetime(weather_clean["ts_local"])
    w_dedup = ["window_id", "ts_pkt"] if has_window else ["ts_pkt"]
    weather_clean = weather_clean.drop_duplicates(subset=w_dedup, keep="first").sort_values(w_dedup)

    clamp_count = 0
    for col, lo, hi in [
        ("temp_c", -10.0, 55.0),
        ("humidity", 0.0, 100.0),
        ("wind_kmh", 0.0, 200.0),
        ("rain_mm", 0.0, 300.0),
        ("cloud_pct", 0.0, 100.0),
    ]:
        bad = (weather_clean[col] < lo) | (weather_clean[col] > hi) | weather_clean[col].isna()
        if bad.any():
            clamp_count += int(bad.sum())
            weather_clean[col] = weather_clean[col].clip(lo, hi).ffill().bfill()
    stats["weather_clamped"] = clamp_count
    if clamp_count > 0:
        warnings.append(f"Clamped/imputed {clamp_count} out-of-range weather values")

    return CleanedDataset(
        feeders=feeders,
        calendar=calendar,
        meter=meter_full,
        shedding_log=shed_clean,
        trip_log=trip_clean,
        weather=weather_clean,
        station_supply=station_supply,
        task_a_rows=task_a_rows,
        task_b_rows=task_b_rows,
        task_a_labels=task_a_labels,
        warnings=warnings,
        stats=stats,
    )
