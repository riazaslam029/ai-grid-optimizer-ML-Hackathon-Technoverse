"""Exact Task C replay simulator implementing all 6 rules from FEEDER-24 PDF."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd


@dataclass
class ReplayResult:
    """Detailed breakdown of a 24-hour station or multi-station replay."""
    total_cost: float
    unserved_cost: float
    overload_cost: float
    critical_penalty: float
    daily_limit_penalty: float
    consec_limit_penalty: float
    overload_hours: int
    effective_shed_hours: int
    total_lost_feeder_hours: int


def simulate_station_day(
    real_demand_mw: np.ndarray,
    available_mw: np.ndarray,
    shed_plan: np.ndarray,
    priority_weight: np.ndarray,
    critical: np.ndarray,
) -> ReplayResult:
    """Replay a 24h shedding plan for one grid station against real demand.

    Parameters
    ----------
    real_demand_mw : shape (n_feeders, 24)
    available_mw   : shape (24,)
    shed_plan      : shape (n_feeders, 24), binary {0, 1}
    priority_weight: shape (n_feeders,)
    critical       : shape (n_feeders,), binary {0, 1}
    """
    n_feeders, n_hours = real_demand_mw.shape
    if n_hours != 24:
        raise ValueError(f"Expected 24 hours, got {n_hours}")
    if shed_plan.shape != (n_feeders, 24):
        raise ValueError(f"shed_plan shape {shed_plan.shape} != {(n_feeders, 24)}")

    shed_plan = (np.asarray(shed_plan) > 0.5).astype(np.int32)
    critical = (np.asarray(critical) > 0.5).astype(np.int32)
    priority_weight = np.asarray(priority_weight, dtype=np.float64)
    real_demand_mw = np.asarray(real_demand_mw, dtype=np.float64)
    available_mw = np.asarray(available_mw, dtype=np.float64)

    unserved_cost = 0.0
    overload_cost = 0.0
    critical_penalty = 0.0
    daily_limit_penalty = 0.0
    consec_limit_penalty = 0.0
    overload_hours = 0
    effective_shed_hours = 0
    total_lost_feeder_hours = 0

    k_prev_shed = np.zeros(n_feeders, dtype=np.int32)
    total_shed_count = np.zeros(n_feeders, dtype=np.int32)
    consec_shed_count = np.zeros(n_feeders, dtype=np.int32)

    for h in range(n_hours):
        eff_shed = np.zeros(n_feeders, dtype=np.int32)
        for f in range(n_feeders):
            if shed_plan[f, h] == 1:
                if critical[f] == 1:
                    # Rule 4: Critical feeders may not be shed; ignored & charged 30/hr
                    critical_penalty += 30.0
                    eff_shed[f] = 0
                else:
                    eff_shed[f] = 1
            else:
                eff_shed[f] = 0

        # Compute station load of feeders left ON, including Rule 3 pickup surge
        station_draw = 0.0
        for f in range(n_feeders):
            if eff_shed[f] == 0:
                k_eff = min(int(k_prev_shed[f]), 3)
                station_draw += real_demand_mw[f, h] * (1.0 + 0.12 * k_eff)

        is_overload = station_draw > available_mw[h] + 1e-12

        if is_overload:
            overload_hours += 1
            # Rule 2: Station breaker opens; EVERY feeder loses this hour (critical too)
            for f in range(n_feeders):
                cost_fh = real_demand_mw[f, h] * priority_weight[f]
                overload_cost += cost_fh
                total_lost_feeder_hours += 1
                # Rule 3: Only hours YOU shed count towards k. An hour lost to overload does not.
                if eff_shed[f] == 1:
                    effective_shed_hours += 1
                    k_prev_shed[f] += 1
                    total_shed_count[f] += 1
                    consec_shed_count[f] += 1
                    if consec_shed_count[f] > 2:
                        consec_limit_penalty += 15.0
                else:
                    k_prev_shed[f] = 0
                    consec_shed_count[f] = 0
        else:
            for f in range(n_feeders):
                if eff_shed[f] == 1:
                    # Rule 1: Unserved load cost
                    unserved_cost += real_demand_mw[f, h] * priority_weight[f]
                    effective_shed_hours += 1
                    total_lost_feeder_hours += 1
                    k_prev_shed[f] += 1
                    total_shed_count[f] += 1
                    consec_shed_count[f] += 1
                    if consec_shed_count[f] > 2:
                        consec_limit_penalty += 15.0
                else:
                    k_prev_shed[f] = 0
                    consec_shed_count[f] = 0

    # Rule 5: Daily limit (> 6 shed hours/day -> +15 per extra hour)
    for f in range(n_feeders):
        if total_shed_count[f] > 6:
            daily_limit_penalty += 15.0 * (total_shed_count[f] - 6)

    total_cost = (
        unserved_cost
        + overload_cost
        + critical_penalty
        + daily_limit_penalty
        + consec_limit_penalty
    )
    return ReplayResult(
        total_cost=float(total_cost),
        unserved_cost=float(unserved_cost),
        overload_cost=float(overload_cost),
        critical_penalty=float(critical_penalty),
        daily_limit_penalty=float(daily_limit_penalty),
        consec_limit_penalty=float(consec_limit_penalty),
        overload_hours=int(overload_hours),
        effective_shed_hours=int(effective_shed_hours),
        total_lost_feeder_hours=int(total_lost_feeder_hours),
    )


def simulate_dataframe(
    df_day: pd.DataFrame,
    station_supply_day: pd.DataFrame,
    feeders: pd.DataFrame,
    demand_col: str = "real_demand_mw",
    shed_col: str = "shed",
) -> Tuple[float, Dict[str, ReplayResult]]:
    """Simulate a full day across all grid stations in df_day."""
    base = df_day.drop(
        columns=[c for c in ["grid_station", "priority_weight", "critical"] if c in df_day.columns]
    )
    merged = base.merge(
        feeders[["feeder_id", "grid_station", "priority_weight", "critical"]],
        on="feeder_id",
        how="left",
    )
    total = 0.0
    by_station: Dict[str, ReplayResult] = {}

    for gs, g_df in merged.groupby("grid_station"):
        sup_gs = station_supply_day[station_supply_day["grid_station"] == gs].sort_values("hour")
        avail = sup_gs["available_mw"].to_numpy(dtype=np.float64)
        fids = sorted(g_df["feeder_id"].unique())
        piv_d = g_df.pivot(index="feeder_id", columns="hour", values=demand_col).loc[fids, range(24)]
        piv_s = g_df.pivot(index="feeder_id", columns="hour", values=shed_col).loc[fids, range(24)]
        f_meta = feeders.set_index("feeder_id").loc[fids]

        res = simulate_station_day(
            real_demand_mw=piv_d.to_numpy(dtype=np.float64),
            available_mw=avail,
            shed_plan=piv_s.to_numpy(dtype=np.int32),
            priority_weight=f_meta["priority_weight"].to_numpy(dtype=np.float64),
            critical=f_meta["critical"].to_numpy(dtype=np.int32),
        )
        by_station[gs] = res
        total += res.total_cost

    return total, by_station
