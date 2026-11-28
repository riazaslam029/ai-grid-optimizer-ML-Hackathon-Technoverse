"""Task C CP-SAT shedding optimizer (OR-Tools) with exact Rule 3 pickup surge."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from ortools.sat.python import cp_model


def solve_station_day(
    point_demand_mw: np.ndarray,
    p90_demand_mw: np.ndarray,
    available_mw: np.ndarray,
    priority_weight: np.ndarray,
    critical: np.ndarray,
    safety_margin: float = 0.05,
    p90_blend: float = 0.50,
    max_daily_shed: int = 6,
    max_consec_shed: int = 2,
    time_limit_sec: float = 0.25,
) -> np.ndarray:
    """Solve optimal 24h shedding plan for one grid station via CP-SAT.

    Models:
    - Rule 1: minimize sum(point_demand * priority_weight * shed)
    - Rule 2: station ON load <= available_mw * (1 - safety_margin)
              (with breaker_open fallback if critical load alone exceeds supply)
    - Rule 3: exact pickup surge (1 + 0.12 * min(k, 3)) on returning hour
    - Rule 4: critical feeders fixed to shed = 0
    - Rule 5 & 6: soft penalties (+15/hr) beyond 6 daily or 2 consecutive shed hours
    """
    n_feeders, n_hours = point_demand_mw.shape
    point_d = np.maximum(np.asarray(point_demand_mw, dtype=np.float64), 0.0)
    p90_d = np.maximum(np.asarray(p90_demand_mw, dtype=np.float64), point_d)
    avail = np.maximum(np.asarray(available_mw, dtype=np.float64), 0.0)
    weights = np.asarray(priority_weight, dtype=np.float64)
    crit = (np.asarray(critical) > 0.5).astype(int)

    cap_d = (1.0 - p90_blend) * point_d + p90_blend * p90_d
    eff_avail = avail * (1.0 - safety_margin)

    # Fast early exit: if total station cap_d <= eff_avail in every hour, shed nothing
    if np.all(cap_d.sum(axis=0) <= eff_avail + 1e-6):
        return np.zeros((n_feeders, n_hours), dtype=np.int32)

    # Compute fast greedy warm-start (guaranteed feasible, 0-overload when physically possible)
    greedy_plan = solve_station_day_greedy(cap_d, eff_avail, weights, crit)

    # Scale to integer kW (for capacity) and centi-cost (for objective)
    cap_kw = np.round(cap_d * 1000.0).astype(np.int64)
    p1_kw = np.round(cap_d * 120.0).astype(np.int64)  # 0.12 * cap_d in kW
    avail_kw = np.floor(eff_avail * 1000.0).astype(np.int64)
    cost_c = np.round(point_d * weights[:, None] * 100.0).astype(np.int64)

    model = cp_model.CpModel()

    shed = {}
    on = {}
    ret1 = {}
    ret2 = {}
    ret3 = {}

    # Pre-identify unconstrained hours where even max 1.36x pickup cannot overload
    unconstrained_h = (cap_d.sum(axis=0) * 1.36) <= eff_avail + 1e-6

    for f in range(n_feeders):
        for h in range(n_hours):
            if crit[f] == 1 or unconstrained_h[h]:
                shed[f, h] = model.NewConstant(0)
                on[f, h] = model.NewConstant(1)
            else:
                s_var = model.NewBoolVar(f"s_{f}_{h}")
                shed[f, h] = s_var
                on[f, h] = s_var.Not()
                model.AddHint(s_var, int(greedy_plan[f, h]))

            if crit[f] == 0:
                if h >= 1:
                    r1 = model.NewBoolVar(f"r1_{f}_{h}")
                    ret1[f, h] = r1
                    model.AddBoolAnd([on[f, h], shed[f, h - 1]]).OnlyEnforceIf(r1)
                    model.AddBoolOr([shed[f, h], shed[f, h - 1].Not(), r1])
                if h >= 2:
                    r2 = model.NewBoolVar(f"r2_{f}_{h}")
                    ret2[f, h] = r2
                    model.AddBoolAnd([on[f, h], shed[f, h - 1], shed[f, h - 2]]).OnlyEnforceIf(r2)
                    model.AddBoolOr([shed[f, h], shed[f, h - 1].Not(), shed[f, h - 2].Not(), r2])
                if h >= 3:
                    r3 = model.NewBoolVar(f"r3_{f}_{h}")
                    ret3[f, h] = r3
                    model.AddBoolAnd([on[f, h], shed[f, h - 1], shed[f, h - 2], shed[f, h - 3]]).OnlyEnforceIf(r3)
                    model.AddBoolOr([shed[f, h], shed[f, h - 1].Not(), shed[f, h - 2].Not(), shed[f, h - 3].Not(), r3])

    obj_terms = []

    # Soft Rule 5 & 6 penalties (+15.00 = 1500 centi-cost)
    for f in range(n_feeders):
        if crit[f] == 1:
            continue
        for h in range(n_hours):
            obj_terms.append(int(cost_c[f, h]) * shed[f, h])

        d_exc = model.NewIntVar(0, n_hours, f"de_{f}")
        model.Add(d_exc >= sum(shed[f, h] for h in range(n_hours)) - max_daily_shed)
        obj_terms.append(1500 * d_exc)

        for h in range(max_consec_shed, n_hours):
            c_exc = model.NewBoolVar(f"ce_{f}_{h}")
            model.Add(
                sum(shed[f, t] for t in range(h - max_consec_shed, h + 1)) - max_consec_shed <= c_exc
            )
            obj_terms.append(1500 * c_exc)

    # Rule 2: Hourly supply constraint with exact conditional enforcement
    for h in range(n_hours):
        brk = model.NewBoolVar(f"brk_{h}")
        draw_terms = []
        for f in range(n_feeders):
            draw_terms.append(int(cap_kw[f, h]) * on[f, h])
            if (f, h) in ret1:
                draw_terms.append(int(p1_kw[f, h]) * ret1[f, h])
            if (f, h) in ret2:
                draw_terms.append(int(p1_kw[f, h]) * ret2[f, h])
            if (f, h) in ret3:
                draw_terms.append(int(p1_kw[f, h]) * ret3[f, h])
        model.Add(sum(draw_terms) <= int(avail_kw[h])).OnlyEnforceIf(brk.Not())

        # Strongly discourage breaker open unless shedding all non-critical feeders cannot meet supply
        station_cost_c = int(np.sum(cost_c[:, h])) * 2 + 5000
        obj_terms.append(station_cost_c * brk)

    model.Minimize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 4
    solver.parameters.interleave_search = True
    solver.parameters.max_deterministic_time = float(time_limit_sec)
    solver.parameters.random_seed = 42
    status = solver.Solve(model)

    plan = np.zeros((n_feeders, n_hours), dtype=np.int32)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for f in range(n_feeders):
            if crit[f] == 1:
                continue
            for h in range(n_hours):
                plan[f, h] = int(solver.Value(shed[f, h]))
    else:
        plan = greedy_plan
    return plan


def solve_station_day_greedy(
    demand_mw: np.ndarray,
    effective_avail_mw: np.ndarray,
    priority_weight: np.ndarray,
    critical: np.ndarray,
) -> np.ndarray:
    """Fast greedy baseline: shed lowest priority_weight feeders per overloaded hour."""
    n_feeders, n_hours = demand_mw.shape
    plan = np.zeros((n_feeders, n_hours), dtype=np.int32)
    k_prev = np.zeros(n_feeders, dtype=np.int32)
    daily_cnt = np.zeros(n_feeders, dtype=np.int32)
    consec_cnt = np.zeros(n_feeders, dtype=np.int32)

    for h in range(n_hours):
        draw = sum(
            demand_mw[f, h] * (1.0 + 0.12 * min(int(k_prev[f]), 3))
            for f in range(n_feeders)
        )
        if draw > effective_avail_mw[h]:
            candidates = [f for f in range(n_feeders) if critical[f] == 0]
            candidates.sort(key=lambda f: (
                daily_cnt[f] >= 6,
                consec_cnt[f] >= 2,
                priority_weight[f],
                -demand_mw[f, h],
            ))
            for f in candidates:
                if draw <= effective_avail_mw[h]:
                    break
                cur_f_draw = demand_mw[f, h] * (1.0 + 0.12 * min(int(k_prev[f]), 3))
                plan[f, h] = 1
                draw -= cur_f_draw

        for f in range(n_feeders):
            if plan[f, h] == 1:
                k_prev[f] += 1
                daily_cnt[f] += 1
                consec_cnt[f] += 1
            else:
                k_prev[f] = 0
                consec_cnt[f] = 0
    return plan


def optimize_dataframe(
    df_b: pd.DataFrame,
    station_supply: pd.DataFrame,
    feeders: pd.DataFrame,
    safety_margin: float = 0.05,
    p90_blend: float = 0.50,
) -> pd.DataFrame:
    """Optimize shedding plan for all (window_id, grid_station, date) groups."""
    base = df_b.drop(
        columns=[c for c in ["grid_station", "priority_weight", "critical"] if c in df_b.columns]
    )
    merged = base.merge(
        feeders[["feeder_id", "grid_station", "priority_weight", "critical"]],
        on="feeder_id",
        how="left",
    )

    has_win = "window_id" in merged.columns
    date_col = "date" if "date" in merged.columns else "date_str"
    sup_date_col = "date" if "date" in station_supply.columns else "date_str"

    grp_cols = (["window_id", "grid_station", date_col] if has_win else ["grid_station", date_col])
    f_meta = feeders.set_index("feeder_id")

    tasks = []
    for key, g_df in merged.groupby(grp_cols, sort=False):
        if has_win:
            wid, gs, dt_val = key
            sup_sub = station_supply[
                (station_supply["window_id"] == wid)
                & (station_supply["grid_station"] == gs)
                & (station_supply[sup_date_col] == dt_val)
            ].sort_values("hour")
        else:
            wid = None
            gs, dt_val = key
            sup_sub = station_supply[
                (station_supply["grid_station"] == gs)
                & (station_supply[sup_date_col] == dt_val)
            ].sort_values("hour")

        avail = sup_sub["available_mw"].to_numpy(dtype=np.float64)
        fids = sorted(g_df["feeder_id"].unique())
        piv_pt = g_df.pivot(index="feeder_id", columns="hour", values="pred_demand_mw").loc[fids, range(24)]
        p90_col = "pred_p90_mw" if "pred_p90_mw" in g_df.columns else "pred_demand_mw"
        piv_p90 = g_df.pivot(index="feeder_id", columns="hour", values=p90_col).loc[fids, range(24)]

        weights = f_meta.loc[fids, "priority_weight"].to_numpy(dtype=np.float64)
        crit = f_meta.loc[fids, "critical"].to_numpy(dtype=np.int32)
        tasks.append((wid, gs, dt_val, fids, piv_pt.to_numpy(dtype=np.float64), piv_p90.to_numpy(dtype=np.float64), avail, weights, crit))

    def _run_one(item):
        wid, gs, dt_val, fids, pt_arr, p90_arr, avail_arr, w_arr, c_arr = item
        plan = solve_station_day(
            point_demand_mw=pt_arr,
            p90_demand_mw=p90_arr,
            available_mw=avail_arr,
            priority_weight=w_arr,
            critical=c_arr,
            safety_margin=safety_margin,
            p90_blend=p90_blend,
            time_limit_sec=0.22,
        )
        return wid, dt_val, fids, plan

    results = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        for wid, dt_val, fids, plan in ex.map(_run_one, tasks):
            for fi, fid in enumerate(fids):
                for h in range(24):
                    rec = {"feeder_id": fid, date_col: dt_val, "hour": h, "shed": int(plan[fi, h])}
                    if has_win:
                        rec["window_id"] = wid
                    results.append(rec)

    plan_df = pd.DataFrame(results)
    join_cols = (["window_id", "feeder_id", date_col, "hour"] if has_win else ["feeder_id", date_col, "hour"])
    out = df_b.merge(plan_df, on=join_cols, how="left")
    out["shed"] = out["shed"].fillna(0).astype(int)
    return out
