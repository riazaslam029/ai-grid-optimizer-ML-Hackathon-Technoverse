"""Tune Task C (safety_margin, p90_blend) on historical replay simulations."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from clean import load_and_clean
from features import CAT_COLS_B, build_task_b_dataset
from optimizer import solve_station_day, solve_station_day_greedy
from simulator import simulate_station_day


def tune_task_c_margin(
    data_root: Path = Path("data"),
    models_dir: Path = Path("feeder24/models"),
) -> Dict:
    with open(models_dir / "config.json", "r") as f:
        cfg = json.load(f)
    with open(models_dir / "task_b_point.pkl", "rb") as f:
        model_b = pickle.load(f)
    with open(models_dir / "task_b_p90.pkl", "rb") as f:
        model_b_p90 = pickle.load(f)

    tr_clean = load_and_clean(data_root / "train", mode="train", root_dir=data_root)
    te_clean = load_and_clean(data_root / "test", mode="test", root_dir=data_root)

    # Build Task B predictions on May-Jun 2026 validation period using noisy weather
    # (simulating real forecast error!)
    df_b_full, feat_b = build_task_b_dataset(tr_clean, mode="train", add_weather_noise=True, seed=77)
    val_df = df_b_full[(df_b_full["date_str"] >= "2026-05-01") & (df_b_full["date_str"] < "2026-07-01")].copy()
    for c, cats in cfg["cat_cols_b"].items():
        val_df[c] = pd.Categorical(val_df[c], categories=cats)

    cap = val_df["capacity_mw"].to_numpy()
    val_df["pred_demand_mw"] = np.clip(model_b.predict(val_df[feat_b]) * cap, 0.0, None)
    val_df["pred_p90_mw"] = np.maximum(val_df["pred_demand_mw"], np.clip(model_b_p90.predict(val_df[feat_b]) * cap, 0.0, None))
    val_df["real_demand_mw"] = val_df["load_mw_nopickup"]

    # Build complete (station, day) evaluation instances where all 24h x all feeders exist
    # (for any censored feeder-hour on a val day, fall back to pred_demand_mw + realistic residual)
    feeders = tr_clean.feeders.set_index("feeder_id")
    all_dates = sorted(val_df["date_str"].unique())
    # Sample 12 evenly spaced days across May-Jun 2026 (= 60 station-days)
    eval_dates = all_dates[::5][:12]

    # Measure test supply tightness ratio relative to predicted demand so synthetic supply matches test regime
    df_b_te, _ = build_task_b_dataset(te_clean, mode="test", add_weather_noise=False)
    for c, cats in cfg["cat_cols_b"].items():
        df_b_te[c] = pd.Categorical(df_b_te[c], categories=cats)
    df_b_te["pred_demand_mw"] = np.clip(model_b.predict(df_b_te[feat_b]) * df_b_te["capacity_mw"].to_numpy(), 0.0, None)
    te_st_dem = df_b_te.groupby(["window_id", "grid_station", "date_str", "hour"], as_index=False)["pred_demand_mw"].sum()
    te_sup_ratio = te_clean.station_supply.merge(
        te_st_dem, left_on=["window_id", "grid_station", "date", "hour"], right_on=["window_id", "grid_station", "date_str", "hour"]
    )
    te_sup_ratio["ratio"] = te_sup_ratio["available_mw"] / np.maximum(te_sup_ratio["pred_demand_mw"], 0.1)
    # Sample hourly tightness curves from actual test station-days
    ratio_curves = []
    for _, g in te_sup_ratio.sort_values("hour").groupby(["window_id", "grid_station"]):
        if len(g) == 24:
            ratio_curves.append(g["ratio"].to_numpy())

    rng = np.random.default_rng(123)
    instances: List[Tuple] = []
    # Also construct complete 24h grid for eval_dates from meter+preds
    from train import _build_all_hours_task_b_for_task_a
    # Quick prediction on all hours for eval_dates (including censored hours)
    m_sub = tr_clean.meter.copy()
    m_sub["date_str"] = m_sub["ts_pkt"].dt.strftime("%Y-%m-%d")
    m_sub["hour"] = m_sub["ts_pkt"].dt.hour
    m_sub = m_sub[m_sub["date_str"].isin(eval_dates)].copy()

    # Merge val_df (uncensored) with m_sub
    grid = m_sub[["feeder_id", "date_str", "hour", "load_mw_nopickup"]].merge(
        val_df[["feeder_id", "date_str", "hour", "pred_demand_mw", "pred_p90_mw"]],
        on=["feeder_id", "date_str", "hour"],
        how="left",
    ).merge(tr_clean.feeders[["feeder_id", "grid_station", "capacity_mw", "priority_weight", "critical"]], on="feeder_id")

    # Fill any rare missing/censored hour with feeder-hour median so matrix is full 24h
    fh_med = grid.groupby(["feeder_id", "hour"])["load_mw_nopickup"].transform("median")
    f_med = grid.groupby("feeder_id")["load_mw_nopickup"].transform("median")
    grid["real_mw"] = grid["load_mw_nopickup"].fillna(fh_med).fillna(f_med).fillna(grid["capacity_mw"] * 0.4)
    grid["pred_pt"] = grid["pred_demand_mw"].fillna(grid["real_mw"])
    grid["pred_p90"] = grid["pred_p90_mw"].fillna(grid["pred_pt"] * 1.15)

    for dt_val in eval_dates:
        d_sub = grid[grid["date_str"] == dt_val]
        for gs, g_df in d_sub.groupby("grid_station"):
            fids = sorted(g_df["feeder_id"].unique())
            real_m = g_df.pivot(index="feeder_id", columns="hour", values="real_mw").loc[fids, range(24)].to_numpy()
            pt_m = g_df.pivot(index="feeder_id", columns="hour", values="pred_pt").loc[fids, range(24)].to_numpy()
            p90_m = g_df.pivot(index="feeder_id", columns="hour", values="pred_p90").loc[fids, range(24)].to_numpy()
            weights = feeders.loc[fids, "priority_weight"].to_numpy(dtype=np.float64)
            crit = feeders.loc[fids, "critical"].to_numpy(dtype=np.int32)
            # Sample a realistic ratio curve from test supply distribution
            rc = ratio_curves[int(rng.integers(0, len(ratio_curves)))]
            avail = pt_m.sum(axis=0) * rc
            instances.append((real_m, pt_m, p90_m, avail, weights, crit))

    print(f"Tuning Task C margin on {len(instances)} historical station-days (test-matched supply tightness)...")

    # Baselines: No-Shed & Greedy (margin=0)
    noshed_costs, greedy_costs = [], []
    noshed_ovl, greedy_ovl = [], []
    for real_m, pt_m, p90_m, avail, weights, crit in instances:
        r_ns = simulate_station_day(real_m, avail, np.zeros_like(real_m, dtype=int), weights, crit)
        p_gr = solve_station_day_greedy(pt_m, avail, weights, crit)
        r_gr = simulate_station_day(real_m, avail, p_gr, weights, crit)
        noshed_costs.append(r_ns.total_cost)
        greedy_costs.append(r_gr.total_cost)
        noshed_ovl.append(r_ns.overload_hours)
        greedy_ovl.append(r_gr.overload_hours)

    print(f"  No-Shed baseline: mean_cost={np.mean(noshed_costs):.2f}, mean_ovl_hrs={np.mean(noshed_ovl):.2f}")
    print(f"  Greedy (m=0.00):  mean_cost={np.mean(greedy_costs):.2f}, mean_ovl_hrs={np.mean(greedy_ovl):.2f}")

    # Sweep p90_blend and safety_margin
    sweep_results = []
    best_cfg = None
    best_mean_cost = float("inf")

    for blend in [0.0, 0.5, 1.0]:
        for margin in [-0.02, 0.00, 0.02, 0.04, 0.06, 0.08, 0.10]:
            costs, ovls, uns = [], [], []
            for real_m, pt_m, p90_m, avail, weights, crit in instances:
                plan = solve_station_day(pt_m, p90_m, avail, weights, crit, safety_margin=margin, p90_blend=blend, time_limit_sec=0.10)
                res = simulate_station_day(real_m, avail, plan, weights, crit)
                costs.append(res.total_cost)
                ovls.append(res.overload_hours)
                uns.append(res.unserved_cost)
            mc = float(np.mean(costs))
            mo = float(np.mean(ovls))
            mu = float(np.mean(uns))
            rec = {
                "p90_blend": blend,
                "safety_margin": margin,
                "mean_cost": round(mc, 2),
                "mean_unserved_cost": round(mu, 2),
                "mean_overload_hours": round(mo, 3),
                "pct_vs_noshed": round(100.0 * (1.0 - mc / np.mean(noshed_costs)), 2),
            }
            sweep_results.append(rec)
            print(f"  blend={blend:.2f}, margin={margin:+.2f} -> mean_cost={mc:.2f} (ovl_hrs={mo:.2f}, -{rec['pct_vs_noshed']}% vs no-shed)")
            if mc < best_mean_cost:
                best_mean_cost = mc
                best_cfg = rec

    print(f"\nBEST Task C config: {best_cfg}")
    cfg["safety_margin"] = best_cfg["safety_margin"]
    cfg["p90_blend"] = best_cfg["p90_blend"]
    cfg["task_c_tuning"] = {
        "n_station_days": len(instances),
        "noshed_mean_cost": round(float(np.mean(noshed_costs)), 2),
        "greedy_mean_cost": round(float(np.mean(greedy_costs)), 2),
        "best": best_cfg,
        "sweep": sweep_results,
    }
    with open(models_dir / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    return cfg["task_c_tuning"]


if __name__ == "__main__":
    tune_task_c_margin()
