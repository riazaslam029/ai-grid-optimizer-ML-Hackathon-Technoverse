"""End-to-end CLI inference pipeline for FEEDER-24.

Loads pre-trained models from ./models/, validates and cleans any test-layout
folder, generates submission_a.csv, submission_b.csv, submission_c.csv, and
writes a self-contained report.html.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from clean import CleanedDataset, load_and_clean
from features import build_task_a_dataset, build_task_b_dataset
from optimizer import optimize_dataframe
from simulator import simulate_dataframe


def load_artifacts(models_dir: Path) -> Dict:
    """Load pickled models and configuration without retraining."""
    required = [
        "config.json",
        "task_b_point.pkl",
        "task_b_p90.pkl",
        "task_a_clf.pkl",
        "task_a_calibrator.pkl",
    ]
    for fname in required:
        if not (models_dir / fname).exists():
            raise FileNotFoundError(f"Missing model artifact: {models_dir / fname}")

    with open(models_dir / "config.json", "r") as f:
        config = json.load(f)
    with open(models_dir / "task_b_point.pkl", "rb") as f:
        model_b = pickle.load(f)
    with open(models_dir / "task_b_p90.pkl", "rb") as f:
        model_b_p90 = pickle.load(f)
    with open(models_dir / "task_a_clf.pkl", "rb") as f:
        model_a = pickle.load(f)
    with open(models_dir / "task_a_calibrator.pkl", "rb") as f:
        calibrator = pickle.load(f)

    return {
        "config": config,
        "model_b": model_b,
        "model_b_p90": model_b_p90,
        "model_a": model_a,
        "calibrator": calibrator,
    }


def _apply_categories(df: pd.DataFrame, cat_map: Dict[str, list]) -> pd.DataFrame:
    out = df.copy()
    for col, cats in cat_map.items():
        if col in out.columns:
            out[col] = pd.Categorical(out[col], categories=cats)
    return out


def predict_all(
    ds: CleanedDataset,
    artifacts: Dict,
    safety_margin: float | None = None,
    p90_blend: float | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """Run Task B, Task A, and Task C end-to-end on a CleanedDataset."""
    t_start = time.perf_counter()
    cfg = artifacts["config"]
    margin = float(cfg["safety_margin"]) if safety_margin is None else float(safety_margin)
    blend = float(cfg.get("p90_blend", 0.5)) if p90_blend is None else float(p90_blend)

    # Task B
    df_b, _ = build_task_b_dataset(ds, mode="test", add_weather_noise=False)
    X_b = _apply_categories(df_b[cfg["feat_b"]], cfg["cat_cols_b"])
    cap = df_b["capacity_mw"].to_numpy(dtype=np.float64)
    pred_b = np.clip(artifacts["model_b"].predict(X_b) * cap, 0.0, None)
    pred_b_p90 = np.maximum(pred_b, np.clip(artifacts["model_b_p90"].predict(X_b) * cap, 0.0, None))
    df_b["pred_demand_mw"] = np.round(pred_b, 4)
    df_b["pred_p90_mw"] = np.round(pred_b_p90, 4)

    # Task A
    df_a, _ = build_task_a_dataset(ds, df_b, mode="test", add_weather_noise=False)
    X_a = _apply_categories(df_a[cfg["feat_a"]], cfg["cat_cols_a"])
    raw_p = np.clip(artifacts["model_a"].predict_proba(X_a)[:, 1], 1e-6, 1.0 - 1e-6)
    logits = np.log(raw_p / (1.0 - raw_p)).reshape(-1, 1)
    cal_p = np.clip(artifacts["calibrator"].predict_proba(logits)[:, 1], 0.0, 1.0)
    df_a["trip_prob"] = np.round(cal_p, 6)
    df_a["trip_flag"] = (cal_p >= float(cfg["trip_threshold"])).astype(int)

    # Task C
    df_c = optimize_dataframe(
        df_b,
        ds.station_supply,
        ds.feeders,
        safety_margin=margin,
        p90_blend=blend,
    )

    # Evaluate expected replay cost vs no-shed baseline on point & P90 scenarios
    plan_cost_pt = 0.0
    noshed_cost_pt = 0.0
    plan_overloads = 0
    noshed_overloads = 0
    for wid, g_df in df_c.groupby("window_id"):
        sup_w = ds.station_supply[ds.station_supply["window_id"] == wid]
        tmp = g_df.copy()
        tmp["noshed"] = 0
        c_plan, by_st = simulate_dataframe(tmp, sup_w, ds.feeders, demand_col="pred_demand_mw", shed_col="shed")
        c_ns, by_st_ns = simulate_dataframe(tmp, sup_w, ds.feeders, demand_col="pred_demand_mw", shed_col="noshed")
        plan_cost_pt += c_plan
        noshed_cost_pt += c_ns
        plan_overloads += sum(r.overload_hours for r in by_st.values())
        noshed_overloads += sum(r.overload_hours for r in by_st_ns.values())

    # Format submissions strictly by row_id order
    sub_a = df_a[["row_id", "trip_prob", "trip_flag"]].sort_values("row_id").reset_index(drop=True)
    sub_b = df_b[["row_id", "pred_demand_mw"]].rename(columns={"pred_demand_mw": "demand_mw"}).sort_values("row_id").reset_index(drop=True)
    sub_c = df_c[["row_id", "shed"]].sort_values("row_id").reset_index(drop=True)

    meta = {
        "inference_time_sec": round(time.perf_counter() - t_start, 3),
        "n_windows": int(df_b["window_id"].nunique()),
        "n_rows_a": len(sub_a),
        "n_rows_b": len(sub_b),
        "n_rows_c": len(sub_c),
        "flagged_trips": int(sub_a["trip_flag"].sum()),
        "mean_trip_prob": round(float(sub_a["trip_prob"].mean()), 4),
        "total_shed_hours": int(sub_c["shed"].sum()),
        "expected_plan_cost": round(plan_cost_pt, 2),
        "expected_noshed_cost": round(noshed_cost_pt, 2),
        "cost_reduction_pct": round(100.0 * (1.0 - plan_cost_pt / max(noshed_cost_pt, 1e-6)), 2),
        "expected_plan_overloads": int(plan_overloads),
        "expected_noshed_overloads": int(noshed_overloads),
        "safety_margin": margin,
        "p90_blend": blend,
        "trip_threshold": float(cfg["trip_threshold"]),
    }
    return df_a, df_b, df_c, meta


def write_html_report(
    out_path: Path,
    ds: CleanedDataset,
    meta: Dict,
    cfg: Dict,
) -> None:
    warn_html = "".join(f"<li>{w}</li>" for w in ds.warnings) or "<li>No data quality issues detected.</li>"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>FEEDER-24 Control Room Inference Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background:#0f172a; color:#e2e8f0; margin:2rem; }}
  h1, h2 {{ color:#38bdf8; }}
  .grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap:1rem; margin:1.2rem 0; }}
  .card {{ background:#1e293b; padding:1rem; border-radius:10px; border:1px solid #334155; }}
  .val {{ font-size:1.6rem; font-weight:700; color:#f8fafc; }}
  .lbl {{ font-size:0.85rem; color:#94a3b8; }}
  ul {{ background:#1e293b; padding:1rem 2rem; border-radius:10px; border:1px solid #334155; }}
</style>
</head>
<body>
<h1>FEEDER-24 Inference Report</h1>
<p>Windows processed: <b>{meta['n_windows']}</b> | Inference time: <b>{meta['inference_time_sec']} s</b></p>
<div class="grid">
  <div class="card"><div class="lbl">Task A Flagged Trips (thr={meta['trip_threshold']:.3f})</div><div class="val">{meta['flagged_trips']} / {meta['n_rows_a']}</div></div>
  <div class="card"><div class="lbl">Mean Predicted Trip Prob</div><div class="val">{meta['mean_trip_prob']:.4f}</div></div>
  <div class="card"><div class="lbl">Task C Total Shed Feeder-Hours</div><div class="val">{meta['total_shed_hours']} / {meta['n_rows_c']}</div></div>
  <div class="card"><div class="lbl">Expected Cost vs No-Shed</div><div class="val">{meta['expected_plan_cost']:,.0f} vs {meta['expected_noshed_cost']:,.0f} (-{meta['cost_reduction_pct']}%)</div></div>
</div>
<h2>Data Quality Diagnostics</h2>
<ul>{warn_html}</ul>
<h2>Model Configuration</h2>
<ul>
  <li>Task B: Global LightGBM (point + P90 quantile), OOF weather-robust training</li>
  <li>Task A: Regularized LightGBM + Platt logit calibration, OOF AUC = {cfg.get('oof_task_a_auc', 0):.4f}, OOF F1 = {cfg.get('oof_task_a_f1', 0):.4f}</li>
  <li>Task C: OR-Tools CP-SAT MILP with exact Rule 3 pickup surge, safety_margin = {meta['safety_margin']:.3f}, p90_blend = {meta['p90_blend']:.2f}</li>
</ul>
</body>
</html>"""
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="FEEDER-24 inference CLI")
    parser.add_argument("--data_dir", type=str, required=True, help="Folder in layout of data/test")
    parser.add_argument("--out_dir", type=str, default="submissions", help="Output folder for CSVs & report.html")
    parser.add_argument("--models_dir", type=str, default=str(Path(__file__).resolve().parent / "models"))
    args = parser.parse_args()

    t_total = time.perf_counter()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    models_dir = Path(args.models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        artifacts = load_artifacts(models_dir)
        ds = load_and_clean(data_dir, mode="test")
        df_a, df_b, df_c, meta = predict_all(ds, artifacts)
    except Exception as exc:
        print(f"[ERROR] Inference failed: {exc}", file=sys.stderr)
        sys.exit(1)

    sub_a = df_a[["row_id", "trip_prob", "trip_flag"]].sort_values("row_id").reset_index(drop=True)
    sub_b = df_b[["row_id", "pred_demand_mw"]].rename(columns={"pred_demand_mw": "demand_mw"}).sort_values("row_id").reset_index(drop=True)
    sub_c = df_c[["row_id", "shed"]].sort_values("row_id").reset_index(drop=True)

    # Sanity assertions before writing
    assert not sub_a.isna().any().any(), "NaNs in submission_a"
    assert not sub_b.isna().any().any(), "NaNs in submission_b"
    assert not sub_c.isna().any().any(), "NaNs in submission_c"
    assert ((sub_a["trip_prob"] >= 0.0) & (sub_a["trip_prob"] <= 1.0)).all()
    assert sub_a["trip_flag"].isin([0, 1]).all()
    assert sub_c["shed"].isin([0, 1]).all()

    sub_a.to_csv(out_dir / "submission_a.csv", index=False)
    sub_b.to_csv(out_dir / "submission_b.csv", index=False)
    sub_c.to_csv(out_dir / "submission_c.csv", index=False)
    write_html_report(out_dir / "report.html", ds, meta, artifacts["config"])

    total_sec = round(time.perf_counter() - t_total, 2)
    print(f"FEEDER-24 inference complete in {total_sec}s (model+opt={meta['inference_time_sec']}s)")
    print(f"  Outputs written to: {out_dir.resolve()}")
    print(f"  Task A: {len(sub_a)} rows, flagged={meta['flagged_trips']}, mean_prob={meta['mean_trip_prob']}")
    print(f"  Task B: {len(sub_b)} rows, mean_demand={sub_b['demand_mw'].mean():.3f} MW")
    print(f"  Task C: {len(sub_c)} rows, shed_hours={meta['total_shed_hours']}, expected_cost={meta['expected_plan_cost']:,.1f} (-{meta['cost_reduction_pct']}% vs no-shed)")


if __name__ == "__main__":
    main()
