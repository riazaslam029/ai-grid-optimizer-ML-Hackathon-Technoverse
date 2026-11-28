"""Root CLI inference entry point for FEEDER-24.

Supports: python predict.py --input data/test --output outputs/submissions
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "feeder24"))

from clean import load_and_clean
from run import load_artifacts, predict_all, write_html_report


def main() -> None:
    parser = argparse.ArgumentParser(description="FEEDER-24 End-to-End Prediction Pipeline")
    parser.add_argument("--input", "--data_dir", dest="input_dir", type=str, required=True, help="Input folder in layout of data/test")
    parser.add_argument("--output", "--out_dir", dest="output_dir", type=str, default="outputs/submissions", help="Output directory for CSVs and report")
    parser.add_argument("--models_dir", type=str, default=str(ROOT_DIR / "feeder24" / "models"), help="Directory containing trained models")
    args = parser.parse_args()

    t0 = time.perf_counter()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    models_dir = Path(args.models_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        artifacts = load_artifacts(models_dir)
        ds = load_and_clean(input_dir, mode="test")
        df_a, df_b, df_c, meta = predict_all(ds, artifacts)
    except Exception as exc:
        print(f"[ERROR] Pipeline failed: {exc}", file=sys.stderr)
        sys.exit(1)

    sub_a = df_a[["row_id", "trip_prob", "trip_flag"]].sort_values("row_id").reset_index(drop=True)
    sub_b = df_b[["row_id", "pred_demand_mw"]].rename(columns={"pred_demand_mw": "demand_mw"}).sort_values("row_id").reset_index(drop=True)
    sub_c = df_c[["row_id", "shed"]].sort_values("row_id").reset_index(drop=True)

    assert not sub_a.isna().any().any() and not sub_b.isna().any().any() and not sub_c.isna().any().any()
    assert ((sub_a["trip_prob"] >= 0.0) & (sub_a["trip_prob"] <= 1.0)).all()
    assert sub_a["trip_flag"].isin([0, 1]).all()
    assert (sub_b["demand_mw"] >= 0.0).all()
    assert sub_c["shed"].isin([0, 1]).all()

    sub_a.to_csv(output_dir / "submission_a.csv", index=False)
    sub_b.to_csv(output_dir / "submission_b.csv", index=False)
    sub_c.to_csv(output_dir / "submission_c.csv", index=False)
    write_html_report(output_dir / "report.html", ds, meta, artifacts["config"])

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"FEEDER-24 predict.py complete in {elapsed}s (model+opt={meta['inference_time_sec']}s)")
    print(f"  Outputs saved to: {output_dir.resolve()}")
    print(f"  Task A: {len(sub_a)} rows | flagged={meta['flagged_trips']} | mean_prob={meta['mean_trip_prob']}")
    print(f"  Task B: {len(sub_b)} rows | mean_demand={sub_b['demand_mw'].mean():.3f} MW")
    print(f"  Task C: {len(sub_c)} rows | shed_hours={meta['total_shed_hours']} | expected_cost={meta['expected_plan_cost']:,.1f} (-{meta['cost_reduction_pct']}% vs no-shed)")


if __name__ == "__main__":
    main()
