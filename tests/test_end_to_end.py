"""Comprehensive automated QA suite for FEEDER-24 covering data, features, models, optimizer, CLI, and Streamlit MVP."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "feeder24"))

from clean import load_and_clean
from features import build_task_a_dataset, build_task_b_dataset
from run import load_artifacts, predict_all


def test_clean_train_utc_pkt_units_and_censoring():
    tr = load_and_clean(ROOT / "data/train", mode="train", root_dir=ROOT / "data")
    assert tr.stats["duplicates_removed"] == 2273
    assert tr.stats["unit_conversions"] == 7
    assert tr.meter["ts_pkt"].min() == pd.Timestamp("2025-03-01 00:00:00")
    unc = tr.meter[tr.meter["is_uncensored"]].merge(tr.feeders[["feeder_id", "capacity_mw"]], on="feeder_id")
    lf = unc["load_mw"] / unc["capacity_mw"]
    assert lf.max() < 2.0 and lf.min() > 0.0


def test_clean_test_window_separation_and_schema():
    te = load_and_clean(ROOT / "data/test", mode="test", root_dir=ROOT / "data")
    assert te.meter["window_id"].nunique() == 15
    assert te.stats["duplicates_removed"] == 495
    # Verify each window has strictly 7 days (168h) per feeder
    cnts = te.meter.groupby(["window_id", "feeder_id"]).size()
    assert (cnts == 168).all()


def test_features_and_missing_value_robustness():
    te = load_and_clean(ROOT / "data/test", mode="test", root_dir=ROOT / "data")
    df_b, feat_b = build_task_b_dataset(te, mode="test")
    assert len(df_b) == 14400
    assert all(c in df_b.columns for c in feat_b)
    # Fallback filled lags must have zero NaNs
    for c in ["lf_7d_hr_mean_filled", "lf_d1_filled", "lf_d7_filled"]:
        assert not df_b[c].isna().any()


def test_models_load_and_predictions_valid():
    artifacts = load_artifacts(ROOT / "feeder24/models")
    te = load_and_clean(ROOT / "data/test", mode="test", root_dir=ROOT / "data")
    df_a, df_b, df_c, meta = predict_all(te, artifacts)

    assert len(df_a) == 2400
    assert len(df_b) == 14400
    assert len(df_c) == 14400
    assert ((df_a["trip_prob"] >= 0.0) & (df_a["trip_prob"] <= 1.0)).all()
    assert df_a["trip_flag"].isin([0, 1]).all()
    assert np.isfinite(df_b["pred_demand_mw"]).all() and (df_b["pred_demand_mw"] >= 0.0).all()
    assert df_c["shed"].isin([0, 1]).all()
    # Critical feeders must never be intentionally shed
    crit_fids = set(te.feeders.loc[te.feeders["critical"] == 1, "feeder_id"])
    assert df_c.loc[df_c["feeder_id"].isin(crit_fids), "shed"].sum() == 0


def test_predict_cli_and_submission_schemas():
    out_dir = ROOT / "outputs/submissions"
    subprocess.run(
        [sys.executable, str(ROOT / "predict.py"), "--input", str(ROOT / "data/test"), "--output", str(out_dir)],
        check=True,
    )
    sa = pd.read_csv(out_dir / "submission_a.csv")
    sb = pd.read_csv(out_dir / "submission_b.csv")
    sc = pd.read_csv(out_dir / "submission_c.csv")

    samp_a = pd.read_csv(ROOT / "data/test/sample_submission_a.csv")
    samp_b = pd.read_csv(ROOT / "data/test/sample_submission_b.csv")
    samp_c = pd.read_csv(ROOT / "data/test/sample_submission_c.csv")

    assert list(sa.columns) == list(samp_a.columns) and (sa["row_id"].values == samp_a["row_id"].values).all()
    assert list(sb.columns) == list(samp_b.columns) and (sb["row_id"].values == samp_b["row_id"].values).all()
    assert list(sc.columns) == list(samp_c.columns) and (sc["row_id"].values == samp_c["row_id"].values).all()


def test_streamlit_dashboard_pages_integration():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "feeder24/app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    # Switch through key pages to verify zero runtime exceptions
    for page_label in ["B. Trip Risk", "C. Demand Forecast", "D. Shedding Plan", "E. Model Performance", "F. Data Upload & Processing", "G. Downloads"]:
        at.sidebar.radio[0].set_value(page_label).run()
        assert not at.exception, f"Exception on page {page_label}: {at.exception}"
