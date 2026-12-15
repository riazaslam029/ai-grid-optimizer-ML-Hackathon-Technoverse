"""Automated QA tests for AIC354 FEEDER-24 covering cleaning, build_feature_row, splits, reliability, and apps."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.project_utils import (
    ALL_FEATURES,
    NUM_FEATURES,
    TEST_END,
    TEST_START,
    TRAIN_END,
    VAL_END,
    VAL_START,
    build_feature_row,
    build_feature_table,
    load_and_clean_raw,
    select_best_f1_threshold,
    split_chronological,
    validate_app_inputs,
)


def test_data_loading_and_counts():
    cleaned = load_and_clean_raw(ROOT / "data")
    assert len(cleaned["labels"]) == 76572
    assert int(cleaned["labels"]["trip"].sum()) == 4057
    assert len(cleaned["feeders"]) == 40
    assert cleaned["meter"]["ts_pkt"].min() == pd.Timestamp("2025-03-01 00:00:00")


def test_leakage_control_complaints_and_first_7_days():
    assert "complaints_24h" not in ALL_FEATURES
    assert "complaints_snap" in ALL_FEATURES
    cleaned = load_and_clean_raw(ROOT / "data")
    lbl = cleaned["labels"]
    assert "complaints_24h" not in lbl.columns
    assert "complaints_snap" in lbl.columns
    assert int(lbl[lbl["date"] < "2025-03-08"]["is_incomplete_window"].min()) == 1


def test_build_feature_row_matches_feature_table():
    cleaned = load_and_clean_raw(ROOT / "data")
    df_table = build_feature_table(cleaned, drop_first_7_days=True)
    sample = df_table[df_table["date"] == "2026-05-15"].iloc[0]
    row_df = build_feature_row(str(sample["feeder_id"]), str(sample["date"]), int(sample["block"]), cleaned)
    assert list(row_df.columns) == ALL_FEATURES
    assert abs(float(row_df["lf_7d_mean"].iloc[0]) - float(sample["lf_7d_mean"])) < 1e-6
    assert abs(float(row_df["blk_temp_mean"].iloc[0]) - float(sample["blk_temp_mean"])) < 1e-6
    assert int(row_df["complaints_snap"].iloc[0]) == int(sample["complaints_snap"])


def test_chronological_split_boundaries():
    dates = pd.DataFrame({
        "date": ["2025-03-08", TRAIN_END, VAL_START, VAL_END, TEST_START, TEST_END],
        "trip": [0, 1, 0, 1, 0, 1],
    })
    tr, va, te = split_chronological(dates)
    assert tr["date"].max() <= TRAIN_END
    assert va["date"].min() >= VAL_START and va["date"].max() <= VAL_END
    assert te["date"].min() >= TEST_START and te["date"].max() <= TEST_END


def test_isolation_forest_score_direction():
    rng = np.random.default_rng(42)
    X_in = rng.normal(0.0, 1.0, size=(200, 5))
    X_out = rng.normal(8.0, 1.0, size=(20, 5))
    iso = IsolationForest(contamination=0.05, random_state=42).fit(X_in)
    assert float(iso.decision_function(X_in).mean()) > float(iso.decision_function(X_out).mean())


def test_threshold_selection_and_input_validation():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    thr, best_f1 = select_best_f1_threshold(y_true, y_prob)
    assert 0.3 < thr <= 0.7 and best_f1 == 1.0
    assert validate_app_inputs(32.0, 50.0, 0.6, 3) == []
    assert len(validate_app_inputs(80.0, 120.0, -0.5, -1)) == 4


def test_aic354_streamlit_app_pages():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    for p in ["2. Compare Models", "3. Explain (SHAP - Part C1)", "4. Reliability (Part C2)", "5. Reused Control-Room (Secondary, Non-Graded)"]:
        at.sidebar.radio[0].set_value(p).run()
        assert not at.exception, f"Streamlit exception on {p}: {at.exception}"
