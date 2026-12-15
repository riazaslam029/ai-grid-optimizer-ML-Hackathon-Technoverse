"""AIC354 FEEDER-24 Multi-Page Streamlit App sharing src/project_utils.py with the notebook."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.project_utils import (
    ALL_FEATURES,
    CAT_FEATURES,
    NUM_FEATURES,
    RANDOM_STATE,
    build_feature_row,
    build_feature_table,
    load_and_clean_raw,
    split_chronological,
    validate_app_inputs,
)

st.set_page_config(page_title="FEEDER-24 | AIC354 Lab Project", page_icon="⚡", layout="wide")

MODELS_DIR = ROOT / "aic354_models"
REPORTS_DIR = ROOT / "aic354_reports"
DATA_DIR = ROOT / "data"


@st.cache_resource
def load_saved_bundle():
    meta_path = MODELS_DIR / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}. Run train_aic354.py or the notebook first.")
    with open(meta_path) as f:
        meta = json.load(f)

    models = {}
    for name, fname in meta["model_files"].items():
        with open(MODELS_DIR / fname, "rb") as f:
            models[name] = pickle.load(f)

    with open(MODELS_DIR / "reliability_iforest.pkl", "rb") as f:
        iforest = pickle.load(f)
    with open(MODELS_DIR / "calibrators.pkl", "rb") as f:
        calibrators = pickle.load(f)

    val_preds = pd.read_csv(REPORTS_DIR / "val_predictions.csv")
    test_preds = pd.read_csv(REPORTS_DIR / "test_predictions.csv")
    cmp_df = pd.read_csv(REPORTS_DIR / "model_comparison_test.csv")
    return meta, models, calibrators, iforest, val_preds, test_preds, cmp_df


@st.cache_data
def load_cleaned_and_splits():
    cleaned = load_and_clean_raw(DATA_DIR)
    df_feat = build_feature_table(cleaned, drop_first_7_days=True)
    train_df, val_df, test_df = split_chronological(df_feat)
    return cleaned, train_df, val_df, test_df


@st.cache_resource
def fit_custom_tree_model(model_kind: str, max_depth: int, n_estimators: int, _train_df: pd.DataFrame):
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_FEATURES),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), CAT_FEATURES),
    ])
    if model_kind == "Decision Tree":
        clf = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=80, class_weight="balanced", random_state=RANDOM_STATE)
    else:
        clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=30, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE)
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    pipe.fit(_train_df[ALL_FEATURES], _train_df["trip"].to_numpy(dtype=int))
    return pipe


def _apply_platt(cal, raw_prob: float) -> float:
    p = float(np.clip(raw_prob, 1e-6, 1.0 - 1e-6))
    return float(cal.predict_proba(np.array([[np.log(p / (1.0 - p))]]))[0, 1])


def main():
    try:
        meta, models, calibrators, iforest, val_preds, test_preds, cmp_df = load_saved_bundle()
        cleaned, train_df, val_df, test_df = load_cleaned_and_splits()
    except Exception as exc:
        st.error(f"Startup failed: {exc}")
        st.stop()

    st.title("⚡ FEEDER-24 — Unplanned Trip Risk & Reliability System")
    st.caption("AIC354 Machine Learning Fundamentals | Riaz Aslam (FA24-BSE-180) | COMSATS Lahore")

    page = st.sidebar.radio(
        "Navigation",
        [
            "1. Predict",
            "2. Compare Models",
            "3. Explain (SHAP - Part C1)",
            "4. Reliability (Part C2)",
            "5. Reused Control-Room (Secondary, Non-Graded)",
        ],
    )

    if page == "1. Predict":
        st.subheader("Interactive Trip Risk Prediction (Validation-Only Threshold Tuning)")
        c1, c2, c3 = st.columns(3)
        sel_feeder = c1.selectbox("Feeder ID", sorted(test_df["feeder_id"].unique()))
        avail_dates = sorted(test_df[test_df["feeder_id"] == sel_feeder]["date"].unique())
        sel_date = c2.selectbox("Target Date (May–Jun 2026)", avail_dates)
        sel_block = c3.selectbox("6-Hour Block", [0, 1, 2, 3], format_func=lambda b: f"Block {b} ({b*6:02d}:00–{(b+1)*6:02d}:00)")

        base_row = build_feature_row(sel_feeder, sel_date, sel_block, cleaned)

        st.markdown("**Editable Telemetry & Calendar Inputs (Hypothetical Scenario Overrides)**")
        i1, i2, i3, i4, i5, i6 = st.columns(6)
        orig_temp = float(round(base_row["blk_temp_mean"].iloc[0], 2))
        orig_hum = float(round(base_row["blk_humidity_mean"].iloc[0], 2))
        orig_lf = float(round(base_row["lf_7d_mean"].fillna(0.4).iloc[0], 3))
        orig_comp = int(base_row["complaints_snap"].fillna(0).iloc[0])
        orig_hol = int(base_row["is_holiday"].iloc[0])
        orig_ram = int(base_row["ramadan"].iloc[0])

        in_temp = i1.number_input("Block Mean Temp (°C)", value=orig_temp)
        in_hum = i2.number_input("Humidity (%)", value=orig_hum)
        in_lf = i3.number_input("7d Mean Load Factor", value=orig_lf)
        in_comp = i4.number_input("00:00 Complaints", value=orig_comp, step=1)
        in_hol = i5.selectbox("Public Holiday", [0, 1], index=orig_hol)
        in_ram = i6.selectbox("Ramadan", [0, 1], index=orig_ram)

        errs = validate_app_inputs(in_temp, in_hum, in_lf, in_comp)
        if errs:
            for e in errs:
                st.error(e)
            st.stop()

        is_hypothetical = (
            abs(in_temp - orig_temp) > 1e-6 or abs(in_hum - orig_hum) > 1e-6
            or abs(in_lf - orig_lf) > 1e-6 or in_comp != orig_comp
            or in_hol != orig_hol or in_ram != orig_ram
        )
        row_df = build_feature_row(
            sel_feeder, sel_date, sel_block, cleaned,
            overrides={"blk_temp_mean": in_temp, "blk_humidity_mean": in_hum, "lf_7d_mean": in_lf,
                       "complaints_snap": in_comp, "is_holiday": in_hol, "ramadan": in_ram},
        )

        s1, s2 = st.columns(2)
        sel_model_name = s1.selectbox("Classifier", list(models.keys()), index=list(models.keys()).index(meta["final_model_name"]))
        thr = s2.slider("Validation Threshold (τ)", 0.05, 0.85, float(meta["threshold"]), 0.01)

        active_pipe = models[sel_model_name]
        is_custom = False
        if sel_model_name in ("Decision Tree", "Random Forest"):
            with st.expander("Adjustable Tree Hyperparameters (Retrains on Train Split)", expanded=False):
                pc1, pc2 = st.columns(2)
                depth = pc1.slider("max_depth", 2, 14, int(meta["best_configs"][sel_model_name]["max_depth"]))
                n_est = pc2.slider("n_estimators (RF)", 50, 200, int(meta["best_configs"][sel_model_name].get("n_estimators", 100)), 25)
                if st.checkbox("Apply custom tree hyperparameters", value=False):
                    active_pipe = fit_custom_tree_model(sel_model_name, depth, n_est, train_df)
                    is_custom = True

        prob = float(active_pipe.predict_proba(row_df[ALL_FEATURES])[:, 1][0])
        flag = int(prob >= thr)

        g1, g2 = st.columns([1, 2])
        with g1:
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number", value=prob * 100, number={"suffix": "%"},
                title={"text": f"{'HYPOTHETICAL' if is_hypothetical else 'REAL ROW'} ({'TRIP=1' if flag else 'NO TRIP=0'})"},
                gauge={"axis": {"range": [0, 100]}, "threshold": {"line": {"color": "red", "width": 3}, "value": thr * 100}},
            ))
            fig_g.update_layout(height=280)
            st.plotly_chart(fig_g, width="stretch")
            if is_hypothetical:
                st.info("Hypothetical edited scenario: single-row prediction shown above without ground-truth label.")

        with g2:
            st.markdown(f"**Validation Set Threshold Preview (`Mar–Apr 2026`, N={len(val_preds):,}) for `{sel_model_name}` at `τ = {thr:.2f}`**")
            st.caption("Rule 1: Threshold exploration uses Validation predictions only; official Test metrics remain fixed on Page 2.")
            vp_all = active_pipe.predict_proba(val_df[ALL_FEATURES])[:, 1] if is_custom else val_preds[sel_model_name].to_numpy()
            y_v = val_preds["trip"].to_numpy()
            p_bin_v = (vp_all >= thr).astype(int)
            m1, m2, m3 = st.columns(3)
            m1.metric("Val Precision", f"{precision_score(y_v, p_bin_v, zero_division=0):.3f}")
            m2.metric("Val Recall", f"{recall_score(y_v, p_bin_v, zero_division=0):.3f}")
            m3.metric("Val F1", f"{f1_score(y_v, p_bin_v, zero_division=0):.3f}")
            cm_v = confusion_matrix(y_v, p_bin_v)
            fig_cm = px.imshow(cm_v, text_auto=True, x=["Pred 0", "Pred 1"], y=["True 0", "True 1"], color_continuous_scale="Blues", title="Validation Confusion Matrix")
            fig_cm.update_layout(height=250)
            st.plotly_chart(fig_cm, width="stretch")

    elif page == "2. Compare Models":
        st.subheader("Official Untouched Test Set Evaluation (May–Jun 2026 · Fixed Thresholds)")
        st.dataframe(cmp_df, width="stretch", hide_index=True)

        y_t = test_preds["trip"].to_numpy()
        tau = float(meta["threshold"])
        c1, c2 = st.columns(2)
        fig_roc, fig_pr, fig_cal = go.Figure(), go.Figure(), go.Figure()
        for mname in meta["model_files"].keys():
            p = test_preds[mname].to_numpy()
            fpr, tpr, _ = roc_curve(y_t, p)
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{mname} ({roc_auc_score(y_t, p):.3f})"))
            prec, rec, pr_thrs = precision_recall_curve(y_t, p)
            fig_pr.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"{mname} ({average_precision_score(y_t, p):.3f})"))
            if mname == meta["final_model_name"]:
                idx_t = int(np.argmin(np.abs(pr_thrs - tau)))
                fig_pr.add_trace(go.Scatter(x=[rec[idx_t]], y=[prec[idx_t]], mode="markers", marker=dict(size=12, color="red", symbol="x"), name=f"Locked Val τ={tau:.3f}"))
            pt, pp = calibration_curve(y_t, p, n_bins=10)
            fig_cal.add_trace(go.Scatter(x=pp, y=pt, mode="lines+markers", name=f"{mname} (Raw Brier={brier_score_loss(y_t, p):.3f})"))

        fig_roc.update_layout(title="Test ROC Overlay", xaxis_title="FPR", yaxis_title="TPR", height=360)
        fig_pr.add_hline(y=float(y_t.mean()), line_dash="dash", annotation_text=f"Random ({y_t.mean():.3f})")
        fig_pr.update_layout(title="Test Precision-Recall Overlay", xaxis_title="Recall", yaxis_title="Precision", height=360)
        fig_cal.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray"))
        fig_cal.update_layout(title="Test Raw Probability Calibration", xaxis_title="Mean Predicted Prob", yaxis_title="Empirical Rate", height=360)
        c1.plotly_chart(fig_roc, width="stretch")
        c2.plotly_chart(fig_pr, width="stretch")
        st.plotly_chart(fig_cal, width="stretch")

    elif page == "3. Explain (SHAP - Part C1)":
        st.subheader("Part C1: Quantitative SHAP Explanations (Classifier-Specific)")
        c1_chk = meta["c1_shap_checks"]
        k1, k2, k3 = st.columns(3)
        k1.metric("Additivity Errors (< 1e-5)", f"LGB {c1_chk['additivity_err_lgb']:.1e}")
        k2.metric("Spearman ρ (vs Val Perm)", f"{c1_chk['spearman_rho']:.4f}")
        k3.metric("Top-5 vs Rand-5 Deletion PR-AUC", f"{c1_chk['drop_top5_pr_auc']} vs {c1_chk['drop_rand5_pr_auc']}")

        top12_df = pd.DataFrame(c1_chk["global_top12"])
        fig_top = px.bar(top12_df.sort_values("mean_abs_shap"), x="mean_abs_shap", y="feature", orientation="h", title="Global Top-12 Mean |SHAP| (LightGBM log-odds)")
        st.plotly_chart(fig_top, width="stretch")

        st.markdown("**Local SHAP Explanation for Selected Test Row**")
        row_idx = st.slider("Select Test Row Index", 0, len(test_df) - 1, 0)
        sel_m = st.selectbox("Explainer Classifier", ["LightGBM", "Gradient Boosting", "Decision Tree", "Random Forest", "Logistic Regression"])
        row_x = test_df.iloc[[row_idx]]
        pipe = models[sel_m]
        if sel_m == "Logistic Regression":
            x_ohe = pipe.named_steps["prep"].transform(row_x[ALL_FEATURES])
            exp = shap.LinearExplainer(pipe.named_steps["clf"], pipe.named_steps["prep"].transform(train_df[ALL_FEATURES].iloc[:500]))
            sv = exp.shap_values(x_ohe)[0]
            names = [n.replace("num__", "").replace("cat__", "") for n in pipe.named_steps["prep"].get_feature_names_out()]
            space = "log-odds"
        else:
            ord_cols = NUM_FEATURES + CAT_FEATURES
            x_ord = pd.DataFrame(pipe.named_steps["prep"].transform(row_x[ALL_FEATURES]), columns=ord_cols)
            exp = shap.TreeExplainer(pipe.named_steps["clf"])
            sv_r = exp.shap_values(x_ord)
            sv = sv_r[1][0] if isinstance(sv_r, list) else (sv_r[0, :, 1] if getattr(sv_r, "ndim", 2) == 3 else sv_r[0])
            names = ord_cols
            space = "log-odds" if sel_m in ("LightGBM", "Gradient Boosting") else "probability"

        wf_df = pd.DataFrame({"feature": names, "shap_value": sv}).assign(a=lambda d: d["shap_value"].abs()).sort_values("a", ascending=False).head(10).sort_values("shap_value")
        fig_wf = px.bar(wf_df, x="shap_value", y="feature", orientation="h", color=wf_df["shap_value"] > 0, title=f"Top-10 Local SHAP ({sel_m}, {space} space)")
        st.plotly_chart(fig_wf, width="stretch")

    elif page == "4. Reliability (Part C2)":
        st.subheader("Part C2: Prediction-Reliability Checker (Calibrated Disagreement + Train-Only Isolation Forest)")
        c2 = meta["c2_reliability"]
        st.markdown("**1. Calibration Comparability Audit (Rule 6 — Platt-calibrated via Train CV before computing 6-model std)**")
        st.dataframe(pd.DataFrame(c2["calibration_audit"]), width="stretch", hide_index=True)

        st.markdown("**2. Untouched Test Cohort Breakdown & Limitations (Rule 10)**")
        cohort_df = pd.DataFrame([
            {"Cohort": "Reliable (0 signals)", **c2["reliable"]},
            {"Cohort": "Caution (1 signal)", **c2["caution"]},
            {"Cohort": "Unreliable (2-3 or extreme OOD)", **c2["unreliable"]},
            {"Cohort": "Combined Flagged (Caution+Unreliable)", **c2["flagged"]},
        ])
        st.dataframe(cohort_df, width="stretch", hide_index=True)
        st.caption(f"Random-Flag Control (Calibrated Brier): Rel={c2['random_control']['rel_brier_cal']} vs Flag={c2['random_control']['flg_brier_cal']} | IsolationForest Direction: {c2['ood_direction_check']}")

        mo_df = pd.DataFrame(c2["monthly_tracking"])
        fig_mo = go.Figure()
        fig_mo.add_trace(go.Scatter(x=mo_df["month"], y=mo_df["flag_rate_pct"], mode="lines+markers", name="Flagged Rate (%)"))
        fig_mo.add_trace(go.Scatter(x=mo_df["month"], y=mo_df["trip_rate_pct"], mode="lines+markers", name="Actual Trip Rate (%)"))
        fig_mo.update_layout(title="Monthly Reliability Flag Rate vs Summer Trip Surge (Nov 2025 – Jun 2026)", height=340)
        st.plotly_chart(fig_mo, width="stretch")

    else:
        st.subheader("Reused Hackathon Control-Room Modules (Secondary / Non-Graded)")
        st.warning("These Task B Demand Forecast and Task C CP-SAT Load-Shedding outputs are reused from the Technoverse 5.0 hackathon repo and are NOT graded for AIC354 Part A–C.")
        sub_b_p = ROOT / "submissions" / "submission_b.csv"
        sub_c_p = ROOT / "submissions" / "submission_c.csv"
        if sub_b_p.exists() and sub_c_p.exists():
            c1, c2 = st.columns(2)
            c1.dataframe(pd.read_csv(sub_b_p).head(24), width="stretch")
            c2.dataframe(pd.read_csv(sub_c_p).head(24), width="stretch")
        else:
            st.info("Hackathon secondary CSVs not found.")


if __name__ == "__main__":
    main()
