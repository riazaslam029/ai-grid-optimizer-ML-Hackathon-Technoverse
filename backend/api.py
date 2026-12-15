"""FastAPI backend serving real AIC354 FEEDER-24 models, SHAP explanations, and Reliability checks."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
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
    validate_app_inputs,
)

MODELS_DIR = ROOT / "aic354_models"
REPORTS_DIR = ROOT / "aic354_reports"

app = FastAPI(title="FEEDER-24 AIC354 ML Backend", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATE: Dict[str, Any] = {}


@app.on_event("startup")
def load_artifacts_on_startup() -> None:
    meta_path = MODELS_DIR / "metadata.json"
    if not meta_path.exists():
        raise RuntimeError(f"Missing {meta_path}. Run train_aic354.py first.")
    with open(meta_path) as f:
        meta = json.load(f)

    models = {}
    for name, fname in meta["model_files"].items():
        with open(MODELS_DIR / fname, "rb") as f:
            models[name] = pickle.load(f)

    with open(MODELS_DIR / "reliability_iforest.pkl", "rb") as f:
        iforest = pickle.load(f)

    test_preds = pd.read_csv(REPORTS_DIR / "test_predictions.csv")
    cmp_df = pd.read_csv(REPORTS_DIR / "model_comparison_test.csv")
    test_df = pd.read_pickle(REPORTS_DIR / "test_features.pkl")
    train_df = pd.read_pickle(REPORTS_DIR / "train_features.pkl")

    # Build explainers for tree models and Logistic Regression
    tree_explainer_lgb = shap.TreeExplainer(models["LightGBM"].named_steps["clf"])
    lr_pipe = models["Logistic Regression"]
    X_tr_ohe_bg = lr_pipe.named_steps["prep"].transform(train_df[ALL_FEATURES].iloc[:1000])
    lin_explainer = shap.LinearExplainer(lr_pipe.named_steps["clf"], X_tr_ohe_bg)

    # Identify 3 real test-set presets
    peak_row = test_df.sort_values(["blk_temp_mean", "lf_7d_mean"], ascending=False).iloc[0]
    comp_row = test_df.sort_values(["complaints_snap", "trips_7d_count"], ascending=False).iloc[0]
    calm_row = test_df.sort_values(["blk_temp_mean", "complaints_snap"], ascending=True).iloc[0]

    presets = {
        "summer_peak": {
            "feeder_id": str(peak_row["feeder_id"]),
            "date": str(peak_row["date"]),
            "block": int(peak_row["block"]),
        },
        "high_complaints": {
            "feeder_id": str(comp_row["feeder_id"]),
            "date": str(comp_row["date"]),
            "block": int(comp_row["block"]),
        },
        "cool_baseline": {
            "feeder_id": str(calm_row["feeder_id"]),
            "date": str(calm_row["date"]),
            "block": int(calm_row["block"]),
        },
    }

    # Reused secondary hackathon control-room sample (non-graded)
    reused = {"available": False, "rows": []}
    sub_b_p = ROOT / "submissions" / "submission_b.csv"
    sub_c_p = ROOT / "submissions" / "submission_c.csv"
    tb_rows_p = ROOT / "data" / "test" / "task_b_rows.csv"
    if sub_b_p.exists() and sub_c_p.exists() and tb_rows_p.exists():
        tb = pd.read_csv(tb_rows_p)
        sb = pd.read_csv(sub_b_p)
        sc = pd.read_csv(sub_c_p)
        merged_r = tb.merge(sb, on="row_id").merge(sc, on="row_id")
        w0_f01 = merged_r[(merged_r["window_id"] == 0) & (merged_r["feeder_id"] == "F01")].sort_values("hour")
        reused = {
            "available": True,
            "total_shed_hours": int(sc["shed"].sum()),
            "mean_demand_mw": round(float(sb["demand_mw"].mean()), 3),
            "sample_f01_w0": w0_f01[["hour", "demand_mw", "shed"]].to_dict(orient="records"),
        }

    STATE.update({
        "meta": meta,
        "models": models,
        "iforest": iforest,
        "test_preds": test_preds,
        "cmp_df": cmp_df,
        "test_df": test_df,
        "train_df": train_df,
        "tree_explainer_lgb": tree_explainer_lgb,
        "lin_explainer": lin_explainer,
        "presets": presets,
        "reused": reused,
        "custom_cache": {},
    })


class PredictRequest(BaseModel):
    model_name: str
    threshold: float
    feeder_id: str
    date: str
    block: int
    overrides: Optional[Dict[str, float]] = None
    custom_max_depth: Optional[int] = None
    custom_n_estimators: Optional[int] = None


@app.get("/api/meta")
def get_meta() -> Dict[str, Any]:
    meta = STATE["meta"]
    test_df = STATE["test_df"]
    feeders = sorted(test_df["feeder_id"].unique().tolist())
    dates = sorted(test_df["date"].unique().tolist())
    return {
        "final_model_name": meta["final_model_name"],
        "threshold": meta["threshold"],
        "test_positive_rate": meta["test_positive_rate"],
        "split_dates": meta["split_dates"],
        "best_configs": meta["best_configs"],
        "comparison": STATE["cmp_df"].to_dict(orient="records"),
        "roc_curves": meta["roc_curves"],
        "pr_curves": meta["pr_curves"],
        "c1_shap_checks": meta["c1_shap_checks"],
        "c2_reliability": meta["c2_reliability"],
        "feeders": feeders,
        "dates": dates,
        "presets": STATE["presets"],
        "reused_control_room": STATE["reused"],
    }


@app.get("/api/row")
def get_test_row(feeder_id: str, date: str, block: int) -> Dict[str, Any]:
    test_df = STATE["test_df"]
    sub = test_df[(test_df["feeder_id"] == feeder_id) & (test_df["date"] == date) & (test_df["block"] == block)]
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"No test row found for ({feeder_id}, {date}, block={block})")
    r = sub.iloc[0]
    return {
        "feeder_id": str(r["feeder_id"]),
        "grid_station": str(r["grid_station"]),
        "category": str(r["category"]),
        "capacity_mw": float(r["capacity_mw"]),
        "transformer_age_years": int(r["transformer_age_years"]),
        "date": str(r["date"]),
        "block": int(r["block"]),
        "actual_trip": int(r["trip"]),
        "editable": {
            "blk_temp_mean": round(float(r["blk_temp_mean"]), 2),
            "blk_humidity_mean": round(float(r["blk_humidity_mean"]), 2),
            "lf_7d_mean": round(float(0.4 if pd.isna(r["lf_7d_mean"]) else r["lf_7d_mean"]), 3),
            "complaints_snap": int(0 if pd.isna(r["complaints_snap"]) else r["complaints_snap"]),
            "trips_7d_count": int(0 if pd.isna(r["trips_7d_count"]) else r["trips_7d_count"]),
            "hours_since_last_trip": round(float(r["hours_since_last_trip"]), 1),
            "is_holiday": int(r["is_holiday"]),
            "ramadan": int(r["ramadan"]),
        },
    }


def _get_or_fit_custom_tree(model_name: str, max_depth: int, n_estimators: int) -> Pipeline:
    key = (model_name, max_depth, n_estimators)
    if key in STATE["custom_cache"]:
        return STATE["custom_cache"][key]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_FEATURES),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), CAT_FEATURES),
    ])
    if model_name == "Decision Tree":
        clf = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=80, class_weight="balanced", random_state=RANDOM_STATE)
    else:
        clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=30, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE)
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    tr = STATE["train_df"]
    pipe.fit(tr[ALL_FEATURES], tr["trip"].to_numpy(dtype=int))
    STATE["custom_cache"][key] = pipe
    return pipe


@app.post("/api/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    if req.model_name not in STATE["models"]:
        raise HTTPException(status_code=400, detail=f"Unknown model: {req.model_name}")
    if not (0.01 <= req.threshold <= 0.99):
        raise HTTPException(status_code=422, detail="Threshold must be between 0.01 and 0.99")

    test_df = STATE["test_df"]
    sub = test_df[(test_df["feeder_id"] == req.feeder_id) & (test_df["date"] == req.date) & (test_df["block"] == req.block)]
    if sub.empty:
        raise HTTPException(status_code=404, detail="Test row not found")

    row_df = sub.iloc[[0]].copy()
    ov = req.overrides or {}
    for k, v in ov.items():
        if k in row_df.columns:
            row_df[k] = v

    errs = validate_app_inputs(
        float(row_df["blk_temp_mean"].iloc[0]),
        float(row_df["blk_humidity_mean"].iloc[0]),
        float(0.4 if pd.isna(row_df["lf_7d_mean"].iloc[0]) else row_df["lf_7d_mean"].iloc[0]),
        int(0 if pd.isna(row_df["complaints_snap"].iloc[0]) else row_df["complaints_snap"].iloc[0]),
    )
    if errs:
        raise HTTPException(status_code=422, detail="; ".join(errs))

    active_pipe = STATE["models"][req.model_name]
    is_custom = False
    if req.model_name in ("Decision Tree", "Random Forest") and req.custom_max_depth is not None:
        n_est = req.custom_n_estimators or 100
        active_pipe = _get_or_fit_custom_tree(req.model_name, int(req.custom_max_depth), int(n_est))
        is_custom = True

    prob = float(active_pipe.predict_proba(row_df[ALL_FEATURES])[:, 1][0])
    flag = int(prob >= req.threshold)

    # Live Test Confusion Matrix + Metrics at selected threshold
    if is_custom:
        tp_all = active_pipe.predict_proba(test_df[ALL_FEATURES])[:, 1]
    else:
        tp_all = STATE["test_preds"][req.model_name].to_numpy()
    y_t = STATE["test_preds"]["trip"].to_numpy()
    pred_bin = (tp_all >= req.threshold).astype(int)
    cm = confusion_matrix(y_t, pred_bin).tolist()

    # Local SHAP explanation for selected row
    if req.model_name == "LightGBM":
        ord_cols = NUM_FEATURES + CAT_FEATURES
        x_ord = pd.DataFrame(active_pipe.named_steps["prep"].transform(row_df[ALL_FEATURES]), columns=ord_cols)
        sv_r = STATE["tree_explainer_lgb"].shap_values(x_ord)
        sv = (sv_r[1] if isinstance(sv_r, list) else sv_r)[0]
        base_val = float(STATE["tree_explainer_lgb"].expected_value[1] if isinstance(STATE["tree_explainer_lgb"].expected_value, (list, np.ndarray)) else STATE["tree_explainer_lgb"].expected_value)
        shap_list = [{"feature": col, "shap_value": round(float(val), 4), "raw_value": str(round(float(x_ord[col].iloc[0]), 3))} for col, val in zip(ord_cols, sv)]
        shap_method = "TreeExplainer (exact LightGBM log-odds)"
    elif req.model_name == "Logistic Regression":
        x_ohe = active_pipe.named_steps["prep"].transform(row_df[ALL_FEATURES])
        sv = STATE["lin_explainer"].shap_values(x_ohe)[0]
        names = list(active_pipe.named_steps["prep"].get_feature_names_out())
        base_val = float(STATE["lin_explainer"].expected_value)
        shap_list = [{"feature": n.replace("num__", "").replace("cat__", ""), "shap_value": round(float(v), 4), "raw_value": ""} for n, v in zip(names, sv)]
        shap_method = "LinearExplainer (Logistic Regression log-odds)"
    elif req.model_name in ("Decision Tree", "Random Forest"):
        ord_cols = NUM_FEATURES + CAT_FEATURES
        x_ord = pd.DataFrame(active_pipe.named_steps["prep"].transform(row_df[ALL_FEATURES]), columns=ord_cols)
        exp_t = shap.TreeExplainer(active_pipe.named_steps["clf"])
        sv_r = exp_t.shap_values(x_ord)
        # sklearn trees return (n, feats, 2) or list of 2
        if isinstance(sv_r, list):
            sv = sv_r[1][0]
            base_val = float(exp_t.expected_value[1])
        elif sv_r.ndim == 3:
            sv = sv_r[0, :, 1]
            base_val = float(exp_t.expected_value[1])
        else:
            sv = sv_r[0]
            base_val = float(exp_t.expected_value)
        shap_list = [{"feature": col, "shap_value": round(float(val), 4), "raw_value": str(round(float(x_ord[col].iloc[0]), 3))} for col, val in zip(ord_cols, sv)]
        shap_method = f"TreeExplainer ({req.model_name})"
    else:
        # Fallback to LightGBM TreeExplainer context if model lacks exact Tree/LinearExplainer
        ord_cols = NUM_FEATURES + CAT_FEATURES
        x_ord = pd.DataFrame(STATE["models"]["LightGBM"].named_steps["prep"].transform(row_df[ALL_FEATURES]), columns=ord_cols)
        sv_r = STATE["tree_explainer_lgb"].shap_values(x_ord)
        sv = (sv_r[1] if isinstance(sv_r, list) else sv_r)[0]
        base_val = float(STATE["tree_explainer_lgb"].expected_value[1] if isinstance(STATE["tree_explainer_lgb"].expected_value, (list, np.ndarray)) else STATE["tree_explainer_lgb"].expected_value)
        shap_list = [{"feature": col, "shap_value": round(float(val), 4), "raw_value": str(round(float(x_ord[col].iloc[0]), 3))} for col, val in zip(ord_cols, sv)]
        shap_method = f"Surrogate TreeExplainer (LightGBM reference)"

    shap_top = sorted(shap_list, key=lambda d: abs(d["shap_value"]), reverse=True)[:10]

    # Part C2: 3-signal Reliability Checker on this exact row
    meta = STATE["meta"]
    ood_score = float(STATE["iforest"].decision_function(row_df[NUM_FEATURES])[0])
    all_six_probs = {
        mname: round(float(mpipe.predict_proba(row_df[ALL_FEATURES])[:, 1][0]), 4)
        for mname, mpipe in STATE["models"].items()
    }
    p_std = float(np.std(list(all_six_probs.values())))
    dist_thr = abs(prob - req.threshold)

    sig_ood = int(ood_score < float(meta["ood_caution_thr"]))
    sig_ext = bool(ood_score < float(meta["ood_extreme_thr"]))
    sig_disagree = int(p_std > float(meta["sigma_thr"]))
    sig_margin = int(dist_thr < float(meta["delta_thr"]))
    n_sig = sig_ood + sig_disagree + sig_margin
    badge = "Unreliable" if (n_sig >= 2 or sig_ext) else ("Caution" if n_sig == 1 else "Reliable")

    return {
        "trip_prob": round(prob, 4),
        "trip_flag": flag,
        "actual_trip": int(row_df["trip"].iloc[0]),
        "threshold": req.threshold,
        "model_name": req.model_name,
        "test_metrics_at_thr": {
            "precision": round(float(precision_score(y_t, pred_bin, zero_division=0)), 4),
            "recall": round(float(recall_score(y_t, pred_bin, zero_division=0)), 4),
            "f1": round(float(f1_score(y_t, pred_bin, zero_division=0)), 4),
            "confusion_matrix": cm,
        },
        "shap": {
            "method": shap_method,
            "base_value": round(base_val, 4),
            "top_contributions": shap_top,
        },
        "reliability": {
            "badge": badge,
            "n_signals": n_sig,
            "ood_score": round(ood_score, 4),
            "ood_caution_thr": round(float(meta["ood_caution_thr"]), 4),
            "sig_ood": bool(sig_ood),
            "sig_extreme_ood": sig_ext,
            "model_std": round(p_std, 4),
            "sigma_thr": round(float(meta["sigma_thr"]), 4),
            "sig_disagree": bool(sig_disagree),
            "dist_to_thr": round(dist_thr, 4),
            "delta_thr": float(meta["delta_thr"]),
            "sig_margin": bool(sig_margin),
            "all_six_probs": all_six_probs,
        },
    }
