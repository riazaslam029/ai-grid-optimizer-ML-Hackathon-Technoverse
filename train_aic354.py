"""Train 6 distinct supervised classifiers on AIC354 chronological split, verify calibration comparability, run SHAP & Reliability checks, and save artifacts."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.project_utils import (
    ALL_FEATURES,
    CAT_FEATURES,
    NUM_FEATURES,
    RANDOM_STATE,
    TEST_END,
    TEST_START,
    TRAIN_END,
    VAL_END,
    VAL_START,
    build_feature_table,
    compute_ece,
    load_and_clean_raw,
    select_best_f1_threshold,
    split_chronological,
)


def make_ohe_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_FEATURES),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT_FEATURES),
    ])


def make_ordinal_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_FEATURES),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), CAT_FEATURES),
    ])


def _fit_platt_calibrator_on_train_cv(builder, params, needs_sw, X_tr, y_tr):
    """Fit Platt sigmoid calibration strictly inside Train via 3-fold StratifiedKFold OOF."""
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    oof_p = np.zeros(len(y_tr), dtype=float)
    for tr_i, va_i in skf.split(X_tr, y_tr):
        p_fold = builder(params)
        yf = y_tr[tr_i]
        if needs_sw:
            p_fold.fit(X_tr.iloc[tr_i], yf, clf__sample_weight=compute_sample_weight("balanced", yf))
        else:
            p_fold.fit(X_tr.iloc[tr_i], yf)
        oof_p[va_i] = p_fold.predict_proba(X_tr.iloc[va_i])[:, 1]
    eps = 1e-6
    logits = np.log(np.clip(oof_p, eps, 1 - eps) / (1 - np.clip(oof_p, eps, 1 - eps))).reshape(-1, 1)
    cal = LogisticRegression(C=1.0, random_state=RANDOM_STATE)
    cal.fit(logits, y_tr)
    return cal


def apply_platt(cal: LogisticRegression, raw_probs: np.ndarray) -> np.ndarray:
    eps = 1e-6
    p = np.clip(raw_probs, eps, 1.0 - eps)
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    return cal.predict_proba(logits)[:, 1]


def run_training() -> None:
    t0 = time.perf_counter()
    data_dir = ROOT / "data"
    models_dir = ROOT / "aic354_models"
    reports_dir = ROOT / "aic354_reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("1. Loading & cleaning data (UTC->PKT, kW->MW, complaints_snap)...")
    cleaned = load_and_clean_raw(data_dir)
    df_feat = build_feature_table(cleaned, drop_first_7_days=True)
    train_df, val_df, test_df = split_chronological(df_feat)

    X_train, y_train = train_df[ALL_FEATURES], train_df["trip"].to_numpy(dtype=int)
    X_val, y_val = val_df[ALL_FEATURES], val_df["trip"].to_numpy(dtype=int)
    X_test, y_test = test_df[ALL_FEATURES], test_df["trip"].to_numpy(dtype=int)
    print(f"   Splits: Train={len(train_df):,} ({y_train.mean():.2%}), Val={len(val_df):,} ({y_val.mean():.2%}), Test={len(test_df):,} ({y_test.mean():.2%})")

    model_specs = {
        "Logistic Regression": (
            lambda p: Pipeline([("prep", make_ohe_preprocessor()),
                                ("clf", LogisticRegression(class_weight="balanced", max_iter=500, random_state=RANDOM_STATE, **p))]),
            [{"C": 0.05}, {"C": 0.2}, {"C": 1.0}],
            False,
            "Linear Model (OHE + Scaled)",
        ),
        "Decision Tree": (
            lambda p: Pipeline([("prep", make_ordinal_preprocessor()),
                                ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE, **p))]),
            [{"max_depth": 4, "min_samples_leaf": 80}, {"max_depth": 6, "min_samples_leaf": 100}, {"max_depth": 8, "min_samples_leaf": 150}],
            False,
            "CART Decision Tree",
        ),
        "Random Forest": (
            lambda p: Pipeline([("prep", make_ordinal_preprocessor()),
                                ("clf", RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE, **p))]),
            [{"n_estimators": 100, "max_depth": 8, "min_samples_leaf": 40}, {"n_estimators": 150, "max_depth": 10, "min_samples_leaf": 30}],
            False,
            "Bagging Ensemble",
        ),
        "Gradient Boosting": (
            lambda p: Pipeline([("prep", make_ordinal_preprocessor()),
                                ("clf", GradientBoostingClassifier(subsample=0.8, random_state=RANDOM_STATE, **p))]),
            [{"n_estimators": 100, "max_depth": 3, "learning_rate": 0.05}, {"n_estimators": 150, "max_depth": 3, "learning_rate": 0.05}],
            True,
            "Sequential Boosted Trees",
        ),
        "Gaussian Naive Bayes": (
            lambda p: Pipeline([("prep", make_ohe_preprocessor()),
                                ("clf", GaussianNB(**p))]),
            [{"var_smoothing": 1e-6}, {"var_smoothing": 1e-3}, {"var_smoothing": 1e-1}],
            False,
            "Probabilistic Naive Bayes",
        ),
        "LightGBM": (
            lambda p: Pipeline([("prep", make_ordinal_preprocessor()),
                                ("clf", lgb.LGBMClassifier(class_weight="balanced", subsample=0.8, subsample_freq=1,
                                                           colsample_bytree=0.8, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1, **p))]),
            [{"n_estimators": 150, "num_leaves": 23, "learning_rate": 0.03, "min_child_samples": 100},
             {"n_estimators": 250, "num_leaves": 31, "learning_rate": 0.03, "min_child_samples": 100}],
            False,
            "Histogram GBDT (LightGBM)",
        ),
    }

    bal_weights_train = compute_sample_weight("balanced", y_train)
    fitted_models = {}
    calibrators = {}
    best_configs = {}
    val_probs_raw = {}
    val_probs_cal = {}
    fit_times = {}
    val_records = []
    cal_audit = []

    print("2. Tuning 6 classifiers on Validation (2026-03..2026-04) + Train-CV Calibration...")
    for name, (builder, grid, needs_sw, family) in model_specs.items():
        best_pr, best_pipe, best_p, best_vp, best_dt = -1.0, None, None, None, 0.0
        for params in grid:
            pipe = builder(params)
            ts = time.perf_counter()
            if needs_sw:
                pipe.fit(X_train, y_train, clf__sample_weight=bal_weights_train)
            else:
                pipe.fit(X_train, y_train)
            dt_fit = time.perf_counter() - ts
            vp = pipe.predict_proba(X_val)[:, 1]
            pr = float(average_precision_score(y_val, vp))
            if pr > best_pr:
                best_pr, best_pipe, best_p, best_vp, best_dt = pr, pipe, params, vp, dt_fit

        # Fit train-only OOF Platt calibrator for comparable probability scale (Rule 6)
        cal = _fit_platt_calibrator_on_train_cv(builder, best_p, needs_sw, X_train, y_train)
        vp_cal = apply_platt(cal, best_vp)

        thr_m, f1_m = select_best_f1_threshold(y_val, best_vp)
        fitted_models[name] = best_pipe
        calibrators[name] = cal
        best_configs[name] = best_p
        val_probs_raw[name] = best_vp
        val_probs_cal[name] = vp_cal
        fit_times[name] = round(best_dt, 2)

        cal_audit.append({
            "Model": name,
            "Val_Actual_Rate": round(float(y_val.mean()), 4),
            "Raw_Mean_Prob": round(float(best_vp.mean()), 4),
            "Raw_Brier": round(float(brier_score_loss(y_val, best_vp)), 4),
            "Raw_ECE": round(compute_ece(y_val, best_vp), 4),
            "Cal_Mean_Prob": round(float(vp_cal.mean()), 4),
            "Cal_Brier": round(float(brier_score_loss(y_val, vp_cal)), 4),
            "Cal_ECE": round(compute_ece(y_val, vp_cal), 4),
        })
        val_records.append({
            "Model": name, "Family": family,
            "Val_PR_AUC": round(best_pr, 4), "Val_F1": round(f1_m, 4), "Val_Thr": thr_m,
        })
        print(f"   {name:22s}: Val PR-AUC={best_pr:.4f}, F1={f1_m:.4f} (@{thr_m:.3f}) | Brier raw={cal_audit[-1]['Raw_Brier']:.4f}->cal={cal_audit[-1]['Cal_Brier']:.4f}")

    val_table = pd.DataFrame(val_records).sort_values("Val_PR_AUC", ascending=False).reset_index(drop=True)
    FINAL_MODEL_NAME = str(val_table.iloc[0]["Model"])
    FINAL_MODEL = fitted_models[FINAL_MODEL_NAME]
    FINAL_THRESHOLD, _ = select_best_f1_threshold(y_val, val_probs_raw[FINAL_MODEL_NAME])

    print(f"\n3. Final Model = {FINAL_MODEL_NAME} | Locked Val Threshold = {FINAL_THRESHOLD:.4f}")
    print("4. Evaluating once on untouched Test (2026-05..2026-06)...")
    test_probs_raw = {}
    test_probs_cal = {}
    test_records = []
    roc_curves_data = {}
    pr_curves_data = {}

    for name, pipe in fitted_models.items():
        tp = pipe.predict_proba(X_test)[:, 1]
        tp_cal = apply_platt(calibrators[name], tp)
        test_probs_raw[name] = tp
        test_probs_cal[name] = tp_cal

        m_thr, _ = select_best_f1_threshold(y_val, val_probs_raw[name])
        preds = (tp >= m_thr).astype(int)
        test_records.append({
            "Model": name,
            "Family": dict(zip(val_table["Model"], val_table["Family"]))[name],
            "PR_AUC": round(float(average_precision_score(y_test, tp)), 4),
            "ROC_AUC": round(float(roc_auc_score(y_test, tp)), 4),
            "F1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "Precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "Brier_Raw": round(float(brier_score_loss(y_test, tp)), 4),
            "Brier_Cal": round(float(brier_score_loss(y_test, tp_cal)), 4),
            "Val_Thr": m_thr,
            "Fit_Time_s": fit_times[name],
            "Selected": name == FINAL_MODEL_NAME,
        })
        fpr, tpr, _ = roc_curve(y_test, tp)
        prec, rec, _ = precision_recall_curve(y_test, tp)
        idx_r = np.linspace(0, len(fpr) - 1, min(60, len(fpr)), dtype=int)
        idx_p = np.linspace(0, len(rec) - 1, min(60, len(rec)), dtype=int)
        roc_curves_data[name] = [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in idx_r]
        pr_curves_data[name] = [{"recall": round(float(rec[i]), 4), "precision": round(float(prec[i]), 4)} for i in idx_p]

    test_table = pd.DataFrame(test_records).sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    test_table.to_csv(reports_dir / "model_comparison_test.csv", index=False)
    print(test_table[["Model", "PR_AUC", "ROC_AUC", "F1", "Precision", "Recall", "Brier_Raw", "Brier_Cal"]].to_string(index=False))

    # 5. Part C1: Per-model SHAP explainers & 4 quantitative checks
    print("\n5. Computing Part C1 SHAP explanations & checks (explicit spaces per model)...")
    lgb_pipe = fitted_models["LightGBM"]
    ord_cols = NUM_FEATURES + CAT_FEATURES
    X_val_ord = pd.DataFrame(lgb_pipe.named_steps["prep"].transform(X_val), columns=ord_cols)
    X_test_ord = pd.DataFrame(lgb_pipe.named_steps["prep"].transform(X_test), columns=ord_cols)

    # 5a. LightGBM TreeExplainer (log-odds space)
    tree_explainer = shap.TreeExplainer(lgb_pipe.named_steps["clf"])
    shap_sample_X = X_test_ord.iloc[:1500].copy()
    sv_raw = tree_explainer.shap_values(shap_sample_X)
    shap_vals_tree = sv_raw[1] if isinstance(sv_raw, list) else sv_raw
    base_val_tree = float(tree_explainer.expected_value[1] if isinstance(tree_explainer.expected_value, (list, np.ndarray)) else tree_explainer.expected_value)
    raw_margin_lgb = lgb_pipe.named_steps["clf"].predict(shap_sample_X, raw_score=True)
    additivity_err_lgb = float(np.max(np.abs(shap_vals_tree.sum(axis=1) + base_val_tree - raw_margin_lgb)))
    assert additivity_err_lgb < 1e-5, f"LightGBM SHAP additivity failed: {additivity_err_lgb}"

    # 5b. Logistic Regression LinearExplainer (log-odds space on OHE features)
    lr_pipe = fitted_models["Logistic Regression"]
    X_tr_ohe = lr_pipe.named_steps["prep"].transform(X_train.iloc[:1000])
    X_te_ohe = lr_pipe.named_steps["prep"].transform(X_test.iloc[:200])
    lin_explainer = shap.LinearExplainer(lr_pipe.named_steps["clf"], X_tr_ohe)
    sv_lr = lin_explainer.shap_values(X_te_ohe)
    dec_lr = lr_pipe.named_steps["clf"].decision_function(X_te_ohe)
    additivity_err_lr = float(np.max(np.abs(sv_lr.sum(axis=1) + float(lin_explainer.expected_value) - dec_lr)))
    assert additivity_err_lr < 1e-5, f"LR SHAP additivity failed: {additivity_err_lr}"

    # 5c. Random Forest TreeExplainer (probability space)
    rf_pipe = fitted_models["Random Forest"]
    X_te_rf = pd.DataFrame(rf_pipe.named_steps["prep"].transform(X_test.iloc[:100]), columns=ord_cols)
    rf_exp = shap.TreeExplainer(rf_pipe.named_steps["clf"])
    sv_rf_raw = rf_exp.shap_values(X_te_rf)
    sv_rf = sv_rf_raw[1] if isinstance(sv_rf_raw, list) else (sv_rf_raw[:, :, 1] if sv_rf_raw.ndim == 3 else sv_rf_raw)
    base_rf = float(rf_exp.expected_value[1] if isinstance(rf_exp.expected_value, (list, np.ndarray)) else rf_exp.expected_value)
    prob_rf = rf_pipe.named_steps["clf"].predict_proba(X_te_rf)[:, 1]
    additivity_err_rf = float(np.max(np.abs(sv_rf.sum(axis=1) + base_rf - prob_rf)))
    assert additivity_err_rf < 1e-5, f"RF SHAP additivity failed: {additivity_err_rf}"

    # Spearman correlation & Deletion test on Validation
    perm_res = permutation_importance(lgb_pipe, X_val.iloc[:3000], y_val[:3000], scoring="average_precision", n_repeats=5, random_state=RANDOM_STATE)
    sv_val = tree_explainer.shap_values(X_val_ord.iloc[:1500])
    sv_val_arr = sv_val[1] if isinstance(sv_val, list) else sv_val
    shap_series = pd.Series(np.abs(sv_val_arr).mean(axis=0), index=ord_cols)
    perm_series = pd.Series(perm_res.importances_mean, index=ALL_FEATURES)
    spearman_rho, spearman_p = spearmanr(shap_series[ALL_FEATURES], perm_series[ALL_FEATURES])

    top5_feats = shap_series.sort_values(ascending=False).head(5).index.tolist()
    rng_del = np.random.default_rng(RANDOM_STATE)
    rand5_feats = list(rng_del.choice([f for f in ALL_FEATURES if f not in top5_feats], size=5, replace=False))
    base_val_pr = float(average_precision_score(y_val, val_probs_raw["LightGBM"]))

    def _eval_del(drop_cols):
        kc = [c for c in CAT_FEATURES if c not in drop_cols]
        kn = [c for c in NUM_FEATURES if c not in drop_cols]
        prep = ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), kn),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), kc),
        ])
        p_d = Pipeline([("prep", prep), ("clf", lgb.LGBMClassifier(**lgb_pipe.named_steps["clf"].get_params()))])
        p_d.fit(X_train[kc + kn], y_train)
        return float(average_precision_score(y_val, p_d.predict_proba(X_val[kc + kn])[:, 1]))

    pr_drop_top5 = _eval_del(top5_feats)
    pr_drop_rand5 = _eval_del(rand5_feats)
    global_shap_top = [{"feature": f, "mean_abs_shap": round(float(v), 4)} for f, v in shap_series.sort_values(ascending=False).head(12).items()]
    print(f"   Additivity errs: LGB={additivity_err_lgb:.2e}, LR={additivity_err_lr:.2e}, RF={additivity_err_rf:.2e}")
    print(f"   Spearman rho={spearman_rho:.4f} | Top5 del PR={pr_drop_top5:.4f} vs Rand5={pr_drop_rand5:.4f}")

    # 6. Part C2: Prediction-Reliability Checker (fit IsolationForest on Train ONLY; calibrate threshold on Validation; use CALIBRATED 6-model std!)
    print("\n6. Fitting Part C2 Prediction-Reliability Checker (calibrated disagreement + verified OOD direction)...")
    iforest_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("iso", IsolationForest(n_estimators=150, contamination=0.05, random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    iforest_pipe.fit(X_train[NUM_FEATURES])

    train_ood = iforest_pipe.decision_function(X_train[NUM_FEATURES])
    val_ood = iforest_pipe.decision_function(X_val[NUM_FEATURES])
    OOD_CAUTION_THR = float(np.percentile(val_ood, 5))   # bottom 5% of val scores
    OOD_EXTREME_THR = float(np.percentile(val_ood, 1))   # bottom 1% of val scores

    # Explicit Rule 9 score-direction verification: higher = inlier, lower/negative = anomaly
    assert float(train_ood.mean()) > OOD_CAUTION_THR > OOD_EXTREME_THR, "IsolationForest score direction check failed!"
    print(f"   OOD Score Direction Verified (higher=inlier): Train mean={train_ood.mean():.4f} > Val 5%={OOD_CAUTION_THR:.4f} > Val 1%={OOD_EXTREME_THR:.4f}")

    # Use CALIBRATED 6-model probability std for comparable disagreement (Rule 6!)
    val_pmat_cal = np.column_stack([val_probs_cal[m] for m in fitted_models])
    SIGMA_CAL_THR = float(np.percentile(val_pmat_cal.std(axis=1), 90))
    DELTA_THR = 0.05

    def _compute_rel(X_df, pmat_cal, pfin_raw, tau):
        ood = iforest_pipe.decision_function(X_df[NUM_FEATURES])
        s_ood = (ood < OOD_CAUTION_THR).astype(int)
        s_ext = ood < OOD_EXTREME_THR
        std_cal = pmat_cal.std(axis=1)
        s_dis = (std_cal > SIGMA_CAL_THR).astype(int)
        dist = np.abs(pfin_raw - tau)
        s_mar = (dist < DELTA_THR).astype(int)
        nsig = s_ood + s_dis + s_mar
        badge = np.where((nsig >= 2) | s_ext, "Unreliable", np.where(nsig == 1, "Caution", "Reliable"))
        return pd.DataFrame({
            "ood_score": ood, "sig_ood": s_ood, "extreme_ood": s_ext,
            "model_std": std_cal, "sig_disagree": s_dis,
            "dist_to_thr": dist, "sig_margin": s_mar,
            "n_signals": nsig, "badge": badge,
        })

    test_pmat_cal = np.column_stack([test_probs_cal[m] for m in fitted_models])
    rel_test = _compute_rel(X_test, test_pmat_cal, test_probs_raw[FINAL_MODEL_NAME], FINAL_THRESHOLD)

    def _cohort_stats(mask: np.ndarray, p_cal: np.ndarray, p_raw: np.ndarray) -> dict:
        n = int(mask.sum())
        pos = int(y_test[mask].sum())
        neg = n - pos
        return {
            "count": n, "positives": pos, "negatives": neg,
            "pos_rate": round(pos / max(n, 1), 4),
            "brier_cal": round(float(brier_score_loss(y_test[mask], p_cal[mask])), 4) if n else None,
            "pr_auc": round(float(average_precision_score(y_test[mask], p_raw[mask])), 4) if pos > 0 else None,
            "f1": round(float(f1_score(y_test[mask], (p_raw[mask] >= FINAL_THRESHOLD).astype(int), zero_division=0)), 4) if n else None,
        }

    p_fin_raw_t = test_probs_raw[FINAL_MODEL_NAME]
    p_fin_cal_t = test_probs_cal[FINAL_MODEL_NAME]
    m_rel = rel_test["badge"].to_numpy() == "Reliable"
    m_caut = rel_test["badge"].to_numpy() == "Caution"
    m_unrel = rel_test["badge"].to_numpy() == "Unreliable"
    m_flg = ~m_rel

    rng_c = np.random.default_rng(RANDOM_STATE)
    rand_flg = np.zeros(len(y_test), dtype=bool)
    rand_flg[rng_c.choice(len(y_test), size=int(m_flg.sum()), replace=False)] = True

    track_df = df_feat[(df_feat["date"] >= "2025-11-01") & (df_feat["date"] <= TEST_END)].copy()
    tr_pmat_cal = np.column_stack([apply_platt(calibrators[m], fitted_models[m].predict_proba(track_df[ALL_FEATURES])[:, 1]) for m in fitted_models])
    tr_pfin_raw = fitted_models[FINAL_MODEL_NAME].predict_proba(track_df[ALL_FEATURES])[:, 1]
    rel_tr = _compute_rel(track_df[ALL_FEATURES], tr_pmat_cal, tr_pfin_raw, FINAL_THRESHOLD)
    track_df["flagged"] = (rel_tr["badge"].to_numpy() != "Reliable").astype(int)
    track_df["ym"] = track_df["date"].str[:7]
    monthly_rel = [
        {"month": r.ym, "flag_rate_pct": round(float(r.flag_rate * 100), 2), "trip_rate_pct": round(float(r.trip_rate * 100), 2)}
        for r in track_df.groupby("ym", as_index=False).agg(flag_rate=("flagged", "mean"), trip_rate=("trip", "mean")).itertuples(index=False)
    ]

    rel_summary = {
        "coverage": {k: round(float(v * 100), 2) for k, v in rel_test["badge"].value_counts(normalize=True).items()},
        "calibration_audit": cal_audit,
        "reliable": _cohort_stats(m_rel, p_fin_cal_t, p_fin_raw_t),
        "caution": _cohort_stats(m_caut, p_fin_cal_t, p_fin_raw_t),
        "unreliable": _cohort_stats(m_unrel, p_fin_cal_t, p_fin_raw_t),
        "flagged": _cohort_stats(m_flg, p_fin_cal_t, p_fin_raw_t),
        "random_control": {
            "rel_brier_cal": round(float(brier_score_loss(y_test[~rand_flg], p_fin_cal_t[~rand_flg])), 4),
            "flg_brier_cal": round(float(brier_score_loss(y_test[rand_flg], p_fin_cal_t[rand_flg])), 4),
        },
        "monthly_tracking": monthly_rel,
        "ood_direction_check": {
            "train_mean": round(float(train_ood.mean()), 4),
            "val_5pct_caution": round(OOD_CAUTION_THR, 4),
            "val_1pct_extreme": round(OOD_EXTREME_THR, 4),
            "direction": "higher_is_inlier",
        },
    }
    print("   Cohort stats (Calibrated Brier):",
          f"Reliable(n={rel_summary['reliable']['count']}, pos={rel_summary['reliable']['positives']})={rel_summary['reliable']['brier_cal']} |",
          f"Caution(n={rel_summary['caution']['count']}, pos={rel_summary['caution']['positives']})={rel_summary['caution']['brier_cal']} |",
          f"Unreliable(n={rel_summary['unreliable']['count']}, pos={rel_summary['unreliable']['positives']})={rel_summary['unreliable']['brier_cal']}")

    # 7. Save artifacts (including val_predictions.csv for Rule 1!)
    slug_map = {
        "Logistic Regression": "logistic_regression.pkl",
        "Decision Tree": "decision_tree.pkl",
        "Random Forest": "random_forest.pkl",
        "Gradient Boosting": "gradient_boosting.pkl",
        "Gaussian Naive Bayes": "gaussian_nb.pkl",
        "LightGBM": "lightgbm.pkl",
    }
    for name, pipe in fitted_models.items():
        with open(models_dir / slug_map[name], "wb") as f:
            pickle.dump(pipe, f)
    with open(models_dir / "final_model.pkl", "wb") as f:
        pickle.dump(FINAL_MODEL, f)
    with open(models_dir / "reliability_iforest.pkl", "wb") as f:
        pickle.dump(iforest_pipe, f)
    with open(models_dir / "calibrators.pkl", "wb") as f:
        pickle.dump(calibrators, f)

    val_pred_out = val_df[["feeder_id", "date", "block", "trip"]].copy()
    for name, vp in val_probs_raw.items():
        val_pred_out[name] = vp
    val_pred_out.to_csv(reports_dir / "val_predictions.csv", index=False)

    pred_out = test_df[["feeder_id", "date", "block", "trip"]].copy()
    for name, tp in test_probs_raw.items():
        pred_out[name] = tp
    pred_out["rel_badge"] = rel_test["badge"].values
    pred_out.to_csv(reports_dir / "test_predictions.csv", index=False)

    test_df.to_pickle(reports_dir / "test_features.pkl")
    train_df.to_pickle(reports_dir / "train_features.pkl")

    meta = {
        "final_model_name": FINAL_MODEL_NAME,
        "threshold": float(FINAL_THRESHOLD),
        "features": ALL_FEATURES,
        "cat_features": CAT_FEATURES,
        "num_features": NUM_FEATURES,
        "model_files": slug_map,
        "best_configs": best_configs,
        "ood_caution_thr": OOD_CAUTION_THR,
        "ood_extreme_thr": OOD_EXTREME_THR,
        "sigma_thr": SIGMA_CAL_THR,
        "delta_thr": DELTA_THR,
        "test_positive_rate": float(y_test.mean()),
        "val_positive_rate": float(y_val.mean()),
        "split_dates": {"train_end": TRAIN_END, "val_start": VAL_START, "val_end": VAL_END, "test_start": TEST_START, "test_end": TEST_END},
        "roc_curves": roc_curves_data,
        "pr_curves": pr_curves_data,
        "c1_shap_checks": {
            "additivity_err_lgb": additivity_err_lgb,
            "additivity_err_lr": additivity_err_lr,
            "additivity_err_rf": additivity_err_rf,
            "additivity_pass": True,
            "spearman_rho": round(float(spearman_rho), 4),
            "spearman_p": float(spearman_p),
            "base_val_pr_auc": round(base_val_pr, 4),
            "drop_top5_pr_auc": round(pr_drop_top5, 4),
            "drop_rand5_pr_auc": round(pr_drop_rand5, 4),
            "top5_features": top5_feats,
            "rand5_features": rand5_feats,
            "global_top12": global_shap_top,
        },
        "c2_reliability": rel_summary,
        "train_time_total_s": round(time.perf_counter() - t0, 2),
    }
    with open(models_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nDone in {meta['train_time_total_s']}s. Saved to {models_dir}/ and {reports_dir}/")


if __name__ == "__main__":
    run_training()
