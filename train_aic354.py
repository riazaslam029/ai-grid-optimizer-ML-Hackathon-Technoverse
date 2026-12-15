"""Train 6 distinct supervised classifiers on AIC354 chronological split, run SHAP & Reliability checks, and save artifacts."""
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
    best_configs = {}
    val_probs = {}
    fit_times = {}
    val_records = []

    print("2. Tuning 6 classifiers on Validation (2026-03..2026-04)...")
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
        thr_m, f1_m = select_best_f1_threshold(y_val, best_vp)
        fitted_models[name] = best_pipe
        best_configs[name] = best_p
        val_probs[name] = best_vp
        fit_times[name] = round(best_dt, 2)
        val_records.append({
            "Model": name, "Family": family,
            "Val_PR_AUC": round(best_pr, 4), "Val_F1": round(f1_m, 4), "Val_Thr": thr_m,
        })
        print(f"   {name:22s}: Val PR-AUC={best_pr:.4f}, Val F1={f1_m:.4f} (@{thr_m:.3f}), fit={best_dt:.2f}s")

    val_table = pd.DataFrame(val_records).sort_values("Val_PR_AUC", ascending=False).reset_index(drop=True)
    FINAL_MODEL_NAME = str(val_table.iloc[0]["Model"])
    FINAL_MODEL = fitted_models[FINAL_MODEL_NAME]
    FINAL_THRESHOLD, _ = select_best_f1_threshold(y_val, val_probs[FINAL_MODEL_NAME])

    print(f"\n3. Final Model = {FINAL_MODEL_NAME} | Locked Val Threshold = {FINAL_THRESHOLD:.4f}")
    print("4. Evaluating once on untouched Test (2026-05..2026-06)...")
    test_probs = {}
    test_records = []
    roc_curves_data = {}
    pr_curves_data = {}

    for name, pipe in fitted_models.items():
        tp = pipe.predict_proba(X_test)[:, 1]
        test_probs[name] = tp
        m_thr, _ = select_best_f1_threshold(y_val, val_probs[name])
        preds = (tp >= m_thr).astype(int)
        test_records.append({
            "Model": name,
            "Family": dict(zip(val_table["Model"], val_table["Family"]))[name],
            "PR_AUC": round(float(average_precision_score(y_test, tp)), 4),
            "ROC_AUC": round(float(roc_auc_score(y_test, tp)), 4),
            "F1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "Precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "Brier": round(float(brier_score_loss(y_test, tp)), 4),
            "Val_Thr": m_thr,
            "Fit_Time_s": fit_times[name],
            "Selected": name == FINAL_MODEL_NAME,
        })
        fpr, tpr, _ = roc_curve(y_test, tp)
        prec, rec, _ = precision_recall_curve(y_test, tp)
        # Downsample curves to ~60 points for lightweight JSON transport
        idx_r = np.linspace(0, len(fpr) - 1, min(60, len(fpr)), dtype=int)
        idx_p = np.linspace(0, len(rec) - 1, min(60, len(rec)), dtype=int)
        roc_curves_data[name] = [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in idx_r]
        pr_curves_data[name] = [{"recall": round(float(rec[i]), 4), "precision": round(float(prec[i]), 4)} for i in idx_p]

    test_table = pd.DataFrame(test_records).sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    test_table.to_csv(reports_dir / "model_comparison_test.csv", index=False)
    print(test_table[["Model", "PR_AUC", "ROC_AUC", "F1", "Precision", "Recall", "Brier"]].to_string(index=False))

    # 5. Part C1: SHAP Explanations + 4 quantitative checks
    print("\n5. Computing Part C1 SHAP explanations & 4 quantitative checks...")
    lgb_pipe = fitted_models["LightGBM"]
    ord_cols = NUM_FEATURES + CAT_FEATURES
    X_val_ord = pd.DataFrame(lgb_pipe.named_steps["prep"].transform(X_val), columns=ord_cols)
    X_test_ord = pd.DataFrame(lgb_pipe.named_steps["prep"].transform(X_test), columns=ord_cols)

    tree_explainer = shap.TreeExplainer(lgb_pipe.named_steps["clf"])
    shap_sample_X = X_test_ord.iloc[:1500].copy()
    sv_raw = tree_explainer.shap_values(shap_sample_X)
    shap_vals_tree = sv_raw[1] if isinstance(sv_raw, list) else sv_raw
    base_val_tree = float(tree_explainer.expected_value[1] if isinstance(tree_explainer.expected_value, (list, np.ndarray)) else tree_explainer.expected_value)

    raw_margin = lgb_pipe.named_steps["clf"].predict(shap_sample_X, raw_score=True)
    additivity_err = float(np.max(np.abs(shap_vals_tree.sum(axis=1) + base_val_tree - raw_margin)))

    perm_res = permutation_importance(lgb_pipe, X_val.iloc[:3000], y_val[:3000], scoring="average_precision", n_repeats=5, random_state=RANDOM_STATE)
    sv_val = tree_explainer.shap_values(X_val_ord.iloc[:1500])
    sv_val_arr = sv_val[1] if isinstance(sv_val, list) else sv_val
    shap_series = pd.Series(np.abs(sv_val_arr).mean(axis=0), index=ord_cols)
    perm_series = pd.Series(perm_res.importances_mean, index=ALL_FEATURES)
    spearman_rho, spearman_p = spearmanr(shap_series[ALL_FEATURES], perm_series[ALL_FEATURES])

    # Deletion check
    top5_feats = shap_series.sort_values(ascending=False).head(5).index.tolist()
    rng_del = np.random.default_rng(RANDOM_STATE)
    rand5_feats = list(rng_del.choice([f for f in ALL_FEATURES if f not in top5_feats], size=5, replace=False))
    base_val_pr = float(average_precision_score(y_val, val_probs["LightGBM"]))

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

    # Also verify LinearExplainer on Logistic Regression
    lr_pipe = fitted_models["Logistic Regression"]
    X_train_ohe = lr_pipe.named_steps["prep"].transform(X_train.iloc[:1000])
    lin_explainer = shap.LinearExplainer(lr_pipe.named_steps["clf"], X_train_ohe)
    sv_lr = lin_explainer.shap_values(lr_pipe.named_steps["prep"].transform(X_test.iloc[:200]))

    global_shap_top = [
        {"feature": f, "mean_abs_shap": round(float(v), 4)}
        for f, v in shap_series.sort_values(ascending=False).head(12).items()
    ]
    print(f"   Additivity err={additivity_err:.2e} | Spearman rho={spearman_rho:.4f} | Top5 del PR={pr_drop_top5:.4f} vs Rand5={pr_drop_rand5:.4f}")

    # 6. Part C2: Prediction-Reliability Checker
    print("\n6. Fitting Part C2 Prediction-Reliability Checker...")
    iforest_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("iso", IsolationForest(n_estimators=150, contamination=0.05, random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    iforest_pipe.fit(X_train[NUM_FEATURES])
    val_ood = iforest_pipe.decision_function(X_val[NUM_FEATURES])
    OOD_CAUTION_THR = float(np.percentile(val_ood, 5))
    OOD_EXTREME_THR = float(np.percentile(val_ood, 1))
    val_pmat = np.column_stack([val_probs[m] for m in fitted_models])
    SIGMA_THR = float(np.percentile(val_pmat.std(axis=1), 90))
    DELTA_THR = 0.05

    def _compute_rel(X_df, pmat, pfin, tau):
        ood = iforest_pipe.decision_function(X_df[NUM_FEATURES])
        s_ood = (ood < OOD_CAUTION_THR).astype(int)
        s_ext = ood < OOD_EXTREME_THR
        std = pmat.std(axis=1)
        s_dis = (std > SIGMA_THR).astype(int)
        dist = np.abs(pfin - tau)
        s_mar = (dist < DELTA_THR).astype(int)
        nsig = s_ood + s_dis + s_mar
        badge = np.where((nsig >= 2) | s_ext, "Unreliable", np.where(nsig == 1, "Caution", "Reliable"))
        return pd.DataFrame({"ood_score": ood, "sig_ood": s_ood, "extreme_ood": s_ext, "model_std": std, "sig_disagree": s_dis, "dist_to_thr": dist, "sig_margin": s_mar, "n_signals": nsig, "badge": badge})

    test_pmat = np.column_stack([test_probs[m] for m in fitted_models])
    rel_test = _compute_rel(X_test, test_pmat, test_probs[FINAL_MODEL_NAME], FINAL_THRESHOLD)
    is_rel = rel_test["badge"].to_numpy() == "Reliable"
    is_flg = ~is_rel
    p_fin_test = test_probs[FINAL_MODEL_NAME]
    pred_fin_test = (p_fin_test >= FINAL_THRESHOLD).astype(int)

    rng_c = np.random.default_rng(RANDOM_STATE)
    rand_flg = np.zeros(len(y_test), dtype=bool)
    rand_flg[rng_c.choice(len(y_test), size=int(is_flg.sum()), replace=False)] = True

    # Monthly tracking Nov 2025 – Jun 2026
    track_df = df_feat[(df_feat["date"] >= "2025-11-01") & (df_feat["date"] <= TEST_END)].copy()
    tr_pmat = np.column_stack([fitted_models[m].predict_proba(track_df[ALL_FEATURES])[:, 1] for m in fitted_models])
    rel_tr = _compute_rel(track_df[ALL_FEATURES], tr_pmat, fitted_models[FINAL_MODEL_NAME].predict_proba(track_df[ALL_FEATURES])[:, 1], FINAL_THRESHOLD)
    track_df["flagged"] = (rel_tr["badge"].to_numpy() != "Reliable").astype(int)
    track_df["ym"] = track_df["date"].str[:7]
    monthly_rel = [
        {"month": r.ym, "flag_rate_pct": round(float(r.flag_rate * 100), 2), "trip_rate_pct": round(float(r.trip_rate * 100), 2)}
        for r in track_df.groupby("ym", as_index=False).agg(flag_rate=("flagged", "mean"), trip_rate=("trip", "mean")).itertuples(index=False)
    ]

    rel_summary = {
        "coverage": {k: round(float(v * 100), 2) for k, v in rel_test["badge"].value_counts(normalize=True).items()},
        "reliable": {
            "count": int(is_rel.sum()),
            "brier": round(float(brier_score_loss(y_test[is_rel], p_fin_test[is_rel])), 4),
            "pr_auc": round(float(average_precision_score(y_test[is_rel], p_fin_test[is_rel])), 4),
            "f1": round(float(f1_score(y_test[is_rel], pred_fin_test[is_rel], zero_division=0)), 4),
        },
        "flagged": {
            "count": int(is_flg.sum()),
            "brier": round(float(brier_score_loss(y_test[is_flg], p_fin_test[is_flg])), 4),
            "pr_auc": round(float(average_precision_score(y_test[is_flg], p_fin_test[is_flg])), 4),
            "f1": round(float(f1_score(y_test[is_flg], pred_fin_test[is_flg], zero_division=0)), 4),
        },
        "random_control": {
            "rel_brier": round(float(brier_score_loss(y_test[~rand_flg], p_fin_test[~rand_flg])), 4),
            "flg_brier": round(float(brier_score_loss(y_test[rand_flg], p_fin_test[rand_flg])), 4),
        },
        "monthly_tracking": monthly_rel,
    }
    print("   Reliability summary:", rel_summary["coverage"], "| Rel Brier:", rel_summary["reliable"]["brier"], "vs Flag Brier:", rel_summary["flagged"]["brier"])

    # 7. Save artifacts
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

    pred_out = test_df[["feeder_id", "date", "block", "trip"]].copy()
    for name, tp in test_probs.items():
        pred_out[name] = tp
    pred_out["rel_badge"] = rel_test["badge"].values
    pred_out.to_csv(reports_dir / "test_predictions.csv", index=False)

    # Save cleaned test feature rows for instant interactive preset lookup in API
    test_df.to_parquet(reports_dir / "test_features.parquet", index=False) if False else test_df.to_pickle(reports_dir / "test_features.pkl")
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
        "sigma_thr": SIGMA_THR,
        "delta_thr": DELTA_THR,
        "test_positive_rate": float(y_test.mean()),
        "split_dates": {"train_end": TRAIN_END, "val_start": VAL_START, "val_end": VAL_END, "test_start": TEST_START, "test_end": TEST_END},
        "roc_curves": roc_curves_data,
        "pr_curves": pr_curves_data,
        "c1_shap_checks": {
            "additivity_err": additivity_err,
            "additivity_pass": additivity_err < 1e-5,
            "spearman_rho": round(float(spearman_rho), 4),
            "spearman_p": float(spearman_p),
            "base_val_pr_auc": round(base_val_pr, 4),
            "drop_top5_pr_auc": round(pr_drop_top5, 4),
            "drop_rand5_pr_auc": round(pr_drop_rand5, 4),
            "top5_features": top5_feats,
            "rand5_features": rand5_feats,
            "global_top12": global_shap_top,
            "linear_explainer_shape": list(sv_lr.shape),
        },
        "c2_reliability": rel_summary,
        "train_time_total_s": round(time.perf_counter() - t0, 2),
    }
    with open(models_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nDone in {meta['train_time_total_s']}s. Saved to {models_dir}/ and {reports_dir}/")


if __name__ == "__main__":
    run_training()
