"""Time-based cross-validation, adversarial validation, and model training for FEEDER-24."""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    log_loss,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from clean import load_and_clean
from features import CAT_COLS_A, CAT_COLS_B, build_task_a_dataset, build_task_b_dataset


FOLDS = [
    ("2025-11-01", "2026-01-01"),  # Fold 0: Nov-Dec 2025
    ("2026-01-01", "2026-03-01"),  # Fold 1: Jan-Feb 2026
    ("2026-03-01", "2026-05-01"),  # Fold 2: Mar-Apr 2026
    ("2026-05-01", "2026-07-01"),  # Fold 3 (Holdout): May-Jun 2026
]


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _align_categories(df_train: pd.DataFrame, df_other: pd.DataFrame, cat_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_train = df_train.copy()
    df_other = df_other.copy()
    for c in cat_cols:
        cats = df_train[c].cat.categories
        df_other[c] = pd.Categorical(df_other[c], categories=cats)
    return df_train, df_other


def train_and_evaluate(data_root: Path = Path("data"), models_dir: Path = Path("feeder24/models")) -> Dict:
    t0 = time.perf_counter()
    models_dir.mkdir(parents=True, exist_ok=True)

    print("1. Loading and cleaning train & test datasets...")
    tr_clean = load_and_clean(data_root / "train", mode="train", root_dir=data_root)
    te_clean = load_and_clean(data_root / "test", mode="test", root_dir=data_root)
    print(f"   Train uncensored rows: {tr_clean.stats['uncensored_rows']:,}")

    print("2. Building Task B feature matrices (clean val + weather-noisy train)...")
    df_b_clean, feat_b = build_task_b_dataset(tr_clean, mode="train", add_weather_noise=False, seed=42)
    df_b_noisy, _ = build_task_b_dataset(tr_clean, mode="train", add_weather_noise=True, seed=101)
    # Keep rows that have at least 24h of history
    valid_b = df_b_clean["lf_7d_mean"].notna() & df_b_clean["lf_target"].notna()
    df_b_clean = df_b_clean[valid_b].reset_index(drop=True)
    df_b_noisy = df_b_noisy[valid_b].reset_index(drop=True)

    # 3. Time-based CV for Task B
    print("\n=== TASK B: DEMAND FORECAST CV ===")
    oof_b_mw = np.full(len(df_b_clean), np.nan)
    oof_b_p90_mw = np.full(len(df_b_clean), np.nan)
    best_iters_b: List[int] = []
    fold_metrics_b = []

    lgb_params_b = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.04,
        "num_leaves": 63,
        "min_child_samples": 60,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": -1,
        "random_state": 42,
        "verbose": -1,
    }
    lgb_params_p90 = {
        **lgb_params_b,
        "objective": "quantile",
        "alpha": 0.90,
        "metric": "quantile",
        "num_leaves": 47,
    }

    for fold_idx, (val_start, val_end) in enumerate(FOLDS):
        tr_mask = df_b_clean["date_str"] < val_start
        va_mask = (df_b_clean["date_str"] >= val_start) & (df_b_clean["date_str"] < val_end)

        # Train on weather-noisy features so model generalizes to forecast weather!
        X_tr = df_b_noisy.loc[tr_mask, feat_b]
        y_tr = df_b_noisy.loc[tr_mask, "lf_target"].to_numpy()
        X_va = df_b_clean.loc[va_mask, feat_b]
        X_va_noisy = df_b_noisy.loc[va_mask, feat_b]
        y_va_lf = df_b_clean.loc[va_mask, "lf_target"].to_numpy()
        y_va_mw = df_b_clean.loc[va_mask, "load_mw_nopickup"].to_numpy()
        cap_va = df_b_clean.loc[va_mask, "capacity_mw"].to_numpy()

        model_b = lgb.LGBMRegressor(**lgb_params_b, n_estimators=1500)
        model_b.fit(
            X_tr, y_tr,
            eval_set=[(X_va_noisy, y_va_lf)],
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        best_iters_b.append(model_b.best_iteration_)

        pred_lf_clean = model_b.predict(X_va)
        pred_lf_noisy = model_b.predict(X_va_noisy)
        pred_mw = np.clip(pred_lf_clean * cap_va, 0.0, None)
        pred_mw_noisy = np.clip(pred_lf_noisy * cap_va, 0.0, None)
        oof_b_mw[va_mask] = pred_mw

        # P90 Quantile model
        model_p90 = lgb.LGBMRegressor(**lgb_params_p90, n_estimators=model_b.best_iteration_)
        model_p90.fit(X_tr, y_tr)
        pred_p90 = np.maximum(pred_mw, np.clip(model_p90.predict(X_va) * cap_va, 0.0, None))
        oof_b_p90_mw[va_mask] = pred_p90

        naive_d7_mw = np.clip(df_b_clean.loc[va_mask, "lf_d7_filled"].to_numpy() * cap_va, 0.0, None)
        naive_7d_mw = np.clip(df_b_clean.loc[va_mask, "lf_7d_hr_mean_filled"].to_numpy() * cap_va, 0.0, None)

        rmse_val = _rmse(y_va_mw, pred_mw)
        rmse_noisy = _rmse(y_va_mw, pred_mw_noisy)
        r2_val = float(r2_score(y_va_mw, pred_mw))
        rmse_d7 = _rmse(y_va_mw, naive_d7_mw)
        rmse_7d = _rmse(y_va_mw, naive_7d_mw)
        cov_p90 = float(np.mean(y_va_mw <= pred_p90))

        fold_metrics_b.append({
            "fold": fold_idx,
            "period": f"{val_start}..{val_end}",
            "n_val": int(va_mask.sum()),
            "rmse_mw": rmse_val,
            "rmse_noisy_weather_mw": rmse_noisy,
            "r2": r2_val,
            "naive_d7_rmse": rmse_d7,
            "naive_7d_hr_rmse": rmse_7d,
            "p90_coverage": cov_p90,
            "best_iter": model_b.best_iteration_,
        })
        print(
            f"  Fold {fold_idx} ({val_start}..{val_end}): "
            f"RMSE={rmse_val:.4f} (noisy={rmse_noisy:.4f}) R2={r2_val:.4f} | "
            f"NaiveD7={rmse_d7:.4f}, Naive7dHr={rmse_7d:.4f} | P90cov={cov_p90:.3f} (iter={model_b.best_iteration_})"
        )

    # Fit final Task B models on ALL training data using median best iteration
    final_iter_b = int(np.median(best_iters_b))
    print(f"\n   Training final Task B models on all {len(df_b_noisy):,} rows (n_estimators={final_iter_b})...")
    final_b = lgb.LGBMRegressor(**lgb_params_b, n_estimators=final_iter_b)
    final_b.fit(df_b_noisy[feat_b], df_b_noisy["lf_target"].to_numpy())

    final_b_p90 = lgb.LGBMRegressor(**lgb_params_p90, n_estimators=final_iter_b)
    final_b_p90.fit(df_b_noisy[feat_b], df_b_noisy["lf_target"].to_numpy())

    # Build Task B predictions for ALL train hours (using OOF for CV folds, in-sample for early pre-Nov rows only for history)
    # Specifically, build Task B features for ALL rows (including censored hours) so Task A has pred_blk_demand everywhere!
    # Wait: build_task_b_dataset(mode='train') filters to is_uncensored; let's build a full hourly grid prediction cleanly
    df_b_all_train = _build_all_hours_task_b_for_task_a(tr_clean, final_b, feat_b, df_b_clean, oof_b_mw)

    # === TASK A: TRIP RISK ===
    print("\n=== TASK A: TRIP RISK CV & ADVERSARIAL CHECK ===")
    df_a_tr, feat_a = build_task_a_dataset(tr_clean, df_b_all_train, mode="train", add_weather_noise=False, seed=42)
    df_a_tr_noisy, _ = build_task_a_dataset(tr_clean, df_b_all_train, mode="train", add_weather_noise=True, seed=202)
    df_a_tr = df_a_tr[df_a_tr["lf_7d_mean"].notna()].reset_index(drop=True)
    df_a_tr_noisy = df_a_tr_noisy.loc[df_a_tr.index].reset_index(drop=True)

    # Also build test features for adversarial validation (features ONLY, no tuning!)
    df_b_te, _ = build_task_b_dataset(te_clean, mode="test", add_weather_noise=False)
    df_b_te_aligned = df_b_te.copy()
    for c in CAT_COLS_B:
        df_b_te_aligned[c] = pd.Categorical(df_b_te_aligned[c], categories=df_b_noisy[c].cat.categories)
    df_b_te["pred_demand_mw"] = np.clip(final_b.predict(df_b_te_aligned[feat_b]) * df_b_te["capacity_mw"].to_numpy(), 0.0, None)
    df_a_te, _ = build_task_a_dataset(te_clean, df_b_te, mode="test", add_weather_noise=False)

    # Adversarial check: train (Jul-Oct 2025 summer months vs test Jul-Oct 2026) on Task A features
    summer_tr = df_a_tr[(df_a_tr["date_str"] >= "2025-07-08") & (df_a_tr["date_str"] <= "2025-10-28")]
    adv_cols = [c for c in feat_a if c not in ["month", "feeder_id", "grid_station", "category", "loss_band", "days_since_commissioned"]]
    adv_X = pd.concat([summer_tr[adv_cols], df_a_te[adv_cols]], ignore_index=True)
    adv_y = np.array([0] * len(summer_tr) + [1] * len(df_a_te))
    adv_clf = lgb.LGBMClassifier(n_estimators=100, num_leaves=15, random_state=42, verbose=-1)
    # Simple 5-fold CV for adversarial AUC
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    adv_probs = np.zeros(len(adv_y))
    for tr_i, va_i in skf.split(adv_X, adv_y):
        adv_clf.fit(adv_X.iloc[tr_i], adv_y[tr_i])
        adv_probs[va_i] = adv_clf.predict_proba(adv_X.iloc[va_i])[:, 1]
    adv_auc = float(roc_auc_score(adv_y, adv_probs))
    # Also check complaints_snap specifically
    adv_comp_auc = float(roc_auc_score(adv_y, adv_X["complaints_snap"].fillna(0)))
    print(f"   Adversarial AUC (Summer25 vs Test26): all_num={adv_auc:.4f}, complaints_snap_alone={adv_comp_auc:.4f}")

    # Test Task A WITH vs WITHOUT complaints_snap
    for use_complaints in [True, False]:
        f_sub = feat_a if use_complaints else [c for c in feat_a if c != "complaints_snap"]
        oof_raw = np.full(len(df_a_tr), np.nan)
        best_iters_a: List[int] = []
        fold_aucs = []
        lgb_params_a = {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": 0.03,
            "num_leaves": 23,
            "max_depth": 5,
            "min_child_samples": 100,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 2.0,
            "reg_lambda": 10.0,
            "n_jobs": -1,
            "random_state": 42,
            "verbose": -1,
        }
        for fold_idx, (val_start, val_end) in enumerate(FOLDS):
            tr_mask = df_a_tr["date_str"] < val_start
            va_mask = (df_a_tr["date_str"] >= val_start) & (df_a_tr["date_str"] < val_end)
            X_tr = df_a_tr_noisy.loc[tr_mask, f_sub]
            y_tr = df_a_tr_noisy.loc[tr_mask, "trip"].to_numpy()
            X_va = df_a_tr.loc[va_mask, f_sub]
            y_va = df_a_tr.loc[va_mask, "trip"].to_numpy()

            clf = lgb.LGBMClassifier(**lgb_params_a, n_estimators=1500)
            clf.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(80, verbose=False)],
            )
            best_iters_a.append(clf.best_iteration_)
            p_va = clf.predict_proba(X_va)[:, 1]
            oof_raw[va_mask] = p_va
            fold_aucs.append(float(roc_auc_score(y_va, p_va)))

        oof_valid = ~np.isnan(oof_raw)
        y_oof = df_a_tr.loc[oof_valid, "trip"].to_numpy()
        p_oof = oof_raw[oof_valid]
        overall_auc = float(roc_auc_score(y_oof, p_oof))
        print(f"   Task A (use_complaints={use_complaints}): OOF AUC={overall_auc:.4f}, fold AUCs={[round(x,4) for x in fold_aucs]}")

    # Use complaints_snap (validated leak-free 00:00 snapshot!) if it helps, calibrate & pick F1 threshold
    oof_raw = np.full(len(df_a_tr), np.nan)
    best_iters_a = []
    fold_metrics_a = []
    for fold_idx, (val_start, val_end) in enumerate(FOLDS):
        tr_mask = df_a_tr["date_str"] < val_start
        va_mask = (df_a_tr["date_str"] >= val_start) & (df_a_tr["date_str"] < val_end)
        clf = lgb.LGBMClassifier(**lgb_params_a, n_estimators=1500)
        clf.fit(
            df_a_tr_noisy.loc[tr_mask, feat_a],
            df_a_tr_noisy.loc[tr_mask, "trip"].to_numpy(),
            eval_set=[(df_a_tr.loc[va_mask, feat_a], df_a_tr.loc[va_mask, "trip"].to_numpy())],
            callbacks=[lgb.early_stopping(80, verbose=False)],
        )
        best_iters_a.append(clf.best_iteration_)
        p_va = clf.predict_proba(df_a_tr.loc[va_mask, feat_a])[:, 1]
        oof_raw[va_mask] = p_va
        fold_metrics_a.append({
            "fold": fold_idx,
            "period": f"{val_start}..{val_end}",
            "n_val": int(va_mask.sum()),
            "pos_rate": float(df_a_tr.loc[va_mask, "trip"].mean()),
            "roc_auc": float(roc_auc_score(df_a_tr.loc[va_mask, "trip"], p_va)),
            "best_iter": clf.best_iteration_,
        })

    oof_valid = ~np.isnan(oof_raw)
    y_oof = df_a_tr.loc[oof_valid, "trip"].to_numpy()
    p_oof = oof_raw[oof_valid]

    # Calibrate OOF probabilities with Logistic Platt scaling on logit (clean & smooth)
    eps = 1e-6
    logits_oof = np.log(np.clip(p_oof, eps, 1 - eps) / (1 - np.clip(p_oof, eps, 1 - eps))).reshape(-1, 1)
    calibrator = LogisticRegression(C=1.0)
    calibrator.fit(logits_oof, y_oof)
    p_cal = calibrator.predict_proba(logits_oof)[:, 1]

    # Sweep threshold on OOF calibrated probabilities to maximize F1
    best_thr, best_f1 = 0.2, 0.0
    for thr in np.linspace(0.05, 0.50, 91):
        f1 = float(f1_score(y_oof, (p_cal >= thr).astype(int)))
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)

    print(
        f"\n   Task A OOF Summary: ROC-AUC={roc_auc_score(y_oof, p_cal):.4f}, "
        f"Brier(raw={brier_score_loss(y_oof, p_oof):.4f}, cal={brier_score_loss(y_oof, p_cal):.4f}), "
        f"LogLoss(cal={log_loss(y_oof, p_cal):.4f}), "
        f"Best OOF F1={best_f1:.4f} at threshold={best_thr:.3f}"
    )

    # Check F1 per fold at fixed threshold
    for fm in fold_metrics_a:
        val_start, val_end = fm["period"].split("..")
        va_mask = (df_a_tr["date_str"] >= val_start) & (df_a_tr["date_str"] < val_end)
        p_f = oof_raw[va_mask]
        l_f = np.log(np.clip(p_f, eps, 1 - eps) / (1 - np.clip(p_f, eps, 1 - eps))).reshape(-1, 1)
        p_f_cal = calibrator.predict_proba(l_f)[:, 1]
        fm["f1_at_fixed_thr"] = float(f1_score(df_a_tr.loc[va_mask, "trip"], (p_f_cal >= best_thr).astype(int)))
        print(f"   Fold {fm['fold']} ({fm['period']}): AUC={fm['roc_auc']:.4f}, F1@{best_thr:.3f}={fm['f1_at_fixed_thr']:.4f}, pos={fm['pos_rate']:.4f}")

    # Final Task A model on ALL training data
    final_iter_a = int(np.median(best_iters_a))
    print(f"\n   Training final Task A model on all {len(df_a_tr_noisy):,} rows (n_estimators={final_iter_a})...")
    final_a = lgb.LGBMClassifier(**lgb_params_a, n_estimators=final_iter_a)
    final_a.fit(df_a_tr_noisy[feat_a], df_a_tr_noisy["trip"].to_numpy())

    # Save models and config
    with open(models_dir / "task_b_point.pkl", "wb") as f:
        pickle.dump(final_b, f)
    with open(models_dir / "task_b_p90.pkl", "wb") as f:
        pickle.dump(final_b_p90, f)
    with open(models_dir / "task_a_clf.pkl", "wb") as f:
        pickle.dump(final_a, f)
    with open(models_dir / "task_a_calibrator.pkl", "wb") as f:
        pickle.dump(calibrator, f)

    config = {
        "feat_b": feat_b,
        "feat_a": feat_a,
        "cat_cols_b": {c: list(df_b_noisy[c].cat.categories) for c in CAT_COLS_B},
        "cat_cols_a": {c: list(df_a_tr_noisy[c].cat.categories) for c in CAT_COLS_A},
        "trip_threshold": round(best_thr, 4),
        "safety_margin": 0.05,  # Will be tuned by tune_margin.py on historical simulator
        "p90_blend": 0.5,       # Will be tuned by tune_margin.py
        "cv_task_b": fold_metrics_b,
        "cv_task_a": fold_metrics_a,
        "oof_task_a_auc": float(roc_auc_score(y_oof, p_cal)),
        "oof_task_a_f1": float(best_f1),
        "adversarial_auc": adv_auc,
        "train_time_sec": round(time.perf_counter() - t0, 2),
    }
    with open(models_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    total_mb = sum(p.stat().st_size for p in models_dir.glob("*")) / (1024 * 1024)
    print(f"\nSaved models to {models_dir} (total size: {total_mb:.2f} MB) in {config['train_time_sec']}s.")
    return config


def _build_all_hours_task_b_for_task_a(
    tr_clean,
    model_b: lgb.LGBMRegressor,
    feat_b: List[str],
    df_b_uncensored: pd.DataFrame,
    oof_b_mw: np.ndarray,
) -> pd.DataFrame:
    """Provide hourly pred_demand_mw for every (feeder, date, hour) in train for Task A."""
    # Map OOF predictions where available, and model predictions for remaining hours
    from features import _add_calendar_weather_features, _build_continuous_history_summary_train

    df_stats, fh_stats, _ = _build_continuous_history_summary_train(tr_clean)
    m = tr_clean.meter.copy()
    m["date_str"] = m["ts_pkt"].dt.strftime("%Y-%m-%d")
    m["hour"] = m["ts_pkt"].dt.hour
    min_date = (m["ts_pkt"].min() + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    m = m[m["date_str"] >= min_date][["feeder_id", "date_str", "hour"]].copy()
    df = m.merge(df_stats, on=["feeder_id", "date_str"], how="left")
    df = df.merge(fh_stats, on=["feeder_id", "date_str", "hour"], how="left")
    df = df.merge(
        tr_clean.feeders[[
            "feeder_id", "grid_station", "category", "critical",
            "capacity_mw", "transformer_age_years", "loss_band",
            "priority_weight", "commissioned_dt",
        ]],
        on="feeder_id",
        how="left",
    )
    df["days_since_commissioned"] = (pd.to_datetime(df["date_str"]) - df["commissioned_dt"]).dt.days.clip(lower=0)
    df = df.drop(columns=["commissioned_dt"])
    df = _add_calendar_weather_features(df, tr_clean.weather, tr_clean.calendar, has_window=False)
    df["temp_diff_7d"] = df["temp_c"] - df["hist_7d_hr_temp_mean"]
    df["day_temp_diff_7d"] = df["day_temp_mean"] - df["hist_7d_temp_mean"]
    df["day_temp_diff_d1"] = df["day_temp_mean"] - df["hist_d1_temp_mean"]
    df["temp_diff_d1"] = df["temp_c"] - df["hist_d1_hr_temp"]
    df["temp_diff_d7"] = df["temp_c"] - df["hist_d7_hr_temp"]
    df["lf_recent_trend"] = df["lf_last24h_mean"] - df["lf_7d_mean"]
    df["lf_7d_hr_mean_filled"] = df["lf_7d_hr_mean"].fillna(df["lf_7d_mean"])
    df["lf_7d_daytype_hr_filled"] = df["lf_7d_daytype_hr_mean"].fillna(df["lf_7d_hr_mean_filled"])
    df["lf_d1_filled"] = df["lf_d1"].fillna(df["lf_3d_hr_mean"]).fillna(df["lf_7d_hr_mean_filled"])
    df["lf_d7_filled"] = df["lf_d7"].fillna(df["lf_7d_daytype_hr_filled"])
    for c in CAT_COLS_B:
        df[c] = pd.Categorical(df[c], categories=df_b_uncensored[c].cat.categories)

    df["pred_demand_mw"] = np.clip(model_b.predict(df[feat_b]) * df["capacity_mw"].to_numpy(), 0.0, None)
    # Overwrite with strict OOF predictions on uncensored CV rows
    oof_df = df_b_uncensored[["feeder_id", "date_str", "hour"]].copy()
    oof_df["oof_mw"] = oof_b_mw
    oof_df = oof_df.dropna(subset=["oof_mw"])
    df = df.merge(oof_df, on=["feeder_id", "date_str", "hour"], how="left")
    df["pred_demand_mw"] = df["oof_mw"].fillna(df["pred_demand_mw"])
    return df[["feeder_id", "date_str", "hour", "pred_demand_mw"]]


if __name__ == "__main__":
    train_and_evaluate()
