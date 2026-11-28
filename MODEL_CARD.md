# MODEL CARD — FEEDER-24

**Project:** FEEDER-24 — Intelligent Electricity Distribution Forecasting & Optimization System  
**Model Footprint:** `13.03 MB` total (`task_b_point.pkl` / `task_b_model.pkl` 7.40 MB, `task_b_p90.pkl` 5.80 MB, `task_a_clf.pkl` / `task_a_model.pkl` 0.45 MB, `task_a_calibrator.pkl` <1 KB, `config.json` 12 KB).  
**Execution Speed:** Full CPU training + CV `361.07 s`; full end-to-end inference on `data/test` (15 windows) `30.51 s` (`28.27 s` model + deterministic CP-SAT).

---

## 1. Dataset & Preprocessing (`clean.py`, `docs/PREPROCESSING_REPORT.md`)
- **Scale & Coverage:** 40 feeders across 5 grid stations (`GS1–GS5`), 487 train days (`2025-03-01`–`2026-06-30` PKT, `456,963` meter rows), 15 test windows (`2026-07-08`–`2026-10-28`, `100,303` meter rows).
- **Fixes Applied:**
  1. Converted meter `ts` UTC → PKT (`+5h`).
  2. Removed `2,273` train / `495` test duplicate rows; reindexed to hourly grids (`4,742` train / `992` test missing slots flagged; `F40` handled from commissioning `2026-02-01`).
  3. Per-feeder capacity-ratio step-change detector fixed kW → MW reconfigurations on 7 train feeders (`F04, F05, F13, F15, F24, F26, F33`). Post-fix uncensored `load_mw / capacity_mw` lies in `[0.025, 1.538]` (train) and `[0.0, 1.650]` (test).
  4. Built fractional `shed_frac`, `trip_frac`, and `zero_outage` masks (`dd/mm/yyyy`, `1,078` train / `302` test midnight-crossing intervals); trained Task B strictly on `401,134` uncensored hours (`395,277` with history) after stripping Rule 3 pick-up surges (`load_mw_nopickup`).
  5. Replaced leaked raw archive `complaints_24h` (`0.884` univariate AUC) with leak-free `00:00` snapshot `complaints_snap` (`D-1 block 3` in train; adversarial AUC `0.504`).

---

## 2. Chronological Validation & Model Comparison (`outputs/model_comparison/`)
Evaluated across 4 rolling chronological folds (`Nov–Dec 25`, `Jan–Feb 26`, `Mar–Apr 26`, `May–Jun 26` holdout) using strictly 7-day pre-target window features (`features.py`) and Gaussian forecast weather noise during training.

### Task B — Counterfactual Demand Forecasting (9 Models/Baselines, OOF)
| Model | RMSE (MW) | MAE (MW) | $R^2$ | Train Time (s) | Infer Time (s) |
|---|---:|---:|---:|---:|---:|
| **LightGBM Regressor (Selected)** | **0.3540** | **0.2129** | **0.9534** | 97.08 | 5.40 |
| HistGradientBoosting Regressor | 0.3604 | 0.2184 | 0.9517 | 41.47 | 1.51 |
| ExtraTrees Regressor | 0.3718 | 0.2254 | 0.9486 | 217.11 | 0.75 |
| RandomForest Regressor | 0.3924 | 0.2326 | 0.9428 | 207.29 | 0.60 |
| Ridge Regression (`alpha=10`) | 0.5975 | 0.3932 | 0.8673 | 9.17 | 0.46 |
| Linear Regression | 0.6831 | 0.4810 | 0.8266 | 17.34 | 0.47 |
| Prev-Week Same-Hour (`D-7`) | 0.7009 | 0.3865 | 0.8174 | 0.00 | 0.01 |
| 7-Day Same-Hour Mean | 0.7039 | 0.4080 | 0.8159 | 0.00 | 0.01 |
| Prev-Day Same-Hour (`D-1`) | 0.9339 | 0.5121 | 0.6759 | 0.00 | 0.01 |

*Per-fold LightGBM RMSE:* `0.2880` (`F0`), `0.2624` (`F1`), `0.3628` (`F2`), `0.4750` (`F3` holdout). *Per-category OOF RMSE:* residential `0.3225`, commercial `0.3359`, mixed `0.3505`, industrial `0.4282`.

### Task A — 6-Hour Block Trip Classification (7 Models, OOF)
| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | Best Thr | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM Classifier (Selected)** | **0.7840** | **0.2678** | **0.2974** | 0.2368 | 0.3999 | 0.125 | 7.89 |
| HistGradientBoosting Classifier | 0.7805 | 0.2580 | 0.2936 | 0.2282 | 0.4112 | 0.125 | 2.34 |
| ExtraTrees Classifier | 0.7717 | 0.2388 | 0.2875 | 0.2441 | 0.3498 | 0.125 | 12.99 |
| GradientBoosting Classifier | 0.7681 | 0.2535 | 0.2957 | 0.2274 | 0.4226 | 0.110 | 180.38 |
| RandomForest Classifier | 0.7661 | 0.2555 | 0.2908 | 0.2344 | 0.3829 | 0.125 | 8.88 |
| Logistic Regression (`L2`) | 0.7657 | 0.2248 | 0.2666 | 0.2394 | 0.3008 | 0.125 | 3.80 |
| Logistic Regression (`Balanced`) | 0.7632 | 0.2126 | 0.2089 | 0.1251 | 0.6347 | 0.500 | 4.81 |

*Calibration & Fixed Threshold:* Applying Platt logit calibration yields `OOF ROC-AUC = 0.7840`, `Brier = 0.0422`, `LogLoss = 0.1673`, and optimal fixed cut-off **`0.135`** (`OOF F1 = 0.2970`; Fold 3 holdout `AUC = 0.8184`, `F1 = 0.3953`).

### Task C — Shedding Replay Optimization (`60` May–Jun Station-Days)
| Policy | Mean Total Cost | Unserved Cost | Overload Cost | Daily/Consec Pen. | Overload Hrs | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|
| No-Shed Baseline | 1,256.54 | 0.00 | 1,256.54 | 0.00 / 0.00 | 15.733 | 0.01 |
| Greedy Lowest-Weight (`m=0.00`) | 376.36 | 160.93 | 131.93 | 49.00 / 34.50 | 1.717 | 0.03 |
| State-Tracked Greedy (`m=0.04`) | 343.56 | 197.06 | 29.51 | 83.25 / 33.75 | 0.417 | 0.04 |
| OR-Tools CP-SAT (`m=0.00`) | 407.65 | 143.57 | 182.84 | 48.75 / 32.50 | 2.450 | 28.91 |
| **OR-Tools CP-SAT (`m=0.04`, Final)** | **330.49** | 179.90 | 38.09 | 82.50 / 30.00 | 0.567 | 29.82 |

*Margin Sweep:* `p90_blend=0.00` across margins `-0.02..+0.10` achieved lowest mean cost at **`safety_margin = 0.04`** (`301.11` in sweep vs `1245.41` No-Shed and `381.54` Greedy; `0` critical-feeder violations).

---

## 3. Hardware/Software Requirements & Limitations
- **Requirements:** Python 3.10+ (verified on Python 3.13 CPU, Windows), pinned in `feeder24/requirements.txt` (`pandas`, `numpy`, `scikit-learn`, `lightgbm`, `ortools`, `streamlit`, `plotly`, `scipy`, `pytest`, `seaborn`, `nbformat`).
- **Limitations:** Weather forecast errors during unforecasted storms affect both residual demand and weather-driven trip probabilities; Task C uses deterministic 4% safety-margin CP-SAT rather than full multi-stage stochastic programming to stay comfortably under the 60 s inference budget.
