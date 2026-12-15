<div align="center">

# ⚡ FEEDER-24 — Unplanned Feeder Trip Risk Prediction, SHAP & Reliability (AIC354 + Technoverse)

**AIC354 — Machine Learning Fundamentals · Lab Final Project (`FA24-BSE-180`) · COMSATS University Islamabad, Lahore Campus**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM-02569B?style=for-the-badge&logo=leaflet&logoColor=white)](https://lightgbm.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP%20Verified-8B5CF6?style=for-the-badge)](notebooks/FEEDER24_AIC354_project.ipynb)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](backend/api.py)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](app/app.py)
[![Tests](https://img.shields.io/badge/AIC354%20Tests-7%2F7%20Passing-10B981?style=for-the-badge&logo=pytest&logoColor=white)](tests/test_project.py)

*Supervised unplanned trip classification (`76,572` labeled 6-hour blocks across 40 feeders, `5.30%` positive rate) with strict chronological evaluation, leak-free midnight snapshots, 3-fold Train-CV Platt calibration, classifier-specific SHAP checks, and OOD + calibrated disagreement reliability flagging.*

</div>

---

## 🎓 AIC354 Lab Final Project Summary

- **Student:** Riaz Aslam (`FA24-BSE-180`)
- **Course / Instructor:** AIC354 — Machine Learning Fundamentals · Sir Fraz Aslam
- **Problem Formulation:** Supervised **binary classification** of unplanned feeder trips (`trip = 1` if at least one unplanned trip starts in a 6-hour block). All `76,572` training rows carry explicit labels (`NOT` semi-supervised).
- **Chronological Partition (`drop_first_7_days=True`):**
  - **Train:** `2025-03-08` → `2026-02-28` (`n = 55,960`, `4.99%` positive)
  - **Validation:** `2026-03-01` → `2026-04-30` (`n = 9,760`, `3.95%` positive — hyperparameter tuning, Platt calibration audit, single threshold lock `τ = 0.705`)
  - **Test (Untouched):** `2026-05-01` → `2026-06-30` (`n = 9,760`, `8.45%` positive — summer shift to `9.75%` in June 2026)

### Reused vs. New Disclosure
| Component | Status | Notes |
|---|---|---|
| Dataset, cleaning concepts (`UTC→PKT`, `kW→MW`, outage mask), Task B demand & Task C CP-SAT optimizer | **Reused** *(Technoverse 5.0 Hackathon)* | Kept clearly labeled as non-graded secondary pages (`Page 5` in Streamlit / `Tab 5` in React). |
| Chronological 3-way split, 38 leak-free features (`complaints_snap`), `src/project_utils.py`, 6 sklearn Pipelines, Train-CV Platt calibration, SHAP verification (C1), Reliability Checker (C2), `FEEDER24_AIC354_project.ipynb`, `app/app.py`, `backend/api.py` + React UI | **New** *(AIC354 Semester Project)* | Every metric freshly computed offline on the strict chronological split with `RANDOM_STATE=42`. |

### Held-Out Test Set Benchmark (6 Distinct Classifiers · Fixed Val Threshold `τ = 0.705`)
Random PR-AUC baseline = `0.0845` (`8.45%` positive rate):

| Algorithm | PR-AUC ↑ | ROC-AUC ↑ | F1 (@0.705) | Precision | Recall | Brier Raw | Brier Cal ↓ | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM *(Selected)*** | **0.3659** | 0.7931 | 0.3566 | 0.2575 | 0.5794 | 0.2265 | **0.0665** | 2.64 |
| Gradient Boosting | 0.3581 | **0.7939** | **0.3636** | **0.2878** | 0.4933 | 0.2605 | 0.0670 | 54.48 |
| Random Forest | 0.3299 | 0.7844 | 0.3263 | 0.2197 | 0.6339 | 0.2422 | 0.0669 | 3.83 |
| Logistic Regression | 0.2847 | 0.7653 | 0.3296 | 0.2757 | 0.4097 | 0.2600 | 0.0695 | 3.07 |
| Decision Tree | 0.2566 | 0.7456 | 0.3192 | 0.2219 | 0.5685 | 0.2597 | 0.0698 | 1.64 |
| Gaussian Naive Bayes | 0.2123 | 0.7252 | 0.2509 | 0.1536 | **0.6848** | 0.3523 | 0.0744 | 1.01 |

### Part C Quantitative Evidence Summary
- **Part C1 (Classifier-Specific SHAP):**
  - **Additivity Check (`< 1e-5`):** LightGBM `TreeExplainer` (`log-odds`) max error `7.55e-15`; Logistic Regression `LinearExplainer` (`log-odds`) `1.33e-15`; Random Forest `TreeExplainer` (`probability`) `9.99e-16`.
  - **Rank & Deletion Checks:** Spearman `ρ = 0.4311` (`p = 0.0069`) vs. Validation PR-AUC permutation importance; dropping top-5 SHAP features degrades Val PR-AUC from `0.1729` to `0.1569` (vs. `0.1641` for 5 random features).
- **Part C2 (Prediction-Reliability Checker):**
  - **Calibration Comparability Audit:** 3-fold Train-CV Platt scaling reduces Validation Brier across all 6 balanced classifiers (`0.1413–0.2365` → `0.0358–0.0367`, ECE `≤ 0.0095`) before computing 6-model disagreement `std`.
  - **OOD Direction Verified (`higher = inlier`):** Train mean `0.0791` > Validation 5th percentile `0.0177` > Validation 1st percentile `-0.0283`.
  - **Test Cohort Separation:** `Reliable` (`59.11%`, `N=5,769`, `pos=199`, `3.45%` fault rate, Cal Brier `0.0328`) vs. `Caution` (`17.57%`, `N=1,715`, `pos=160`, `9.33%`, Cal Brier `0.0807`) vs. `Unreliable` (`23.32%`, `N=2,276`, `pos=466`, `20.47%` — ~6× fault incidence under summer shift, Cal Brier `0.1413`); random-flag control Brier `0.0663` vs. `0.0668`.

### AIC354 Quickstart & Testing
```bash
# 1. Install pinned dependencies (Python 3.10+)
pip install -r requirements.txt

# 2. Train all 6 calibrated pipelines, run SHAP & Reliability audits (offline)
python train_aic354.py

# 3. Launch AIC354 Streamlit Control Room (or run React + FastAPI)
streamlit run app/app.py
# Or two-terminal FastAPI + React UI:
uvicorn backend.api:app --host 127.0.0.1 --port 8000
cd frontend && npm install && npm run dev

# 4. Run automated AIC354 pytest suite (including Streamlit AppTest)
pytest tests/test_project.py -v
```

### AI Use Acknowledgment
AI coding assistance (Antigravity / LLM pair-engineering) was used to accelerate boilerplate refactoring, automated test authoring, React/Streamlit UI scaffolding, and notebook formatting. All data assumptions, leakage fixes, chronological splits, metric computations, and evaluation artifacts were independently executed and verified offline against the supplied dataset.

---

<details>
<summary><strong>Reused Technoverse 5.0 Hackathon Documentation (Secondary Reference)</strong></summary>

# ⚡ FEEDER-24 — Intelligent Electricity Distribution Forecasting & Optimization

**Technoverse 5.0 · Machine Learning Track · End-to-End Grid Control Room**

[![Model Size](https://img.shields.io/badge/Model%20Footprint-13.03%20MB-6366F1?style=for-the-badge)](models/)
[![Inference Speed](https://img.shields.io/badge/CPU%20Inference-30.51s%20(15%20Windows)-F59E0B?style=for-the-badge)](predict.py)

*Counterfactual 11 kV feeder demand forecasting, calibrated unplanned trip-risk scoring, and pick-up-aware CP-SAT load-shedding optimization across 40 feeders and 5 grid stations.*

[Quickstart](#-quickstart) · [Architecture](#-system-architecture) · [Benchmarks](#-validated-performance) · [Visual Gallery](#-diagnostics--eda-gallery) · [Model Card](MODEL_CARD.md)

</div>

---

## 📋 Overview

Lahore Distribution Company (LDC) operates **40 radial 11 kV feeders** across **5 grid stations (`GS1`–`GS5`)**. Every evening, grid operators must solve three coupled operational tasks for the next 24-hour target day using strictly the preceding **7 days (`168h`) of telemetry** plus next-day weather forecasts and station supply caps:

| Task | Objective | Output Schema | Official Scoring Metric | Selected Engine |
|---|---|---|---|---|
| **Task A** | Predict 6-hour block unplanned trip start probability & flag | `row_id, trip_prob, trip_flag` | ROC-AUC + F1 | Regularized LightGBM + Platt Calibration |
| **Task B** | Forecast hourly counterfactual demand (if ON all hour) | `row_id, demand_mw` | RMSE (MW) + $R^2$ | Global LightGBM (Point + P90 Quantile) |
| **Task C** | Schedule 24h binary load shedding under 6 replay rules | `row_id, shed` | Total Replay Cost ↓ | Deterministic OR-Tools CP-SAT MILP |

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["Raw Telemetry & Logs<br/>(UTC Meter, dd/mm/yyyy Shedding,<br/>Trips, Weather, Calendar)"] --> B["Shared Cleaning Layer<br/>clean.py<br/>• UTC → PKT (+5h)<br/>• kW → MW Reconfig Fix<br/>• Outage & Pickup Masking"]
    B --> C["Leak-Free 7-Day Features<br/>features.py<br/>• 68 Task B Features<br/>• 62 Task A Features<br/>• 00:00 Complaints Snapshot"]
    C --> D["Task B: LightGBM<br/>Point + P90 Demand"]
    D --> E["Task A: LightGBM<br/>+ Platt Calibrator (thr=0.135)"]
    D --> F["Task C: OR-Tools CP-SAT<br/>• Rule 3 Pickup (1+0.12k)<br/>• Critical Locks & 4% Margin"]
    E --> G["CLI & Control Room MVP<br/>predict.py / app.py<br/>(CSVs, HTML Report, ZIP Upload)"]
    F --> G
```

### Key Engineering & Data-Quality Fixes
- **Zero Train/Serve Skew:** One shared pipeline ([`feeder24/clean.py`](feeder24/clean.py)) runs identically across training, validation, CLI inference, and Streamlit.
- **Per-Feeder Unit Reconfiguration:** Algorithmically detects kW→MW meter reconfigurations against rated `capacity_mw` (fixing 7 train feeders: `F04`, `F05`, `F13`, `F15`, `F24`, `F26`, `F33`) without hardcoding IDs.
- **Counterfactual Outage & Pick-up De-biasing:** Excludes censored hours (`shed_frac > 0`, `trip_frac > 0`, `voltage_kv == 0`) from Task B targets and strips empirical post-shedding pick-up surges (`1 + 0.12 × min(k, 3)`) via `load_mw_nopickup`.
- **Target Leakage Elimination:** Drops post-hoc archive `complaints_24h` in train (`0.884` leaked AUC) in favor of the clean `00:00` pre-target snapshot (`D-1 block 3`, adversarial AUC `0.504`).

---

## 📊 Validated Performance

Evaluated across **4 rolling chronological folds** (`Nov 2025 – Jun 2026`, with May–Jun 2026 as final summer holdout) and **60 historical station-days** for Task C replay:

### Task B — Counterfactual Demand Forecast (4-Fold OOF)
| Model | RMSE (MW) ↓ | MAE (MW) ↓ | $R^2$ ↑ | Train (s) | Infer (s) |
|---|---:|---:|---:|---:|---:|
| **LightGBM Regressor (Selected)** | **0.3540** | **0.2129** | **0.9534** | 97.08 | 5.40 |
| HistGradientBoosting Regressor | 0.3604 | 0.2184 | 0.9517 | 41.47 | 1.51 |
| ExtraTrees Regressor | 0.3718 | 0.2254 | 0.9486 | 217.11 | 0.75 |
| RandomForest Regressor | 0.3924 | 0.2326 | 0.9428 | 207.29 | 0.60 |
| Ridge Regression (`alpha=10`) | 0.5975 | 0.3932 | 0.8673 | 9.17 | 0.46 |
| Prev-Week Same-Hour (`D-7`) | 0.7009 | 0.3865 | 0.8174 | — | 0.01 |

### Task A — 6-Hour Block Trip Risk (4-Fold OOF)
| Model | ROC-AUC ↑ | PR-AUC ↑ | F1 ↑ | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| **LightGBM + Platt Cal. (Selected)** | **0.7840** | **0.2678** | **0.2974** *(0.2970 @ `0.135`)* | 0.2368 | 0.3999 |
| HistGradientBoosting Classifier | 0.7805 | 0.2580 | 0.2936 | 0.2282 | 0.4112 |
| ExtraTrees Classifier | 0.7717 | 0.2388 | 0.2875 | 0.2441 | 0.3498 |
| GradientBoosting Classifier | 0.7681 | 0.2535 | 0.2957 | 0.2274 | 0.4226 |
| RandomForest Classifier | 0.7661 | 0.2555 | 0.2908 | 0.2344 | 0.3829 |
| Logistic Regression (`L2`) | 0.7657 | 0.2248 | 0.2666 | 0.2394 | 0.3008 |

### Task C — Shedding Optimization Replay (60 Historical Station-Days)
| Policy | Mean Cost ↓ | Overload Hrs/Day ↓ | vs No-Shed | Critical Violations |
|---|---:|---:|---:|---:|
| No-Shed Baseline | 1,256.54 | 15.733 | — | 0 |
| Greedy Lowest-Weight (`margin=0.00`) | 376.36 | 1.717 | -70.05% | 0 |
| State-Tracked Greedy (`margin=0.04`) | 343.56 | 0.417 | -72.66% | 0 |
| **OR-Tools CP-SAT (`margin=0.04`, Final)** | **330.49** | **0.567** | **-73.70%** *(301.11 / -75.82% in sweep)* | **0** |

---

## 📈 Diagnostics & EDA Gallery

| Task B Diagnostics & Residuals | Task A ROC, Calibration & Drivers |
|---|---|
| ![Task B Diagnostics](outputs/model_comparison/task_b_diagnostics.png) | ![Task A Diagnostics](outputs/model_comparison/task_a_diagnostics.png) |

| Feature Importance (Splits & Permutation) | Task C Margin & Cost Trade-off |
|---|---|
| ![Feature Importance](outputs/model_comparison/feature_importance_summary.png) | ![Task C Margin Curve](outputs/model_comparison/task_c_margin_curve.png) |

Full 20-chart exploratory visual suite in [`outputs/eda/`](outputs/eda/) and [`notebooks/01_data_understanding_and_eda.ipynb`](notebooks/01_data_understanding_and_eda.ipynb).

---

## 🚀 Quickstart

```bash
# 1. Install pinned dependencies (Python 3.10+)
pip install -r feeder24/requirements.txt

# 2. Run end-to-end deterministic CPU inference (~30.5s across 15 windows)
python predict.py --input data/test --output outputs/submissions

# 3. Launch the 7-page dark-themed Streamlit Control Room MVP
streamlit run app.py
```

### Training & Automated QA
```bash
# Re-run 4-fold chronological CV training + historical Task C margin sweep
python train.py

# Run all 14 automated unit, schema, CLI, and Streamlit AppTest checks
pytest tests feeder24/tests -v
```

---

## 📁 Repository Layout

```text
├── app.py & feeder24/app.py          # 7-page Streamlit Control Room (Overview, Risk, Forecast, Plan, Perf, ZIP Upload, Downloads)
├── predict.py & feeder24/run.py      # Deterministic CLI inference runners (CSVs + report.html)
├── train.py & feeder24/train.py      # Chronological CV training & Task C margin tuning
├── src/ & feeder24/                  # Modular cleaning, 7-day features, 6-rule simulator, CP-SAT optimizer
├── models/ & feeder24/models/        # Saved LightGBM models, Platt calibrator, frozen thresholds (13.03 MB)
├── docs/                             # PROBLEM_ANALYSIS, EDA_REPORT, PREPROCESSING_REPORT, FEATURE_ENGINEERING_REPORT
├── notebooks/                        # Executed 01_data_understanding_and_eda.ipynb
├── outputs/                          # EDA charts, model comparison CSVs/plots, verified submissions
├── tests/ & feeder24/tests/          # 14 passing automated QA tests
└── MODEL_CARD.md                     # Complete engineering model card & limitations
```

---

## 🏷️ Tags & Keywords

`machine-learning` · `smart-grid` · `electricity-demand-forecasting` · `outage-prediction` · `mixed-integer-programming` · `or-tools` · `cp-sat` · `lightgbm` · `shap` · `calibration` · `time-series` · `streamlit` · `fastapi` · `react` · `aic354` · `technoverse-hackathon`

</details>
