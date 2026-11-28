<div align="center">

# ⚡ FEEDER-24 — Intelligent Electricity Distribution Forecasting & Optimization

**Technoverse 5.0 · Machine Learning Track · End-to-End Grid Control Room**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM-02569B?style=for-the-badge&logo=leaflet&logoColor=white)](https://lightgbm.readthedocs.io/)
[![OR-Tools](https://img.shields.io/badge/Optimizer-OR--Tools%20CP--SAT-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://developers.google.com/optimization)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit%20MVP-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Tests-14%2F14%20Passing-10B981?style=for-the-badge&logo=pytest&logoColor=white)](tests/test_end_to_end.py)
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

`machine-learning` · `smart-grid` · `electricity-demand-forecasting` · `outage-prediction` · `mixed-integer-programming` · `or-tools` · `cp-sat` · `lightgbm` · `time-series` · `streamlit` · `technoverse-hackathon`
