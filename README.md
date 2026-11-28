# FEEDER-24 — Intelligent Electricity Distribution Forecasting & Optimization System

Complete end-to-end ML & MILP control-room solution for Lahore Distribution Company (`40` feeders across `5` grid stations `GS1–GS5`).

## Quickstart (3 Commands)

```bash
# 1. Install pinned dependencies (Python 3.10+)
pip install -r feeder24/requirements.txt

# 2. Run end-to-end inference on test-layout folder
python predict.py --input data/test --output outputs/submissions

# 3. Launch the 7-page Streamlit Control-Room MVP
streamlit run app.py
```

## Training & Reproducibility

```bash
# Run full chronological CV training + historical Task C margin tuning
python train.py

# Run complete automated test suite (simulator, optimizer, cleaning, CLI, dashboard)
pytest tests feeder24/tests -v
```

## Repository Layout

- `docs/` — Problem analysis (`PROBLEM_ANALYSIS.md`), EDA (`EDA_REPORT.md`), preprocessing (`PREPROCESSING_REPORT.md`), and feature engineering (`FEATURE_ENGINEERING_REPORT.md`).
- `notebooks/01_data_understanding_and_eda.ipynb` — Executed EDA notebook generating 20 labeled charts in `outputs/eda/`.
- `src/` & `feeder24/` — Modular preprocessing, leak-free 7-day window feature engineering, LightGBM training/calibration, 6-rule replay simulator, deterministic OR-Tools CP-SAT shedding optimizer, and CLI inference (`predict.py` / `feeder24/run.py`).
- `models/` & `feeder24/models/` — Saved trained models (`13.03 MB` total) and frozen thresholds/margins (`config.json`).
- `outputs/model_comparison/` — Chronological CV comparison tables and diagnostic charts for Tasks A, B, and C.
- `outputs/submissions/` & `submissions/` — Verified `submission_a.csv`, `submission_b.csv`, `submission_c.csv`, and `report.html`.
- `app.py` & `feeder24/app.py` — 7-page dark-themed control-room dashboard with live safety-margin re-optimization and safe ZIP upload.
- `MODEL_CARD.md` — Complete model documentation, validation tables, and limitations.
