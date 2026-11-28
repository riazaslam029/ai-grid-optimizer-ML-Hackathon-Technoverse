# FEEDER-24 — Demand Forecast, Trip Risk & Load-Shedding Optimizer

End-to-end ML & MILP control-room system for Lahore Distribution Company (40 feeders, 5 grid stations).

## 3-Command Quickstart

```bash
# 1. Install pinned dependencies (Python 3.10+)
pip install -r feeder24/requirements.txt

# 2. Run inference on any test-layout folder (generates CSVs + report.html)
python feeder24/run.py --data_dir data/test --out_dir submissions

# 3. Launch the interactive control-room dashboard
streamlit run feeder24/app.py
```

## Optional: Re-run Training, Margin Tuning, & Unit Tests

```bash
pytest feeder24/tests -v
python feeder24/train.py
python feeder24/tune_margin.py
```

## Project Structure

- `clean.py` — Shared train/inference cleaning pipeline (kW→MW unit fix, UTC→PKT alignment, deduplication, hourly reindexing, fractional shedding/trip censoring, pick-up `k` tracking).
- `features.py` — Strictly 7-day pre-target window feature engineering (no leakage).
- `train.py` — Time-based CV + LightGBM models (`task_b_point`, `task_b_p90`, `task_a_clf`, `task_a_calibrator`) saved to `models/`.
- `simulator.py` — Exact replay simulator for all 6 PDF cost rules (`tests/test_simulator.py`).
- `optimizer.py` — OR-Tools CP-SAT shedding optimizer modeling Rule 3 pick-up surges, critical feeder locks, and soft daily/consecutive penalties (`tests/test_optimizer.py`).
- `tune_margin.py` — Historical replay sweep for `(p90_blend, safety_margin)`.
- `run.py` — Standalone CLI inference runner.
- `app.py` — Dark-themed Streamlit + Plotly control-room MVP.
