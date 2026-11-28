"""FEEDER-24 | Intelligent Grid Operations — 7-Page Streamlit Control-Room MVP."""
from __future__ import annotations

import hashlib
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from clean import load_and_clean
from optimizer import solve_station_day
from run import load_artifacts, predict_all
from simulator import simulate_station_day


st.set_page_config(
    page_title="FEEDER-24 | Intelligent Grid Operations",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
  .stApp { background-color: #0b1120; color: #e2e8f0; }
  section[data-testid="stSidebar"] { background-color: #111827; border-right: 1px solid #1e293b; }
  div[data-testid="stMetric"] {
    background: #151f32;
    border: 1px solid #263449;
    border-radius: 10px;
    padding: 0.85rem 1rem;
  }
  div[data-testid="stMetricValue"] { color: #f8fafc; font-weight: 700; }
  div[data-testid="stMetricLabel"] { color: #94a3b8; font-size: 0.82rem; }
  .warn-box {
    background: #1e293b; border-left: 4px solid #f59e0b;
    padding: 0.55rem 0.85rem; border-radius: 6px; margin-bottom: 0.4rem;
    font-size: 0.82rem; color: #fde68a;
  }
  .ok-pill {
    display:inline-block; padding: 0.25rem 0.65rem; border-radius: 999px;
    background:#064e3b; color:#6ee7b7; font-size:0.78rem; font-weight:600;
  }
  .risk-pill {
    display:inline-block; padding: 0.25rem 0.65rem; border-radius: 999px;
    background:#7f1d1d; color:#fca5a5; font-size:0.78rem; font-weight:600;
  }
</style>
""",
    unsafe_allow_html=True,
)

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
DEFAULT_MODELS_DIR = APP_DIR / "models"
DEFAULT_DATA_DIR = ROOT_DIR / "data" / "test"
if not DEFAULT_DATA_DIR.exists():
    DEFAULT_DATA_DIR = Path("data/test")
CMP_DIR = ROOT_DIR / "outputs" / "model_comparison"


@st.cache_resource
def get_artifacts(models_dir_str: str):
    return load_artifacts(Path(models_dir_str))


@st.cache_data(show_spinner="Cleaning telemetry & running LightGBM + CP-SAT inference...")
def run_cached_pipeline(data_dir_str: str, models_dir_str: str):
    artifacts = get_artifacts(models_dir_str)
    ds = load_and_clean(Path(data_dir_str), mode="test")
    df_a, df_b, df_c, meta = predict_all(ds, artifacts)
    return ds, df_a, df_b, df_c, meta


def _safe_extract_zip(uploaded_bytes: bytes, dest_root: Path) -> Path:
    """Safely validate and extract a test-layout ZIP archive (prevents zip-slip)."""
    digest = hashlib.sha256(uploaded_bytes).hexdigest()[:12]
    target_dir = dest_root / f"upload_{digest}"
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    zip_path = target_dir / "archive.zip"
    zip_path.write_bytes(uploaded_bytes)

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            member = Path(info.filename)
            if member.is_absolute() or ".." in member.parts:
                raise ValueError(f"Unsafe path detected inside ZIP: {info.filename}")
        zf.extractall(target_dir)
    zip_path.unlink(missing_ok=True)

    # Locate folder containing meter_readings.csv
    if (target_dir / "meter_readings.csv").exists():
        return target_dir
    for sub in target_dir.rglob("meter_readings.csv"):
        return sub.parent
    raise FileNotFoundError("ZIP does not contain meter_readings.csv in a compatible test layout.")


def main():
    st.title("⚡ FEEDER-24 | Intelligent Grid Operations")
    st.caption("Next-day 11 kV feeder counterfactual demand forecasting, trip-risk scoring, and pickup-aware load shedding")

    if "active_data_dir" not in st.session_state:
        st.session_state["active_data_dir"] = str(DEFAULT_DATA_DIR)

    with st.sidebar:
        st.header("Navigation & Controls")
        page = st.radio(
            "Control Room Page",
            [
                "A. Overview",
                "B. Trip Risk",
                "C. Demand Forecast",
                "D. Shedding Plan",
                "E. Model Performance",
                "F. Data Upload & Processing",
                "G. Downloads",
            ],
        )
        st.divider()
        data_dir_input = st.text_input("Active Data Directory", value=st.session_state["active_data_dir"])
        if data_dir_input != st.session_state["active_data_dir"]:
            st.session_state["active_data_dir"] = data_dir_input

        if st.button("Clear Cache & Re-run", width="stretch"):
            st.cache_data.clear()

    models_dir_str = str(DEFAULT_MODELS_DIR)
    active_dir_str = st.session_state["active_data_dir"]

    try:
        artifacts = get_artifacts(models_dir_str)
        ds, df_a, df_b, df_c, meta = run_cached_pipeline(active_dir_str, models_dir_str)
    except Exception as exc:
        st.error(f"Error loading dataset `{active_dir_str}`: {exc}")
        st.info("Use Page **F. Data Upload & Processing** or enter a valid test-layout directory.")
        st.stop()

    cfg = artifacts["config"]
    date_col = "date" if "date" in df_b.columns else "date_str"
    win_dates = (
        df_b[["window_id", date_col]]
        .rename(columns={date_col: "date"})
        .drop_duplicates()
        .sort_values("window_id")
    )
    win_options = {
        f"Window {r.window_id} · {r.date}": int(r.window_id)
        for r in win_dates.itertuples(index=False)
    }
    stations = sorted(ds.feeders["grid_station"].unique())

    with st.sidebar:
        selected_win_label = st.selectbox("Target Window / Day", list(win_options.keys()))
        sel_win = win_options[selected_win_label]
        sel_date = win_dates.loc[win_dates["window_id"] == sel_win, "date"].iloc[0]
        sel_station = st.selectbox("Grid Station", stations)

        st.divider()
        st.caption(f"Runtime: **{meta['inference_time_sec']}s** · Windows: **{meta['n_windows']}**")
        with st.expander(f"Data Quality Warnings ({len(ds.warnings)})", expanded=False):
            for w in ds.warnings:
                st.markdown(f"<div class='warn-box'>{w}</div>", unsafe_allow_html=True)
            if not ds.warnings:
                st.success("No data anomalies detected.")

    st_feeders = ds.feeders[ds.feeders["grid_station"] == sel_station].sort_values("feeder_id")
    st_fids = st_feeders["feeder_id"].tolist()

    b_win_all = df_b[df_b["window_id"] == sel_win].copy()
    a_win_all = df_a[df_a["window_id"] == sel_win].copy()
    c_win_all = df_c[df_c["window_id"] == sel_win].copy()

    b_win = b_win_all[b_win_all["feeder_id"].isin(st_fids)].copy()
    a_win = a_win_all[a_win_all["feeder_id"].isin(st_fids)].copy()
    sup_win_all = ds.station_supply[ds.station_supply["window_id"] == sel_win].copy()
    sup_win = sup_win_all[sup_win_all["grid_station"] == sel_station].sort_values("hour")

    # ================= A. OVERVIEW =================
    if page == "A. Overview":
        st.subheader(f"System Overview · {sel_date} (Window {sel_win})")
        tot_dem = b_win_all.groupby("hour")["pred_demand_mw"].sum()
        tot_sup = sup_win_all.groupby("hour")["available_mw"].sum()
        st_dem_hr = b_win_all.groupby(["grid_station", "hour"], as_index=False)["pred_demand_mw"].sum().merge(
            sup_win_all[["grid_station", "hour", "available_mw"]], on=["grid_station", "hour"]
        )
        ovl_cnt = int((st_dem_hr["pred_demand_mw"] > st_dem_hr["available_mw"]).sum())

        r1c1, r1c2, r1c3 = st.columns(3)
        r1c1.metric("Grid Stations / Feeders", f"{len(stations)} / {len(ds.feeders)}")
        r1c2.metric("Peak System Demand", f"{tot_dem.max():.1f} MW")
        r1c3.metric("System Supply @ Peak", f"{tot_sup.loc[tot_dem.idxmax()]:.1f} MW")

        r2c1, r2c2, r2c3 = st.columns(3)
        r2c1.metric("Flagged Risk Blocks", f"{int(a_win_all['trip_flag'].sum())} / {len(a_win_all)}")
        r2c2.metric("Pre-Shed Overload Station-Hrs", f"{ovl_cnt} / 120")
        r2c3.metric("Planned Shed Feeder-Hrs", f"{int(c_win_all['shed'].sum())} / {len(c_win_all)}")

        # Station summary table
        st_sum = b_win_all.groupby("grid_station", as_index=False).agg(
            peak_demand_mw=("pred_demand_mw", lambda s: s.groupby(b_win_all.loc[s.index, "hour"]).sum().max()),
            mean_demand_mw=("pred_demand_mw", lambda s: s.groupby(b_win_all.loc[s.index, "hour"]).sum().mean()),
        ).merge(
            sup_win_all.groupby("grid_station", as_index=False).agg(
                min_supply_mw=("available_mw", "min"),
                mean_supply_mw=("available_mw", "mean"),
            ),
            on="grid_station",
        ).merge(
            a_win_all.groupby("grid_station", as_index=False).agg(
                flagged_blocks=("trip_flag", "sum"),
                max_trip_prob=("trip_prob", "max"),
            ),
            on="grid_station",
        ).merge(
            c_win_all.merge(ds.feeders[["feeder_id", "grid_station"]], on="feeder_id", how="left", suffixes=("", "_f"))
            .assign(gs=lambda d: d["grid_station"].fillna(d.get("grid_station_f")))
            .groupby("gs", as_index=False)["shed"].sum().rename(columns={"gs": "grid_station", "shed": "planned_shed_hrs"}),
            on="grid_station",
        )
        st.dataframe(st_sum, width="stretch", hide_index=True)

        # System aggregate supply vs demand
        sys_df = pd.DataFrame({"hour": tot_dem.index, "Total Demand (MW)": tot_dem.values, "Total Supply (MW)": tot_sup.reindex(tot_dem.index).values})
        fig_sys = go.Figure()
        fig_sys.add_trace(go.Scatter(x=sys_df["hour"], y=sys_df["Total Demand (MW)"], mode="lines+markers", name="Forecast System Demand (MW)", line=dict(color="#38bdf8", width=3)))
        fig_sys.add_trace(go.Scatter(x=sys_df["hour"], y=sys_df["Total Supply (MW)"], mode="lines+markers", name="Total Available Supply (MW)", line=dict(color="#fbbf24", width=2.5, dash="dash")))
        fig_sys.update_layout(template="plotly_dark", paper_bgcolor="#0b1120", plot_bgcolor="#111827", title=f"System-Wide Forecast Demand vs Supply · {sel_date}", xaxis_title="Hour (PKT)", yaxis_title="MW", height=360)
        st.plotly_chart(fig_sys, width="stretch")

    # ================= B. TRIP RISK =================
    elif page == "B. Trip Risk":
        thr = float(cfg["trip_threshold"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"{sel_station} Flagged Blocks", f"{int(a_win['trip_flag'].sum())} / {len(a_win)}")
        c2.metric(f"{sel_station} Mean Trip Prob", f"{a_win['trip_prob'].mean():.3f}")
        c3.metric("Fixed Decision Cut-off", f"{thr:.3f}")
        c4.metric("System Flagged Blocks", f"{int(a_win_all['trip_flag'].sum())} / {len(a_win_all)}")

        piv_prob = a_win.pivot(index="feeder_id", columns="block", values="trip_prob").loc[st_fids, [0, 1, 2, 3]]
        piv_flag = a_win.pivot(index="feeder_id", columns="block", values="trip_flag").loc[st_fids, [0, 1, 2, 3]]
        blk_labels = ["Block 0 (00-06)", "Block 1 (06-12)", "Block 2 (12-18)", "Block 3 (18-24)"]
        text_mat = [[f"{piv_prob.loc[fid, b]:.3f}" + (" ⚠️" if piv_flag.loc[fid, b] == 1 else "") for b in [0, 1, 2, 3]] for fid in st_fids]
        fig_hm = go.Figure(data=go.Heatmap(
            z=piv_prob.to_numpy(), x=blk_labels, y=st_fids, text=text_mat, texttemplate="%{text}",
            colorscale="YlOrRd", zmin=0.0, zmax=max(0.35, float(piv_prob.max().max())),
        ))
        fig_hm.update_layout(template="plotly_dark", paper_bgcolor="#0b1120", plot_bgcolor="#111827", title=f"{sel_station} Feeder × 6h Block Trip Probability (⚠️ >= {thr:.3f})", height=390)
        st.plotly_chart(fig_hm, width="stretch")

        st.subheader(f"Top-15 Highest-Risk Feeder-Blocks · {sel_date}")
        top15 = a_win_all.sort_values("trip_prob", ascending=False).head(15)[
            ["feeder_id", "grid_station", "category", "block", "trip_prob", "trip_flag", "complaints_snap", "trips_7d_count", "pred_blk_lf_max"]
        ].rename(columns={"complaints_snap": "complaints_00h", "trips_7d_count": "trips_7d", "pred_blk_lf_max": "max_pred_lf"})
        st.dataframe(top15, width="stretch", hide_index=True)

    # ================= C. DEMAND FORECAST =================
    elif page == "C. Demand Forecast":
        st_hourly = b_win.groupby("hour", as_index=False).agg(demand_mw=("pred_demand_mw", "sum"), p90_mw=("pred_p90_mw", "sum")).merge(sup_win[["hour", "available_mw"]], on="hour")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Peak Station Demand", f"{st_hourly['demand_mw'].max():.2f} MW")
        c2.metric("Min Available Supply", f"{st_hourly['available_mw'].min():.2f} MW")
        c3.metric("Hours Demand > Supply", f"{int((st_hourly['demand_mw'] > st_hourly['available_mw']).sum())} / 24 h")
        c4.metric("Avg P90 Uncertainty Band", f"+{(st_hourly['p90_mw'] - st_hourly['demand_mw']).mean():.2f} MW")

        fig_st = go.Figure()
        fig_st.add_trace(go.Scatter(x=st_hourly["hour"], y=st_hourly["p90_mw"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig_st.add_trace(go.Scatter(x=st_hourly["hour"], y=st_hourly["demand_mw"], fill="tonexty", fillcolor="rgba(56,189,248,0.22)", mode="lines+markers", name="Forecast Demand (Point + P90)", line=dict(color="#38bdf8", width=3)))
        fig_st.add_trace(go.Scatter(x=st_hourly["hour"], y=st_hourly["available_mw"], mode="lines+markers", name="Available Supply (MW)", line=dict(color="#fbbf24", width=2.5, dash="dash")))
        for hx in st_hourly.loc[st_hourly["demand_mw"] > st_hourly["available_mw"], "hour"].tolist():
            fig_st.add_vrect(x0=hx - 0.5, x1=hx + 0.5, fillcolor="rgba(239,68,68,0.16)", line_width=0)
        fig_st.update_layout(template="plotly_dark", paper_bgcolor="#0b1120", plot_bgcolor="#111827", title=f"{sel_station} 24-Hour Aggregate Demand vs Supply · {sel_date}", xaxis_title="Hour (PKT)", yaxis_title="MW", height=390)
        st.plotly_chart(fig_st, width="stretch")

        sel_feeder_fc = st.selectbox("Inspect Feeder Hourly Profile", st_fids)
        f_sub = b_win[b_win["feeder_id"] == sel_feeder_fc].sort_values("hour")
        f_cap = float(st_feeders.loc[st_feeders["feeder_id"] == sel_feeder_fc, "capacity_mw"].iloc[0])
        fig_f = go.Figure()
        fig_f.add_trace(go.Scatter(x=f_sub["hour"], y=f_sub["pred_p90_mw"], mode="lines", line=dict(width=0), showlegend=False))
        fig_f.add_trace(go.Scatter(x=f_sub["hour"], y=f_sub["pred_demand_mw"], fill="tonexty", fillcolor="rgba(16,185,129,0.2)", mode="lines+markers", name="Forecast Demand (MW)", line=dict(color="#10b981", width=2.5)))
        fig_f.add_hline(y=f_cap, line_dash="dot", line_color="#94a3b8", annotation_text=f"Capacity ({f_cap} MW)")
        fig_f.update_layout(template="plotly_dark", paper_bgcolor="#0b1120", plot_bgcolor="#111827", title=f"Feeder {sel_feeder_fc} Hourly Demand + P90", xaxis_title="Hour (PKT)", yaxis_title="MW", height=320)
        st.plotly_chart(fig_f, width="stretch")

    # ================= D. SHEDDING PLAN =================
    elif page == "D. Shedding Plan":
        col_s1, col_s2, col_s3 = st.columns([2, 2, 2])
        live_margin = col_s1.slider("Supply Safety Margin", -0.05, 0.15, float(cfg["safety_margin"]), 0.01, format="%.2f")
        live_blend = col_s2.slider("P90 Demand Blend", 0.0, 1.0, float(cfg.get("p90_blend", 0.0)), 0.05, format="%.2f")

        piv_pt = b_win.pivot(index="feeder_id", columns="hour", values="pred_demand_mw").loc[st_fids, range(24)].to_numpy()
        piv_p90 = b_win.pivot(index="feeder_id", columns="hour", values="pred_p90_mw").loc[st_fids, range(24)].to_numpy()
        avail_arr = sup_win["available_mw"].to_numpy()
        w_arr = st_feeders["priority_weight"].to_numpy()
        crit_arr = st_feeders["critical"].to_numpy()

        plan_mat = solve_station_day(piv_pt, piv_p90, avail_arr, w_arr, crit_arr, safety_margin=live_margin, p90_blend=live_blend)
        res_plan = simulate_station_day(piv_pt, avail_arr, plan_mat, w_arr, crit_arr)
        res_noshed = simulate_station_day(piv_pt, avail_arr, np.zeros_like(plan_mat), w_arr, crit_arr)
        res_p90_chk = simulate_station_day(piv_p90, avail_arr, plan_mat, w_arr, crit_arr)

        with col_s3:
            if res_p90_chk.overload_hours == 0:
                st.markdown("<br><span class='ok-pill'>✓ ZERO OVERLOAD RISK EVEN AT P90</span>", unsafe_allow_html=True)
            else:
                st.markdown(f"<br><span class='risk-pill'>⚠️ {res_p90_chk.overload_hours}h OVERLOAD RISK AT P90</span>", unsafe_allow_html=True)

        k1, k2, k3, k4 = st.columns(4)
        sav = 100.0 * (1.0 - res_plan.total_cost / max(res_noshed.total_cost, 1e-6))
        k1.metric("Plan Cost (Point)", f"{res_plan.total_cost:,.1f}", f"-{sav:.1f}% vs No-Shed")
        k2.metric("No-Shed Baseline", f"{res_noshed.total_cost:,.1f}")
        k3.metric("Shed Feeder-Hours", f"{res_plan.effective_shed_hours}")
        k4.metric("Overloads (Pt / P90)", f"{res_plan.overload_hours} / {res_p90_chk.overload_hours}")

        state_mat = np.zeros_like(plan_mat)
        text_gantt = np.empty(plan_mat.shape, dtype=object)
        for fi in range(len(st_fids)):
            k = 0
            for h in range(24):
                if crit_arr[fi] == 1:
                    state_mat[fi, h] = 1; text_gantt[fi, h] = "CRIT"
                elif plan_mat[fi, h] == 1:
                    state_mat[fi, h] = 3; text_gantt[fi, h] = "SHED"; k = min(3, k + 1)
                else:
                    state_mat[fi, h] = 2 if k > 0 else 0
                    text_gantt[fi, h] = f"+{int(12*k)}%" if k > 0 else "ON"
                    k = 0
        y_labels = [f"{r.feeder_id} ({r.category[:3]}, w={r.priority_weight:.1f})" for r in st_feeders.itertuples(index=False)]
        fig_gantt = go.Figure(data=go.Heatmap(
            z=state_mat, x=list(range(24)), y=y_labels, text=text_gantt, texttemplate="%{text}",
            colorscale=[[0.0, "#065f46"], [0.33, "#1d4ed8"], [0.66, "#b45309"], [1.0, "#dc2626"]],
            zmin=0, zmax=3, showscale=False,
        ))
        fig_gantt.update_layout(template="plotly_dark", paper_bgcolor="#0b1120", plot_bgcolor="#111827", title=f"{sel_station} Shedding Schedule (Green=ON, Blue=Critical, Amber=Pickup, Red=SHED)", xaxis=dict(dtick=1, title="Hour (PKT)"), height=370)
        st.plotly_chart(fig_gantt, width="stretch")

        post_shed = np.zeros(24)
        for fi in range(len(st_fids)):
            k = 0
            for h in range(24):
                if plan_mat[fi, h] == 1 and crit_arr[fi] == 0:
                    k = min(3, k + 1)
                else:
                    post_shed[h] += piv_pt[fi, h] * (1.0 + 0.12 * k)
                    k = 0
        fig_bal = go.Figure()
        fig_bal.add_trace(go.Bar(x=list(range(24)), y=piv_pt.sum(axis=0), name="Unconstrained Demand (MW)", marker_color="rgba(148,163,184,0.35)"))
        fig_bal.add_trace(go.Bar(x=list(range(24)), y=post_shed, name="Scheduled ON Load incl. Pickup (MW)", marker_color="#10b981"))
        fig_bal.add_trace(go.Scatter(x=list(range(24)), y=avail_arr, name="Available Supply (MW)", mode="lines+markers", line=dict(color="#fbbf24", width=3)))
        fig_bal.update_layout(template="plotly_dark", paper_bgcolor="#0b1120", plot_bgcolor="#111827", barmode="overlay", title=f"{sel_station} Load Balance vs Supply", xaxis=dict(dtick=1, title="Hour (PKT)"), yaxis_title="MW", height=320)
        st.plotly_chart(fig_bal, width="stretch")

    # ================= E. MODEL PERFORMANCE =================
    elif page == "E. Model Performance":
        st.subheader("Chronological Validation & Model Comparison Results")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Task A OOF ROC-AUC", f"{cfg.get('oof_task_a_auc', 0):.4f}")
        c2.metric("Task A OOF F1", f"{cfg.get('oof_task_a_f1', 0):.4f}")
        c3.metric("Task B Holdout RMSE", f"{cfg['cv_task_b'][-1]['rmse_mw']:.4f} MW")
        c4.metric("Task B Holdout R²", f"{cfg['cv_task_b'][-1]['r2']:.4f}")

        if (CMP_DIR / "task_b_comparison.csv").exists():
            st.markdown("**Task B — Demand Forecasting Model Comparison (4-Fold Chronological OOF)**")
            st.dataframe(pd.read_csv(CMP_DIR / "task_b_comparison.csv"), width="stretch", hide_index=True)
        if (CMP_DIR / "task_a_comparison.csv").exists():
            st.markdown("**Task A — Trip Risk Classification Model Comparison (4-Fold Chronological OOF)**")
            st.dataframe(pd.read_csv(CMP_DIR / "task_a_comparison.csv"), width="stretch", hide_index=True)
        if (CMP_DIR / "task_c_comparison.csv").exists():
            st.markdown("**Task C — Shedding Policy Replay Comparison (60 Historical Station-Days)**")
            st.dataframe(pd.read_csv(CMP_DIR / "task_c_comparison.csv"), width="stretch", hide_index=True)

        if (CMP_DIR / "feature_importance_summary.png").exists():
            st.image(str(CMP_DIR / "feature_importance_summary.png"), caption="Task B Split Importance & Task A Holdout Permutation Importance")

        if "task_c_tuning" in cfg and "sweep" in cfg["task_c_tuning"]:
            sweep_df = pd.DataFrame(cfg["task_c_tuning"]["sweep"])
            fig_sw = px.line(sweep_df, x="safety_margin", y="mean_cost", color="p90_blend", markers=True, title="Task C Replay Cost vs Safety Margin & P90 Blend", template="plotly_dark")
            fig_sw.update_layout(paper_bgcolor="#0b1120", plot_bgcolor="#111827", height=320)
            st.plotly_chart(fig_sw, width="stretch")

    # ================= F. DATA UPLOAD & PROCESSING =================
    elif page == "F. Data Upload & Processing":
        st.subheader("Upload Compatible Test-Layout ZIP Archive")
        st.markdown("Upload a `.zip` containing `meter_readings.csv`, `shedding_log.csv`, `trip_log.csv`, `weather.csv`, `station_supply.csv`, `task_a_rows.csv`, and `task_b_rows.csv`.")
        up = st.file_uploader("Choose ZIP file", type=["zip"])
        if up is not None:
            try:
                upload_root = ROOT_DIR / "outputs" / "uploaded_runs"
                extracted_dir = _safe_extract_zip(up.getvalue(), upload_root)
                # Validate cleanly immediately
                _ = load_and_clean(extracted_dir, mode="test")
                st.session_state["active_data_dir"] = str(extracted_dir)
                st.cache_data.clear()
                st.success(f"Validated & activated uploaded dataset at `{extracted_dir}`! Switch to Overview/Downloads to inspect results.")
            except Exception as exc:
                st.error(f"Invalid archive: {exc}")

        st.divider()
        st.markdown(f"**Currently Active Dataset:** `{active_dir_str}`")
        st.json(ds.stats)

    # ================= G. DOWNLOADS =================
    elif page == "G. Downloads":
        st.subheader("Download Model-Generated Submissions")
        sub_a = df_a[["row_id", "trip_prob", "trip_flag"]].sort_values("row_id")
        sub_b = df_b[["row_id", "pred_demand_mw"]].rename(columns={"pred_demand_mw": "demand_mw"}).sort_values("row_id")
        sub_c = df_c[["row_id", "shed"]].sort_values("row_id")

        c1, c2, c3 = st.columns(3)
        c1.metric("submission_a.csv", f"{len(sub_a):,} rows", f"{int(sub_a['trip_flag'].sum())} flagged")
        c2.metric("submission_b.csv", f"{len(sub_b):,} rows", f"mean {sub_b['demand_mw'].mean():.2f} MW")
        c3.metric("submission_c.csv", f"{len(sub_c):,} rows", f"{int(sub_c['shed'].sum())} shed hrs")

        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇️ Download submission_a.csv", sub_a.to_csv(index=False), "submission_a.csv", "text/csv", width="stretch")
        d2.download_button("⬇️ Download submission_b.csv", sub_b.to_csv(index=False), "submission_b.csv", "text/csv", width="stretch")
        d3.download_button("⬇️ Download submission_c.csv", sub_c.to_csv(index=False), "submission_c.csv", "text/csv", width="stretch")


if __name__ == "__main__":
    main()
