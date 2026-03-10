"""
Presentation mode page for demo-friendly storytelling.
"""

import json
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def _safe_load_csv(path: str):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def _safe_load_json(path: str):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def _pick_existing_file(paths):
    for path in paths:
        if os.path.exists(path):
            return path
    return None


def _format_number(value, digits=1, suffix=""):
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "N/A"


def _load_passenger_scenarios():
    if not os.path.exists(config.PASSENGER_DB_PATH):
        return None, None

    try:
        import sqlite3

        db = sqlite3.connect(config.PASSENGER_DB_PATH)
        baseline = pd.read_sql(
            "SELECT * FROM simulation_results WHERE scenario='baseline'",
            db,
        )
        optimized = pd.read_sql(
            "SELECT * FROM simulation_results WHERE scenario='optimized'",
            db,
        )
        db.close()
        return baseline, optimized
    except Exception:
        return None, None


def page_presentation_mode():
    st.header("Presentation Mode")
    st.markdown("One-screen story for product demos and portfolio walkthroughs.")

    anomaly_df = _safe_load_csv(os.path.join(config.MAINTENANCE_OUTPUT, "anomaly_results.csv"))
    xgb_df = _safe_load_csv(os.path.join(config.MAINTENANCE_OUTPUT, "xgboost_predictions.csv"))
    comparison = _safe_load_json(os.path.join(config.MAINTENANCE_OUTPUT, "model_comparison.json"))
    baseline, optimized = _load_passenger_scenarios()

    fleet_size = anomaly_df["unit_id"].nunique() if anomaly_df is not None else None
    anomaly_rate = (
        ((anomaly_df["anomaly_label"] == -1).sum() / len(anomaly_df)) * 100
        if anomaly_df is not None and len(anomaly_df) > 0
        else None
    )
    xgb_rmse = (
        (xgb_df["error"].pow(2).mean() ** 0.5)
        if xgb_df is not None and "error" in xgb_df.columns
        else None
    )

    peak_reduction = None
    if baseline is not None and optimized is not None and len(baseline) > 0 and len(optimized) > 0:
        baseline = baseline.copy()
        optimized = optimized.copy()
        baseline["arrival_hour"] = (baseline["checkin_start"] // 60).astype(int)
        optimized["arrival_hour"] = (optimized["checkin_start"] // 60).astype(int)
        peak_b = baseline[baseline["arrival_hour"].isin([7, 8])]
        peak_o = optimized[optimized["arrival_hour"].isin([7, 8])]
        if len(peak_b) > 0 and len(peak_o) > 0 and peak_b["security_wait"].mean() > 0:
            peak_reduction = (
                (peak_b["security_wait"].mean() - peak_o["security_wait"].mean())
                / peak_b["security_wait"].mean()
                * 100
            )

    l1, l2, l3, l4 = st.columns(4)
    l1.metric("Fleet Size", f"{fleet_size} engines" if fleet_size is not None else "N/A")
    l2.metric("Anomaly Rate", f"{anomaly_rate:.1f}%" if anomaly_rate is not None else "N/A")
    l3.metric("XGBoost RMSE", f"{xgb_rmse:.1f}" if xgb_rmse is not None else "N/A")
    l4.metric(
        "Peak Wait Reduction",
        f"{abs(peak_reduction):.0f}%"
        if peak_reduction is not None
        else "N/A",
    )

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Maintenance Story")
        if comparison:
            xgb = comparison.get("xgboost", {})
            lstm = comparison.get("lstm", {})
            xgb_rmse = _format_number(xgb.get("val_rmse"), digits=3)
            lstm_rmse = _format_number(lstm.get("val_rmse"), digits=3)
            st.markdown(
                f"""
                - LSTM validation RMSE: `{lstm_rmse}`  
                - XGBoost validation RMSE: `{xgb_rmse}`  
                - Use case: prioritize engines with low remaining useful life.
                """
            )
        else:
            st.info("Run maintenance pipeline to unlock full demo narrative.")

    with col2:
        st.subheader("Passenger Flow Story")
        if peak_reduction is not None:
            st.markdown(
                f"""
                - Intervention: move `{config.COUNTERS_TO_REALLOCATE}` counters from check-in to security  
                - Peak window: `{config.MORNING_PEAK[0]}-{config.MORNING_PEAK[1]}`  
                - Security wait reduction: `{abs(peak_reduction):.0f}%`
                """
            )
        else:
            st.info("Run passenger simulation scenarios to unlock optimization impact.")

    st.divider()

    st.subheader("Demo Visuals")
    v1, v2 = st.columns(2)

    maintenance_plot = _pick_existing_file(
        [
            os.path.join(config.MAINTENANCE_OUTPUT, "model_comparison_by_range.png"),
            os.path.join(config.MAINTENANCE_OUTPUT, "anomaly_scatter.png"),
            os.path.join(config.MAINTENANCE_OUTPUT, "anomaly_distribution.png"),
        ]
    )
    passenger_plot = _pick_existing_file(
        [
            os.path.join(config.PASSENGER_OUTPUT, "peak_improvement.png"),
            os.path.join(config.PASSENGER_OUTPUT, "cumulative_wait.png"),
        ]
    )

    with v1:
        st.markdown("**System 1 - Predictive Maintenance**")
        if maintenance_plot:
            st.image(maintenance_plot, width="stretch")
        else:
            st.warning("No maintenance plot found in outputs/maintenance.")

    with v2:
        st.markdown("**System 2 - Passenger Flow Optimization**")
        if passenger_plot:
            st.image(passenger_plot, width="stretch")
        else:
            st.warning("No passenger plot found in outputs/passenger_flow.")

    st.divider()
    st.markdown(
        """
        **Demo talk track**
        - Start with the top four KPIs.
        - Show one chart from each system to explain operational impact.
        - Close with the recommendation: prioritize LSTM for critical engines and reallocate counters during morning peak.
        """
    )
