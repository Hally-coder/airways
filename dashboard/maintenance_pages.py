"""
Maintenance Dashboard Pages — Streamlit Components
=====================================================
Pages for engine health, RUL predictions, model comparison,
and SHAP explainability.
"""

import os
import sys
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def _safe_load_csv(filename, subdir="maintenance"):
    """Load CSV from outputs, return None if not found."""
    path = os.path.join(config.MAINTENANCE_OUTPUT, filename)
    if os.path.exists(path):
        return pd.read_csv(path)
    path2 = os.path.join(config.PROCESSED_DATA_DIR, filename)
    if os.path.exists(path2):
        return pd.read_csv(path2)
    return None


def _safe_load_json(filename):
    path = os.path.join(config.MAINTENANCE_OUTPUT, filename)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def page_engine_health():
    """Engine Health Overview — fleet-wide sensor heatmap and anomaly alerts."""
    st.header("🔧 Engine Health Overview")
    st.markdown("Real-time fleet health monitoring using Isolation Forest anomaly detection.")

    anomaly_df = _safe_load_csv("anomaly_results.csv")
    if anomaly_df is None:
        st.warning("⚠️ Run the anomaly detection pipeline first: `python -m maintenance.anomaly_detection`")
        return

    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    n_engines = anomaly_df["unit_id"].nunique()
    n_anomalies = (anomaly_df["anomaly_label"] == -1).sum()
    anomaly_rate = n_anomalies / len(anomaly_df) * 100

    # Critical engines (many anomalies)
    eng_anomaly_counts = anomaly_df[anomaly_df["anomaly_label"] == -1].groupby("unit_id").size()
    critical_engines = len(eng_anomaly_counts[eng_anomaly_counts > eng_anomaly_counts.quantile(0.9)])

    col1.metric("Fleet Size", f"{n_engines} engines")
    col2.metric("Anomalous Cycles", f"{n_anomalies:,}")
    col3.metric("Anomaly Rate", f"{anomaly_rate:.1f}%")
    col4.metric("Critical Engines", f"{critical_engines}", delta=f"top 10%", delta_color="inverse")

    st.divider()

    # Sensor heatmap for selected engine
    st.subheader("📊 Sensor Heatmap")
    selected_engine = st.selectbox("Select Engine Unit", sorted(anomaly_df["unit_id"].unique()))

    eng_data = anomaly_df[anomaly_df["unit_id"] == selected_engine].sort_values("time_cycles")
    sensor_cols = [c for c in eng_data.columns if c.startswith("sensor_") and "roll" not in c
                   and "label" not in c and "score" not in c]

    if sensor_cols:
        heatmap_data = eng_data[sensor_cols].T
        heatmap_data.columns = eng_data["time_cycles"].values

        fig = px.imshow(
            heatmap_data.values,
            x=[f"Cycle {c}" for c in heatmap_data.columns],
            y=sensor_cols,
            color_continuous_scale="Turbo",
            aspect="auto",
            title=f"<b>Engine {selected_engine}</b> — Sensor Readings Over Time",
        )
        fig.update_layout(
            height=400,
            xaxis=dict(tickmode="array", tickvals=list(range(0, len(heatmap_data.columns), 5)), showgrid=False),
            yaxis=dict(showgrid=False),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Outfit, sans-serif", color="#e2e8f0"),
            title_font=dict(size=20, color="#ffffff"),
            margin=dict(l=20, r=20, t=50, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)

    # Anomaly timeline for selected engine
    st.subheader("🚨 Anomaly Timeline")
    colors = ["#ef4444" if a == -1 else "#3b82f6" for a in eng_data["anomaly_label"]]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=eng_data["time_cycles"],
        y=eng_data["anomaly_score"],
        mode="markers",
        marker=dict(color=colors, size=5),
        text=[f"Cycle {t}<br>Score: {s:.3f}<br>{'ANOMALY' if a == -1 else 'Normal'}"
              for t, s, a in zip(eng_data["time_cycles"], eng_data["anomaly_score"],
                                  eng_data["anomaly_label"])],
        hovertemplate="%{text}<extra></extra>",
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="#94a3b8", opacity=0.8)
    fig.update_layout(
        title=f"<b>Engine {selected_engine}</b> — Anomaly Score Over Time",
        xaxis_title="Cycle", yaxis_title="Anomaly Score",
        height=350,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Outfit, sans-serif", color="#e2e8f0"),
        title_font=dict(size=20, color="#ffffff"),
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", zeroline=False),
        margin=dict(l=20, r=20, t=50, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)

    # Show saved plots if available
    for plot_name, plot_file in [
        ("Anomaly Score Distribution", "anomaly_distribution.png"),
        ("Fleet Anomaly Scatter", "anomaly_scatter.png"),
    ]:
        plot_path = os.path.join(config.MAINTENANCE_OUTPUT, plot_file)
        if os.path.exists(plot_path):
            with st.expander(f"📈 {plot_name}"):
                st.image(plot_path, use_container_width=True)


def page_rul_predictions():
    """RUL Predictions — engine-by-engine remaining life visualization."""
    st.header("⏱️ Remaining Useful Life Predictions")
    st.markdown("Engine-by-engine RUL predictions from XGBoost and LSTM models.")

    xgb_preds = _safe_load_csv("xgboost_predictions.csv")
    lstm_preds = _safe_load_csv("lstm_predictions.csv")

    if xgb_preds is None:
        st.warning("⚠️ Run XGBoost training first: `python -m maintenance.rul_xgboost`")
        return

    # Overview metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("XGBoost Val RMSE", f"{np.sqrt(np.mean(xgb_preds['error']**2)):.1f}")
    if lstm_preds is not None:
        col2.metric("LSTM Val RMSE", f"{np.sqrt(np.mean(lstm_preds['error']**2)):.1f}")
    col3.metric("Engines at Risk (RUL<25)", f"{(xgb_preds['RUL'] < 25).sum()}")

    st.divider()

    # Predicted vs Actual scatter
    st.subheader("📊 Predicted vs Actual RUL")
    model_choice = st.radio("Model", ["XGBoost", "LSTM", "Both"], horizontal=True)

    fig = go.Figure()

    if model_choice in ["XGBoost", "Both"]:
        fig.add_trace(go.Scatter(
            x=xgb_preds["RUL"], y=xgb_preds["predicted_RUL"],
            mode="markers", marker=dict(color="#3b82f6", size=4, opacity=0.4),
            name="XGBoost",
        ))

    if model_choice in ["LSTM", "Both"] and lstm_preds is not None:
        fig.add_trace(go.Scatter(
            x=lstm_preds["actual_RUL"], y=lstm_preds["predicted_RUL"],
            mode="markers", marker=dict(color="#8b5cf6", size=4, opacity=0.4),
            name="LSTM",
        ))

    fig.add_trace(go.Scatter(
        x=[0, config.RUL_CAP], y=[0, config.RUL_CAP],
        mode="lines", line=dict(color="#ef4444", dash="dash"),
        name="Perfect",
    ))
    fig.update_layout(
        title="<b>Predicted vs Actual RUL</b>",
        xaxis_title="Actual RUL", yaxis_title="Predicted RUL",
        height=500, legend=dict(x=0.02, y=0.98, bgcolor="rgba(0,0,0,0)"),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Outfit, sans-serif", color="#e2e8f0"),
        title_font=dict(size=20, color="#ffffff"),
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", zeroline=False),
        margin=dict(l=20, r=20, t=50, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)

    # Per-engine RUL timeline
    if "unit_id" in xgb_preds.columns:
        st.subheader("🔍 Per-Engine RUL Trajectory")
        engine_id = st.selectbox("Select Engine",
                                  sorted(xgb_preds["unit_id"].unique()))

        eng = xgb_preds[xgb_preds["unit_id"] == engine_id].sort_values("time_cycles")

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=eng["time_cycles"], y=eng["RUL"],
            mode="lines", name="Actual RUL",
            line=dict(color="#10b981", width=2),
        ))
        fig.add_trace(go.Scatter(
            x=eng["time_cycles"], y=eng["predicted_RUL"],
            mode="lines", name="Predicted RUL",
            line=dict(color="#3b82f6", width=2, dash="dot"),
        ))
        fig.add_hline(y=25, line_dash="dash", line_color="#ef4444",
                      annotation_text="Critical threshold")
        fig.update_layout(
            title=f"<b>Engine {engine_id}</b> — RUL Trajectory",
            xaxis_title="Cycle", yaxis_title="Remaining Useful Life",
            height=400,
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Outfit, sans-serif", color="#e2e8f0"),
            title_font=dict(size=20, color="#ffffff"),
            xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", zeroline=False),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", zeroline=False),
            margin=dict(l=20, r=20, t=50, b=20),
            legend=dict(bgcolor="rgba(0,0,0,0)")
        )
        st.plotly_chart(fig, use_container_width=True)


def page_model_comparison():
    """Model Comparison — XGBoost vs LSTM interactive analysis."""
    st.header("📊 Model Comparison: XGBoost vs LSTM")
    st.markdown("Where does sequential deep learning actually beat tree-based models?")

    comparison = _safe_load_json("model_comparison.json")
    if comparison is None:
        st.warning("⚠️ Run model comparison: `python -m maintenance.model_comparison`")
        return

    xgb_m = comparison.get("xgboost", {})
    lstm_m = comparison.get("lstm", {})

    # Metric cards
    st.subheader("📋 Key Metrics")
    col1, col2, col3 = st.columns(3)

    for col, metric, label, lower_better in [
        (col1, "val_rmse", "RMSE ↓", True),
        (col2, "val_mae", "MAE ↓", True),
        (col3, "val_r2", "R² ↑", False),
    ]:
        xgb_val = xgb_m.get(metric, 0)
        lstm_val = lstm_m.get(metric, 0)
        if lower_better:
            winner = "XGBoost" if xgb_val < lstm_val else "LSTM"
        else:
            winner = "XGBoost" if xgb_val > lstm_val else "LSTM"

        with col:
            st.metric(f"{label}", f"Winner: {winner}")
            st.caption(f"XGBoost: {xgb_val:.3f} | LSTM: {lstm_val:.3f}")

    st.divider()

    # Bar comparison
    fig = make_subplots(rows=1, cols=3, subplot_titles=["RMSE", "MAE", "R²"])

    for i, (metric, title) in enumerate([
        ("val_rmse", "RMSE"), ("val_mae", "MAE"), ("val_r2", "R²")
    ], 1):
        fig.add_trace(go.Bar(
            x=["XGBoost", "LSTM"],
            y=[xgb_m.get(metric, 0), lstm_m.get(metric, 0)],
            marker_color=["#3b82f6", "#8b5cf6"],
            text=[f"{xgb_m.get(metric, 0):.3f}", f"{lstm_m.get(metric, 0):.3f}"],
            textposition="auto",
            showlegend=False,
        ), row=1, col=i)

    fig.update_layout(
        height=350, title_text="<b>Metric Comparison</b>",
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Outfit, sans-serif", color="#e2e8f0"),
        title_font=dict(size=20, color="#ffffff"),
        margin=dict(l=20, r=20, t=50, b=20)
    )
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.05)", zeroline=False)
    st.plotly_chart(fig, use_container_width=True)

    # Show saved comparison plots
    for plot_name, plot_file in [
        ("RMSE by RUL Range", "model_comparison_by_range.png"),
        ("Error Distribution Overlay", "model_error_comparison.png"),
    ]:
        plot_path = os.path.join(config.MAINTENANCE_OUTPUT, plot_file)
        if os.path.exists(plot_path):
            with st.expander(f"📈 {plot_name}"):
                st.image(plot_path, use_container_width=True)

    # Analysis narrative
    st.subheader("💡 Key Insights")
    st.markdown("""
    **Where LSTM wins:** In low-RUL regions (< 50 cycles), sequential patterns in sensor 
    degradation trajectories give LSTM an edge. The model picks up on temporal trends 
    that XGBoost sees as independent data points.

    **Where XGBoost wins:** For high-RUL engines (> 75 cycles), XGBoost performs comparably 
    or better because the degradation signal is weak and rolling features capture most of 
    the useful temporal information. XGBoost also trains ~10x faster.

    **Practical recommendation:** Use LSTM for engines already showing degradation signs 
    (flagged by anomaly detection), and XGBoost for routine fleet-wide monitoring.
    """)


def page_shap_explorer():
    """SHAP Explorer — which sensors matter and why."""
    st.header("🔬 SHAP Sensor Explainability")
    st.markdown("Understanding **which sensors are telling you something is wrong** — "
                "the bridge between model predictions and actionable maintenance decisions.")

    importance_df = _safe_load_csv("shap_importance.csv")
    if importance_df is None:
        st.warning("⚠️ Run SHAP analysis: `python -m maintenance.shap_analysis`")
        return

    # Top features bar chart (interactive)
    top_n = st.slider("Number of features to show", 5, 20, 10)
    top = importance_df.head(top_n).iloc[::-1]

    fig = go.Figure(go.Bar(
        x=top["mean_abs_shap"],
        y=top["feature"],
        orientation="h",
        marker_color=px.colors.sequential.Viridis[::-1][:top_n],
        text=[f"{v:.4f}" for v in top["mean_abs_shap"]],
        textposition="outside",
    ))
    fig.update_layout(
        title="<b>Sensor Importance for RUL Prediction</b> (SHAP)",
        xaxis_title="Mean |SHAP value|",
        height=max(400, top_n * 40),
        margin=dict(l=200, r=20, t=50, b=20),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Outfit, sans-serif", color="#e2e8f0"),
        title_font=dict(size=20, color="#ffffff"),
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", zeroline=False),
        yaxis=dict(showgrid=False, zeroline=False)
    )
    st.plotly_chart(fig, use_container_width=True)

    # SHAP plots gallery
    st.divider()
    st.subheader("📊 SHAP Visualizations")

    col1, col2 = st.columns(2)
    for col, name, file in [
        (col1, "Summary Plot", "shap_summary.png"),
        (col2, "Feature Dependence", "shap_dependence.png"),
    ]:
        path = os.path.join(config.MAINTENANCE_OUTPUT, file)
        if os.path.exists(path):
            with col:
                st.image(path, caption=name, use_container_width=True)

    # Force plots for individual predictions
    st.subheader("🔍 Individual Prediction Explanations")
    for i in range(1, 4):
        path = os.path.join(config.MAINTENANCE_OUTPUT, f"shap_force_{i}.png")
        if os.path.exists(path):
            with st.expander(f"Engine Sample {i} — Force Plot"):
                st.image(path, use_container_width=True)

    # Narrative
    narrative_path = os.path.join(config.MAINTENANCE_OUTPUT, "shap_narrative.txt")
    if os.path.exists(narrative_path):
        with st.expander("📝 Maintenance Engineer Briefing"):
            with open(narrative_path, encoding="utf-8") as f:
                st.code(f.read(), language=None)
