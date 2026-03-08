"""
Airways — Aviation Operations Intelligence Platform
=====================================================
Unified Streamlit Dashboard with Predictive Maintenance
and Passenger Flow Optimization modules.

Run: streamlit run dashboard/app.py
"""

import os
import sys

# Ensure project root is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st

st.set_page_config(
    page_title="Airways — Aviation Ops Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom Styling ────────────────────────────────────────────
st.markdown("""
<style>
    /* Global App Background & Text */
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }

    /* Sidebar Glassmorphism */
    [data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.7) !important;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    [data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    
    [data-testid="stSidebar"] hr {
        border-color: rgba(255, 255, 255, 0.1) !important;
    }

    /* Modern Radio Buttons in Sidebar */
    [data-testid="stSidebar"] .stRadio label {
        padding: 0.6rem 0.8rem;
        border-radius: 8px;
        transition: all 0.2s ease-in-out;
        margin-bottom: 4px;
        background: transparent;
    }
    [data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(59, 130, 246, 0.15); /* Soft blue glow */
        transform: translateX(4px);
    }

    /* Metric cards styling */
    [data-testid="stMetricValue"] {
        font-size: 2.2rem;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #3b82f6, #10b981);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 1rem;
        color: #8b949e !important;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    [data-testid="stMetricDelta"] {
        font-weight: 600;
    }

    /* Headers */
    h1, h2, h3 {
        color: #ffffff !important;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    
    /* Dividers */
    hr {
        border-color: rgba(255, 255, 255, 0.08) !important;
        margin: 2rem 0;
    }

    /* DataFrame custom styling via CSS (Streamlit's internal dataframe wrapper) */
    .dataframe {
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }

    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: rgba(255, 255, 255, 0.03);
        border-radius: 6px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Plotly Chart Container Breathing Room */
    .js-plotly-plot {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.05);
        background: rgba(30, 41, 59, 0.4);
        padding: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ── Sidebar Navigation ───────────────────────────────────────
with st.sidebar:
    st.markdown("# ✈️ Airways")
    st.markdown("*Aviation Operations Intelligence*")
    st.divider()

    system = st.radio(
        "System",
        ["🔧 Predictive Maintenance", "👥 Passenger Flow"],
        label_visibility="collapsed",
    )

    st.divider()

    if system == "🔧 Predictive Maintenance":
        page = st.radio(
            "Page",
            [
                "Engine Health Overview",
                "RUL Predictions",
                "Model Comparison",
                "SHAP Explorer",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("#### 📊 Run Pipeline")
        st.code("""
# 1. Generate/download data
python data/download_data.py

# 2. Preprocess
python -m maintenance.preprocessing

# 3. Anomaly detection
python -m maintenance.anomaly_detection

# 4. Train XGBoost
python -m maintenance.rul_xgboost

# 5. Train LSTM
python -m maintenance.rul_lstm

# 6. Compare models
python -m maintenance.model_comparison

# 7. SHAP analysis
python -m maintenance.shap_analysis
        """, language="bash")

    else:
        page = st.radio(
            "Page",
            [
                "Terminal Overview",
                "Queue Analytics",
                "Optimization Insights",
                "Flight Status Board",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("#### 📊 Run Pipeline")
        st.code("""
# 1. Generate data
python -m passenger_flow.generate_data

# 2. Run simulation (both scenarios)
python -m passenger_flow.simulation

# 3. Analyze optimization
python -m passenger_flow.optimization
        """, language="bash")

    st.divider()
    st.caption("Built with Streamlit, Plotly, XGBoost, LSTM, SHAP")

# ── Page Routing ──────────────────────────────────────────────
from dashboard.maintenance_pages import (
    page_engine_health,
    page_rul_predictions,
    page_model_comparison,
    page_shap_explorer,
)
from dashboard.passenger_pages import (
    page_terminal_overview,
    page_queue_analytics,
    page_optimization_insights,
    page_flight_status,
)

PAGE_MAP = {
    "Engine Health Overview": page_engine_health,
    "RUL Predictions": page_rul_predictions,
    "Model Comparison": page_model_comparison,
    "SHAP Explorer": page_shap_explorer,
    "Terminal Overview": page_terminal_overview,
    "Queue Analytics": page_queue_analytics,
    "Optimization Insights": page_optimization_insights,
    "Flight Status Board": page_flight_status,
}

# Render selected page
PAGE_MAP[page]()
