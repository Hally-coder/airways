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
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

    /* Global App Background & Text */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #172554 100%);
        color: #f8fafc;
        font-family: 'Outfit', 'Inter', sans-serif;
        background-attachment: fixed;
    }

    /* Sidebar Premium Glassmorphism */
    [data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.4) !important;
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 4px 0 24px rgba(0, 0, 0, 0.2);
    }
    
    [data-testid="stSidebar"] * {
        color: #f1f5f9 !important;
        font-family: 'Outfit', sans-serif;
    }
    
    [data-testid="stSidebar"] hr {
        border-color: rgba(255, 255, 255, 0.1) !important;
    }

    /* Modern Radio Buttons in Sidebar */
    [data-testid="stSidebar"] .stRadio label {
        padding: 0.75rem 1rem;
        border-radius: 12px;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        margin-bottom: 8px;
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid transparent;
        cursor: pointer;
    }
    [data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(59, 130, 246, 0.15);
        border: 1px solid rgba(59, 130, 246, 0.3);
        transform: translateX(6px) scale(1.02);
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.1);
    }

    /* Metric cards styling */
    [data-testid="stMetricValue"] {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #60efff 0%, #00ff87 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        filter: drop-shadow(0 2px 4px rgba(0, 0, 0, 0.2));
        font-family: 'Outfit', sans-serif;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 1.1rem;
        color: #cbd5e1 !important;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-family: 'Outfit', sans-serif;
    }
    
    [data-testid="stMetricDelta"] {
        font-weight: 700;
        font-size: 1rem;
    }

    /* Headers */
    h1 {
        font-family: 'Outfit', sans-serif;
        font-size: 3rem !important;
        font-weight: 800;
        background: linear-gradient(90deg, #ffffff, #94a3b8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
        letter-spacing: -1px;
    }
    h2, h3 {
        color: #ffffff !important;
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    
    /* Dividers */
    hr {
        border-color: rgba(255, 255, 255, 0.1) !important;
        margin: 2.5rem 0;
        box-shadow: 0 1px 2px rgba(0,0,0,0.1);
    }

    /* DataFrame custom styling via CSS (Streamlit's internal dataframe wrapper) */
    .dataframe {
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3), 0 8px 10px -6px rgba(0, 0, 0, 0.2);
        border: 1px solid rgba(255,255,255,0.05);
    }

    /* Expander styling */
    .streamlit-expanderHeader {
        background: rgba(30, 41, 59, 0.6);
        backdrop-filter: blur(10px);
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 1rem;
        transition: all 0.3s ease;
        font-family: 'Outfit', sans-serif;
        font-weight: 600;
    }
    .streamlit-expanderHeader:hover {
        background: rgba(59, 130, 246, 0.1);
        border-color: rgba(59, 130, 246, 0.3);
    }
    
    /* Plotly Chart Container Breathing Room & Glassmorphism */
    .js-plotly-plot {
        border-radius: 16px;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.08);
        background: rgba(15, 23, 42, 0.6);
        backdrop-filter: blur(12px);
        padding: 12px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .js-plotly-plot:hover {
        transform: translateY(-4px);
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.3);
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        border: none;
        padding: 0.75rem 1.5rem;
        border-radius: 8px;
        font-family: 'Outfit', sans-serif;
        font-weight: 600;
        letter-spacing: 0.5px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 14px rgba(59, 130, 246, 0.4);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(59, 130, 246, 0.6);
        background: linear-gradient(135deg, #60a5fa 0%, #3b82f6 100%);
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
