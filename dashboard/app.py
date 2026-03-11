"""
Airways - Aviation Operations Intelligence Platform
===================================================
Unified Streamlit dashboard for predictive maintenance and passenger flow.

Run: streamlit run dashboard/app.py
"""

import os
import sys

import streamlit as st

# Ensure project root is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

st.set_page_config(
    page_title="Airways - Aviation Ops Intelligence",
    page_icon=":airplane_departure:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --text-main: #eaf3ff;
        --text-soft: #c4d9f1;
        --ink-900: #0f2f52;
        --ink-700: #355b80;
        --ink-500: #668ab0;
        --surface: rgba(224, 238, 255, 0.92);
        --surface-strong: rgba(211, 230, 252, 0.96);
        --border: rgba(146, 186, 232, 0.42);
        --accent-cyan: #1d7ddc;
        --accent-orange: #f38b00;
        --accent-teal: #0b4f9f;
        --shadow-soft: 0 14px 34px rgba(4, 19, 36, 0.28);
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 4%, rgba(29, 125, 220, 0.35), transparent 30%),
            radial-gradient(circle at 92% 8%, rgba(243, 139, 0, 0.26), transparent 28%),
            linear-gradient(180deg, #0b3159 0%, #104a7e 42%, #1a6cb5 100%);
        color: var(--text-main);
        font-family: 'Manrope', sans-serif;
    }

    .stApp [data-testid="stHeader"] {
        background: transparent;
    }

    .stApp .main .block-container {
        max-width: 1220px;
        padding-top: 1.35rem;
        padding-bottom: 2.2rem;
        animation: rise-in 0.45s ease-out;
    }

    @keyframes rise-in {
        from {
            opacity: 0;
            transform: translateY(10px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    @keyframes float-hero {
        0% {
            transform: translateY(0px);
        }
        50% {
            transform: translateY(-4px);
        }
        100% {
            transform: translateY(0px);
        }
    }

    @keyframes plane-takeoff {
        0% {
            left: 6%;
            bottom: 21%;
            transform: rotate(-6deg) scale(0.92);
            opacity: 0;
        }
        8% {
            opacity: 1;
        }
        65% {
            left: 62%;
            bottom: 54%;
            transform: rotate(-17deg) scale(1.08);
            opacity: 1;
        }
        100% {
            left: 92%;
            bottom: 84%;
            transform: rotate(-24deg) scale(1.2);
            opacity: 0;
        }
    }

    @keyframes takeoff-trail {
        0% {
            width: 10%;
            opacity: 0;
        }
        34% {
            width: 33%;
            opacity: 0.62;
        }
        80% {
            width: 64%;
            opacity: 0.24;
        }
        100% {
            width: 72%;
            opacity: 0;
        }
    }

    @keyframes plane-takeoff-far {
        0% {
            left: 14%;
            bottom: 14%;
            transform: rotate(-7deg) scale(0.72);
            opacity: 0;
        }
        12% {
            opacity: 0.68;
        }
        68% {
            left: 72%;
            bottom: 44%;
            transform: rotate(-18deg) scale(0.84);
            opacity: 0.48;
        }
        100% {
            left: 96%;
            bottom: 67%;
            transform: rotate(-23deg) scale(0.94);
            opacity: 0;
        }
    }

    @keyframes takeoff-trail-far {
        0% {
            width: 8%;
            opacity: 0;
        }
        35% {
            width: 24%;
            opacity: 0.34;
        }
        100% {
            width: 52%;
            opacity: 0;
        }
    }

    h1, h2, h3 {
        color: var(--text-main) !important;
        font-family: 'Sora', sans-serif !important;
        letter-spacing: -0.02em;
    }

    h1 {
        font-size: 2.5rem !important;
        font-weight: 800 !important;
    }

    h2 {
        font-size: 1.65rem !important;
        font-weight: 700 !important;
    }

    h3 {
        font-size: 1.3rem !important;
        font-weight: 700 !important;
    }

    p, li, label {
        font-family: 'Manrope', sans-serif;
        color: var(--text-soft);
    }

    div, span {
        font-family: 'Manrope', sans-serif;
    }

    .hero-shell {
        background:
            linear-gradient(130deg, rgba(17, 77, 129, 0.90) 0%, rgba(13, 63, 110, 0.88) 60%),
            linear-gradient(305deg, rgba(243, 139, 0, 0.22) 8%, rgba(29, 125, 220, 0.18) 68%);
        border: 1px solid rgba(188, 217, 249, 0.34);
        border-radius: 22px;
        box-shadow: 0 18px 36px rgba(6, 23, 40, 0.34);
        padding: 1.25rem 1.4rem 1.3rem 1.4rem;
        margin-bottom: 1.1rem;
        position: relative;
        overflow: hidden;
        animation: float-hero 8.5s ease-in-out infinite;
    }

    .hero-shell > * {
        position: relative;
        z-index: 2;
    }

    .hero-flight-layer {
        position: absolute !important;
        inset: 0;
        z-index: 1 !important;
        pointer-events: none;
        overflow: hidden;
    }

    .takeoff-runway {
        position: absolute;
        left: 3%;
        bottom: 17%;
        width: 34%;
        height: 2px;
        border-radius: 999px;
        transform: rotate(-8deg);
        background: linear-gradient(90deg, rgba(255, 255, 255, 0.52), rgba(255, 255, 255, 0));
    }

    .takeoff-trail {
        position: absolute;
        left: 6%;
        bottom: 22%;
        height: 2.6px;
        border-radius: 999px;
        background: linear-gradient(90deg, rgba(244, 248, 255, 0.78), rgba(244, 248, 255, 0));
        animation: takeoff-trail 8.8s ease-in-out infinite;
    }

    .takeoff-plane {
        position: absolute;
        left: 6%;
        bottom: 21%;
        font-size: 1.58rem;
        color: rgba(245, 250, 255, 0.92);
        text-shadow: 0 5px 14px rgba(2, 10, 20, 0.48);
        animation: plane-takeoff 8.8s cubic-bezier(0.2, 0.6, 0.15, 1) infinite;
    }

    .takeoff-trail-far {
        position: absolute;
        left: 14%;
        bottom: 14%;
        height: 1.6px;
        border-radius: 999px;
        background: linear-gradient(90deg, rgba(230, 241, 255, 0.52), rgba(230, 241, 255, 0));
        animation: takeoff-trail-far 11.6s ease-in-out infinite;
        animation-delay: 1.1s;
    }

    .takeoff-plane-far {
        position: absolute;
        left: 14%;
        bottom: 14%;
        font-size: 1rem;
        color: rgba(233, 244, 255, 0.72);
        text-shadow: 0 4px 10px rgba(2, 10, 20, 0.36);
        animation: plane-takeoff-far 11.6s cubic-bezier(0.2, 0.6, 0.15, 1) infinite;
        animation-delay: 1.1s;
    }

    .hero-shell::after {
        content: "";
        position: absolute;
        width: 190px;
        height: 190px;
        border-radius: 999px;
        background: radial-gradient(circle, rgba(243, 139, 0, 0.28), rgba(243, 139, 0, 0));
        top: -70px;
        right: -45px;
    }

    .hero-kicker {
        color: #d2e4f8;
        text-transform: uppercase;
        letter-spacing: 0.11em;
        font-size: 0.73rem;
        font-weight: 700;
        margin: 0 0 0.55rem 0;
    }

    .hero-title {
        margin: 0;
        color: #f5f9ff;
        font-size: clamp(1.55rem, 1.2rem + 1.8vw, 2.25rem);
        line-height: 1.1;
        font-weight: 800;
    }

    .hero-subtitle {
        color: #d8e8fb;
        margin: 0.55rem 0 0.9rem 0;
        font-size: 0.98rem;
        max-width: 740px;
    }

    .hero-tags {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
    }

    .hero-tag {
        font-size: 0.82rem;
        font-weight: 700;
        color: #ffffff;
        background: linear-gradient(120deg, var(--accent-cyan), var(--accent-orange));
        border-radius: 999px;
        padding: 0.32rem 0.7rem;
        box-shadow: 0 7px 18px rgba(6, 32, 57, 0.28);
    }

    .hero-tag-soft {
        color: #fff7ea;
        background: rgba(243, 139, 0, 0.24);
        border: 1px solid rgba(243, 139, 0, 0.40);
        box-shadow: none;
    }

    .maker-signature {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        margin-top: 0.45rem;
        padding: 0.34rem 0.58rem;
        border-radius: 999px;
        border: 1px solid rgba(243, 139, 0, 0.44);
        background: rgba(243, 139, 0, 0.16);
        color: #ffffff;
        font-weight: 700;
        font-size: 0.84rem;
    }

    .maker-logo {
        width: 1.42rem;
        height: 1.42rem;
        border-radius: 999px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        color: #ffffff;
        font-size: 0.7rem;
        font-weight: 800;
        letter-spacing: 0.02em;
        background: linear-gradient(120deg, #1d7ddc, #f38b00);
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.24);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f2d43 0%, #164766 100%) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.16);
        box-shadow: 5px 0 20px rgba(10, 37, 58, 0.28);
    }

    [data-testid="stSidebar"] * {
        color: #eff7ff !important;
    }

    [data-testid="stSidebar"] .stRadio > div {
        gap: 0.5rem;
    }

    [data-testid="stSidebar"] .stRadio label {
        border: 1px solid rgba(255, 255, 255, 0.17);
        border-radius: 12px;
        padding: 0.62rem 0.8rem;
        background: rgba(255, 255, 255, 0.05);
        transition: transform 0.2s ease, background-color 0.2s ease, border-color 0.2s ease;
    }

    [data-testid="stSidebar"] .stRadio label:hover {
        transform: translateX(4px);
        border-color: rgba(243, 139, 0, 0.55);
        background: rgba(243, 139, 0, 0.16);
    }

    [data-testid="stSidebar"] pre {
        background: rgba(255, 255, 255, 0.08) !important;
        border: 1px solid rgba(255, 255, 255, 0.16) !important;
        border-radius: 12px !important;
    }

    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 16px;
        box-shadow: var(--shadow-soft);
        padding: 0.7rem 0.8rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    [data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 18px 28px rgba(12, 39, 64, 0.14);
    }

    [data-testid="stMetricLabel"] {
        color: #111111 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 700;
        font-size: 0.78rem;
    }
    [data-testid="stMetricLabel"] * {
        color: #111111 !important;
    }

    [data-testid="stMetricValue"] {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        background: none !important;
        font-weight: 800;
        font-size: clamp(1.45rem, 1.15rem + 1vw, 2.2rem);
        line-height: 1.15;
    }
    [data-testid="stMetricValue"] * {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    [data-testid="stMetricDelta"] {
        font-weight: 700;
        color: #111111 !important;
    }
    [data-testid="stMetricDelta"] * {
        color: #111111 !important;
    }

    [data-testid="stPlotlyChart"] {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 18px;
        box-shadow: var(--shadow-soft);
        padding: 0.3rem;
    }

    /* Force high-contrast Plotly text across all charts */
    .js-plotly-plot .main-svg text,
    .js-plotly-plot .main-svg .xtick text,
    .js-plotly-plot .main-svg .ytick text,
    .js-plotly-plot .main-svg .gtitle,
    .js-plotly-plot .main-svg .xtitle,
    .js-plotly-plot .main-svg .ytitle,
    .js-plotly-plot .main-svg .legendtext,
    .js-plotly-plot .main-svg .annotation-text,
    .js-plotly-plot .main-svg .cbaxis text {
        fill: #111111 !important;
        color: #111111 !important;
    }

    .js-plotly-plot .main-svg .gtitle {
        font-weight: 700 !important;
    }

    /* Keep hover tooltips readable */
    .js-plotly-plot .hoverlayer .hovertext text,
    .js-plotly-plot .hoverlayer .hovertext tspan {
        fill: #111111 !important;
    }

    .js-plotly-plot .hoverlayer .hovertext .bg,
    .js-plotly-plot .hoverlayer .hovertext rect,
    .js-plotly-plot .hoverlayer .hovertext path {
        fill: #ffffff !important;
        fill-opacity: 0.98 !important;
        stroke: #111111 !important;
        stroke-opacity: 0.22 !important;
    }

    [data-testid="stDataFrame"] {
        background: var(--surface);
        border-radius: 14px;
        border: 1px solid var(--border);
        overflow: hidden;
        box-shadow: var(--shadow-soft);
    }

    .streamlit-expanderHeader {
        border-radius: 12px;
        border: 1px solid var(--border);
        background: var(--surface-strong);
    }

    .stButton > button {
        border-radius: 11px;
        border: 0;
        color: #ffffff;
        font-weight: 700;
        background: linear-gradient(115deg, #1d7ddc, #f38b00);
        box-shadow: 0 10px 20px rgba(29, 125, 220, 0.26);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 24px rgba(243, 139, 0, 0.34);
    }

    hr {
        border-color: rgba(183, 214, 248, 0.38) !important;
    }

    @media (max-width: 960px) {
        .stApp .main .block-container {
            padding-top: 1.1rem;
            padding-left: 0.95rem;
            padding-right: 0.95rem;
        }

        .hero-shell {
            padding: 1rem 0.95rem 1rem 0.95rem;
            border-radius: 16px;
        }

        [data-testid="stMetric"] {
            padding: 0.62rem 0.65rem;
        }

        .hero-shell {
            animation: none !important;
        }

        .hero-flight-layer {
            display: none !important;
        }
    }
</style>
""",
    unsafe_allow_html=True,
)


def _render_page_banner(system_name: str, page_name: str) -> None:
    """Render top context banner for the active system and page."""
    st.markdown(
        f"""
<section class="hero-shell">
    <div class="hero-flight-layer" aria-hidden="true">
        <span class="takeoff-runway"></span>
        <span class="takeoff-trail"></span>
        <span class="takeoff-trail-far"></span>
        <span class="takeoff-plane">&#9992;</span>
        <span class="takeoff-plane-far">&#9992;</span>
    </div>
    <p class="hero-kicker">Aviation Operations Intelligence</p>
    <h1 class="hero-title">Airways Command Center</h1>
    <p class="hero-subtitle">
        Unified maintenance and passenger analytics with decision-focused views,
        queue behavior trends, and model explainability in one interface.
    </p>
    <div class="hero-tags">
        <span class="hero-tag">{system_name}</span>
        <span class="hero-tag hero-tag-soft">{page_name}</span>
    </div>
</section>
""",
        unsafe_allow_html=True,
    )


with st.sidebar:
    st.markdown("## Airways")
    st.caption("Aviation operations analytics dashboard")
    st.divider()

    system = st.radio(
        "System",
        ["Predictive Maintenance", "Passenger Flow", "Presentation Mode"],
        label_visibility="collapsed",
    )

    if system == "Predictive Maintenance":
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
        pipeline_commands = """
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
"""
    elif system == "Passenger Flow":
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
        pipeline_commands = """
# 1. Generate data
python -m passenger_flow.generate_data

# 2. Run simulation (both scenarios)
python -m passenger_flow.simulation

# 3. Analyze optimization
python -m passenger_flow.optimization
"""
    else:
        page = "Presentation Mode"
        pipeline_commands = """
# Run full pipeline
python run_pipeline.py

# Launch dashboard
python -m streamlit run dashboard/app.py
"""

    with st.expander("Run Pipeline Commands", expanded=False):
        st.code(pipeline_commands.strip(), language="bash")

    st.divider()
    st.caption("Built with Streamlit, Plotly, XGBoost, LSTM, and SHAP")
    st.markdown(
        """
<div class="maker-signature">
    <span class="maker-logo">DB</span>
    <span>Developed by Devansh Bhargava</span>
</div>
""",
        unsafe_allow_html=True,
    )

_render_page_banner(system, page)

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
from dashboard.presentation_page import page_presentation_mode

PAGE_MAP = {
    "Engine Health Overview": page_engine_health,
    "RUL Predictions": page_rul_predictions,
    "Model Comparison": page_model_comparison,
    "SHAP Explorer": page_shap_explorer,
    "Terminal Overview": page_terminal_overview,
    "Queue Analytics": page_queue_analytics,
    "Optimization Insights": page_optimization_insights,
    "Flight Status Board": page_flight_status,
    "Presentation Mode": page_presentation_mode,
}

PAGE_MAP[page]()

st.markdown(
    """
<div class="maker-signature" style="margin-top: 1.1rem;">
    <span class="maker-logo">DB</span>
    <span>Developed by Devansh Bhargava</span>
</div>
""",
    unsafe_allow_html=True,
)



