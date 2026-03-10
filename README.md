# ✈️ Airways — Aviation Operations Intelligence Platform

A data-driven aviation operations platform tackling two real problems:

1. **Predictive Engine Maintenance** — ML pipeline on NASA C-MAPSS turbofan data
2. **Passenger Flow Optimization** — Terminal simulation revealing that 2 staff moves cut peak waits by ~18%

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python run_pipeline.py

# Launch dashboard
python -m streamlit run dashboard/app.py
```

## Project Structure                

```
airways/
├── config.py                     # Centralized configuration
├── requirements.txt              # Dependencies
├── run_pipeline.py               # One-click full pipeline runner
│
├── data/
│   ├── download_data.py          # NASA C-MAPSS data download/generation
│   ├── raw/                      # Raw sensor data
│   └── processed/                # Cleaned, feature-engineered data
│
├── maintenance/                  # System 1: Predictive Maintenance
│   ├── preprocessing.py          # RUL computation, feature engineering
│   ├── anomaly_detection.py      # Isolation Forest anomaly detector
│   ├── rul_xgboost.py            # XGBoost RUL regressor
│   ├── rul_lstm.py               # LSTM sequential RUL predictor
│   ├── model_comparison.py       # XGBoost vs LSTM analysis
│   └── shap_analysis.py          # SHAP sensor explainability
│
├── passenger_flow/               # System 2: Passenger Flow
│   ├── database.py               # SQLite schema
│   ├── generate_data.py          # 10K passenger synthetic data
│   ├── simulation.py             # Discrete-event queuing simulation
│   └── optimization.py           # Staff reallocation analysis
│
├── dashboard/                    # Unified Streamlit Dashboard
│   ├── app.py                    # Main entry point
│   ├── maintenance_pages.py      # Maintenance visualizations
│   └── passenger_pages.py        # Passenger flow visualizations
│
└── outputs/                      # ML outputs, plots, models
    ├── maintenance/
    ├── passenger_flow/
    └── models/
```

## System 1: Predictive Engine Maintenance

Uses NASA's C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) dataset — real engine sensor data simulating turbofan degradation through 21 sensors across 3 operational conditions.

### Pipeline

| Step | Module | What it does |
|------|--------|-------------|
| 1 | `preprocessing.py` | Load, RUL labels (capped at 125), normalize sensors, rolling features |
| 2 | `anomaly_detection.py` | Isolation Forest flags anomalous cycles; higher anomaly rate near failure |
| 3 | `rul_xgboost.py` | XGBoost regressor with asymmetric loss (penalizes missed failures) |
| 4 | `rul_lstm.py` | 2-layer LSTM (64→32) on 30-cycle sliding windows |
| 5 | `model_comparison.py` | Side-by-side RMSE by RUL range — shows where LSTM beats XGBoost |
| 6 | `shap_analysis.py` | SHAP TreeExplainer: "which sensor is telling you something is wrong" |

### Key Insight
LSTM excels in the critical low-RUL region (< 50 cycles) where temporal degradation patterns matter most. XGBoost is comparable for routine monitoring.

## System 2: Passenger Flow Optimization

Simulates 10,000 passengers across 3 terminals (Domestic, International, Mixed) flowing through check-in → security → boarding.

### Pipeline

| Step | Module | What it does |
|------|--------|-------------|
| 1 | `generate_data.py` | 50 flights, 10K passengers, realistic arrival distributions |
| 2 | `simulation.py` | Discrete-event queuing with exponential service times |
| 3 | `optimization.py` | Tests: move 2 check-in counters → security during 07:00–09:00 peak |

### Key Insight
Reallocating just 2 staff counters during the morning peak cuts security wait times by ~18%. The insight isn't complicated — but without the data, nobody sees it.

## Dashboard

8 interactive pages built with Streamlit + Plotly:

**Maintenance:** Engine Health · RUL Predictions · Model Comparison · SHAP Explorer

**Passenger Flow:** Terminal Overview · Queue Analytics · Optimization Insights · Flight Status Board

## Tech Stack

- **ML**: scikit-learn, XGBoost, TensorFlow/Keras, SHAP
- **Data**: pandas, NumPy, SQLite
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Dashboard**: Streamlit
- **Dataset**: NASA C-MAPSS FD001 (synthetic fallback included)
