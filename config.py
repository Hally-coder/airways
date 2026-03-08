"""
Airways — Centralized Configuration
=====================================
All paths, constants, and hyperparameters for both systems.
"""

import os

# ── Project Root ──────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ── Data Paths ────────────────────────────────────────────────
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
PASSENGER_DB_PATH = os.path.join(DATA_DIR, "passenger_flow.db")

# ── Output Paths ──────────────────────────────────────────────
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
MAINTENANCE_OUTPUT = os.path.join(OUTPUT_DIR, "maintenance")
PASSENGER_OUTPUT = os.path.join(OUTPUT_DIR, "passenger_flow")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")

# ── C-MAPSS Dataset ──────────────────────────────────────────
CMAPSS_COLUMNS = (
    ["unit_id", "time_cycles"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Sensors to drop (near-constant, carry no degradation signal)
DROP_SENSORS = ["sensor_1", "sensor_5", "sensor_6", "sensor_10",
                "sensor_16", "sensor_18", "sensor_19"]

RUL_CAP = 125            # Cap RUL at 125 cycles (standard practice)
SEQUENCE_LENGTH = 30     # LSTM sliding window length
ROLLING_WINDOW = 5       # Rolling statistics window

# ── XGBoost Hyperparameters ──────────────────────────────────
XGB_PARAMS = {
    "n_estimators": 200,
    "max_depth": 5,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "random_state": 42,
}

# ── LSTM Hyperparameters ─────────────────────────────────────
LSTM_UNITS_1 = 64
LSTM_UNITS_2 = 32
LSTM_DROPOUT = 0.2
LSTM_EPOCHS = 50
LSTM_BATCH_SIZE = 256
LSTM_PATIENCE = 10       # Early stopping patience

# ── Passenger Flow Simulation ────────────────────────────────
NUM_PASSENGERS = 10_000
NUM_TERMINALS = 3
NUM_FLIGHTS = 50
TERMINAL_NAMES = ["T1-Domestic", "T2-International", "T3-Mixed"]

# Service times (minutes, mean of exponential distribution)
CHECKIN_COUNTER_TIME = 2.0
CHECKIN_KIOSK_TIME = 1.0
SECURITY_TIME = 3.0
SECURITY_RESCREEN_RATE = 0.08   # 8% re-screening probability
BOARDING_WINDOW = 45            # minutes

# Peak hours
MORNING_PEAK = ("07:00", "09:00")
EVENING_PEAK = ("17:00", "19:00")

# Optimization scenario
COUNTERS_TO_REALLOCATE = 2      # move 2 check-in → security in peak

# ── Random Seed ──────────────────────────────────────────────
SEED = 42


def ensure_dirs():
    """Create all output directories if they don't exist."""
    for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MAINTENANCE_OUTPUT,
              PASSENGER_OUTPUT, MODEL_DIR]:
        os.makedirs(d, exist_ok=True)
