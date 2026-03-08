"""
Preprocessing Pipeline for C-MAPSS Turbofan Data
==================================================
Loads raw data, computes RUL labels, normalizes sensors,
engineers rolling features, and splits by engine unit.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def load_raw_data():
    """Load space-separated C-MAPSS files and assign column names."""
    train_path = os.path.join(config.RAW_DATA_DIR, "train_FD001.txt")
    test_path = os.path.join(config.RAW_DATA_DIR, "test_FD001.txt")
    rul_path = os.path.join(config.RAW_DATA_DIR, "RUL_FD001.txt")

    train = pd.read_csv(train_path, sep=r"\s+", header=None, names=config.CMAPSS_COLUMNS)
    test = pd.read_csv(test_path, sep=r"\s+", header=None, names=config.CMAPSS_COLUMNS)
    rul = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["RUL"])

    print(f"[LOAD] Train: {train.shape}, Test: {test.shape}, RUL entries: {len(rul)}")
    return train, test, rul


def compute_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Remaining Useful Life, capped at RUL_CAP."""
    df = df.copy()
    max_cycles = df.groupby("unit_id")["time_cycles"].max().reset_index()
    max_cycles.columns = ["unit_id", "max_cycle"]
    df = df.merge(max_cycles, on="unit_id")
    df["RUL"] = df["max_cycle"] - df["time_cycles"]
    df["RUL"] = df["RUL"].clip(upper=config.RUL_CAP)
    df.drop("max_cycle", axis=1, inplace=True)
    return df


def drop_constant_sensors(df: pd.DataFrame) -> pd.DataFrame:
    """Remove near-constant sensors that carry no degradation signal."""
    cols_to_drop = [c for c in config.DROP_SENSORS if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    print(f"[DROP] Removed {len(cols_to_drop)} near-constant sensors: {cols_to_drop}")
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling mean and std for sensor columns within each engine."""
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    new_cols = {}

    for col in sensor_cols:
        grouped = df.groupby("unit_id")[col]
        new_cols[f"{col}_roll_mean"] = grouped.transform(
            lambda x: x.rolling(config.ROLLING_WINDOW, min_periods=1).mean()
        )
        new_cols[f"{col}_roll_std"] = grouped.transform(
            lambda x: x.rolling(config.ROLLING_WINDOW, min_periods=1).std().fillna(0)
        )

    result = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    print(f"[FEAT] Added {len(new_cols)} rolling features")
    return result


def normalize_sensors(train_df: pd.DataFrame, test_df: pd.DataFrame = None):
    """MinMax-scale sensor and rolling columns."""
    sensor_cols = [c for c in train_df.columns
                   if c.startswith("sensor_") or c.startswith("op_setting_")]

    scaler = MinMaxScaler()
    train_df = train_df.copy()
    train_df[sensor_cols] = scaler.fit_transform(train_df[sensor_cols])

    if test_df is not None:
        test_df = test_df.copy()
        test_df[sensor_cols] = scaler.transform(test_df[sensor_cols])
        return train_df, test_df, scaler

    return train_df, scaler


def split_by_engine(df: pd.DataFrame, val_ratio: float = 0.2):
    """Split into train/val by engine unit (no data leakage across engines)."""
    np.random.seed(config.SEED)
    engines = df["unit_id"].unique()
    np.random.shuffle(engines)

    split_idx = int(len(engines) * (1 - val_ratio))
    train_engines = engines[:split_idx]
    val_engines = engines[split_idx:]

    train = df[df["unit_id"].isin(train_engines)].copy()
    val = df[df["unit_id"].isin(val_engines)].copy()

    print(f"[SPLIT] Train engines: {len(train_engines)}, Val engines: {len(val_engines)}")
    print(f"        Train rows: {len(train)}, Val rows: {len(val)}")
    return train, val


def get_feature_columns(df: pd.DataFrame):
    """Return list of feature columns (excluding identifiers and target)."""
    exclude = {"unit_id", "time_cycles", "RUL"}
    return [c for c in df.columns if c not in exclude]


def run_preprocessing():
    """Full preprocessing pipeline. Returns processed dataframes."""
    config.ensure_dirs()
    print("=" * 60)
    print("  C-MAPSS FD001 Preprocessing Pipeline")
    print("=" * 60)

    # 1. Load
    train_raw, test_raw, rul_true = load_raw_data()

    # 2. RUL labels for training data
    train_rul = compute_rul(train_raw)

    # 3. Drop near-constant sensors
    train_clean = drop_constant_sensors(train_rul)
    test_clean = drop_constant_sensors(test_raw)

    # 4. Rolling features
    train_feat = add_rolling_features(train_clean)
    test_feat = add_rolling_features(test_clean)

    # 5. Normalize
    train_norm, test_norm, scaler = normalize_sensors(train_feat, test_feat)

    # 6. Split training data
    train_split, val_split = split_by_engine(train_norm)

    # 7. Save processed data
    train_split.to_csv(os.path.join(config.PROCESSED_DATA_DIR, "train.csv"), index=False)
    val_split.to_csv(os.path.join(config.PROCESSED_DATA_DIR, "val.csv"), index=False)
    test_norm.to_csv(os.path.join(config.PROCESSED_DATA_DIR, "test.csv"), index=False)
    rul_true.to_csv(os.path.join(config.PROCESSED_DATA_DIR, "rul_true.csv"), index=False)

    feature_cols = get_feature_columns(train_split)
    print(f"\n[DONE] {len(feature_cols)} features saved to {config.PROCESSED_DATA_DIR}")
    print(f"       Features: {feature_cols[:5]} ... ({len(feature_cols)} total)")

    return train_split, val_split, test_norm, rul_true, feature_cols


if __name__ == "__main__":
    run_preprocessing()
