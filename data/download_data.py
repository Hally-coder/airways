"""
Download NASA C-MAPSS Turbofan Engine Degradation Dataset (FD001)
=================================================================
Downloads train, test, and RUL files from NASA's Prognostics Data Repository.
Falls back to generating realistic synthetic data if download fails.
"""

import os
import sys
import zipfile
import urllib.request
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


CMAPSS_URL = "https://ti.arc.nasa.gov/c/6/"
KAGGLE_MIRROR = "https://raw.githubusercontent.com/makinarocks/awesome-industrial-machine-datasets/master/data-list.md"


def generate_synthetic_cmapss(output_dir: str, seed: int = 42):
    """
    Generate realistic synthetic C-MAPSS-style data when NASA download
    is unavailable. Replicates the statistical structure of FD001:
    - 100 engines running to failure
    - 26 columns: unit_id, time_cycles, 3 op_settings, 21 sensors
    - Degradation trends in key sensors near end of life
    """
    np.random.seed(seed)
    print("[INFO] Generating synthetic C-MAPSS FD001 data...")

    n_engines = 100
    records = []

    for uid in range(1, n_engines + 1):
        max_cycles = np.random.randint(128, 362)

        for t in range(1, max_cycles + 1):
            # Degradation factor: 0 at start, 1 at failure
            deg = (t / max_cycles) ** 2

            row = {
                "unit_id": uid,
                "time_cycles": t,
                # Operational settings
                "op_setting_1": np.clip(np.random.normal(-0.0007, 0.005), -0.02, 0.02),
                "op_setting_2": np.clip(np.random.normal(-0.0004, 0.0003), -0.001, 0.001),
                "op_setting_3": 100.0,
                # Near-constant sensors (realistic noise)
                "sensor_1": np.random.normal(518.67, 0.15),
                "sensor_5": np.random.normal(14.62, 0.08),
                "sensor_6": np.random.normal(21.61, 0.01),
                "sensor_10": np.random.normal(1.3, 0.01),
                "sensor_16": np.random.normal(0.03, 0.001),
                "sensor_18": np.random.normal(2388, 1),
                "sensor_19": np.random.normal(100, 0.01),
                # Degradation-responsive sensors
                "sensor_2": np.random.normal(642.15 + deg * 12, 0.5),
                "sensor_3": np.random.normal(1589.7 + deg * 40, 1.2),
                "sensor_4": np.random.normal(1400.6 + deg * 60, 3.0),
                "sensor_7": np.random.normal(553.75 - deg * 8, 0.8),
                "sensor_8": np.random.normal(2388.02 + deg * 20, 1.5),
                "sensor_9": np.random.normal(9046.19 + deg * 150, 10),
                "sensor_11": np.random.normal(47.47 + deg * 2, 0.3),
                "sensor_12": np.random.normal(521.66 + deg * 10, 0.8),
                "sensor_13": np.random.normal(2388.02 + deg * 18, 1.2),
                "sensor_14": np.random.normal(8138.62 + deg * 120, 8),
                "sensor_15": np.random.normal(8.4195 + deg * 0.5, 0.03),
                "sensor_17": np.random.normal(392 + deg * 15, 1.0),
                "sensor_20": np.random.normal(38.56 - deg * 3, 0.15),
                "sensor_21": np.random.normal(23.42 + deg * 2, 0.1),
            }
            records.append(row)

    train_df = pd.DataFrame(records)

    # Reorder columns to match C-MAPSS format
    col_order = config.CMAPSS_COLUMNS
    train_df = train_df[col_order]

    # --- Generate test data (truncated before failure) ---
    test_records = []
    rul_values = []

    for uid in range(1, n_engines + 1):
        max_cycles = np.random.randint(128, 362)
        cutoff = np.random.randint(max(1, max_cycles - 130), max_cycles - 10)
        rul_values.append(max_cycles - cutoff)

        for t in range(1, cutoff + 1):
            deg = (t / max_cycles) ** 2
            row = {
                "unit_id": uid,
                "time_cycles": t,
                "op_setting_1": np.clip(np.random.normal(-0.0007, 0.005), -0.02, 0.02),
                "op_setting_2": np.clip(np.random.normal(-0.0004, 0.0003), -0.001, 0.001),
                "op_setting_3": 100.0,
                "sensor_1": np.random.normal(518.67, 0.15),
                "sensor_5": np.random.normal(14.62, 0.08),
                "sensor_6": np.random.normal(21.61, 0.01),
                "sensor_10": np.random.normal(1.3, 0.01),
                "sensor_16": np.random.normal(0.03, 0.001),
                "sensor_18": np.random.normal(2388, 1),
                "sensor_19": np.random.normal(100, 0.01),
                "sensor_2": np.random.normal(642.15 + deg * 12, 0.5),
                "sensor_3": np.random.normal(1589.7 + deg * 40, 1.2),
                "sensor_4": np.random.normal(1400.6 + deg * 60, 3.0),
                "sensor_7": np.random.normal(553.75 - deg * 8, 0.8),
                "sensor_8": np.random.normal(2388.02 + deg * 20, 1.5),
                "sensor_9": np.random.normal(9046.19 + deg * 150, 10),
                "sensor_11": np.random.normal(47.47 + deg * 2, 0.3),
                "sensor_12": np.random.normal(521.66 + deg * 10, 0.8),
                "sensor_13": np.random.normal(2388.02 + deg * 18, 1.2),
                "sensor_14": np.random.normal(8138.62 + deg * 120, 8),
                "sensor_15": np.random.normal(8.4195 + deg * 0.5, 0.03),
                "sensor_17": np.random.normal(392 + deg * 15, 1.0),
                "sensor_20": np.random.normal(38.56 - deg * 3, 0.15),
                "sensor_21": np.random.normal(23.42 + deg * 2, 0.1),
            }
            test_records.append(row)

    test_df = pd.DataFrame(test_records)[col_order]
    rul_df = pd.DataFrame({"RUL": rul_values})

    # Save files (space-separated, no headers, matching C-MAPSS format)
    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(output_dir, "train_FD001.txt")
    test_path = os.path.join(output_dir, "test_FD001.txt")
    rul_path = os.path.join(output_dir, "RUL_FD001.txt")

    train_df.to_csv(train_path, sep=" ", index=False, header=False)
    test_df.to_csv(test_path, sep=" ", index=False, header=False)
    rul_df.to_csv(rul_path, sep=" ", index=False, header=False)

    print(f"  [OK] Train: {len(train_df)} rows, {train_df['unit_id'].nunique()} engines -> {train_path}")
    print(f"  [OK] Test:  {len(test_df)} rows, {test_df['unit_id'].nunique()} engines -> {test_path}")
    print(f"  [OK] RUL:   {len(rul_df)} entries -> {rul_path}")

    return train_path, test_path, rul_path


def download_cmapss(output_dir: str):
    """Attempt to download C-MAPSS data; generate synthetic if unavailable."""
    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(output_dir, "train_FD001.txt")
    if os.path.exists(train_path):
        print(f"[INFO] Data already exists at {train_path}")
        return

    # Try download
    try:
        zip_path = os.path.join(output_dir, "CMAPSSData.zip")
        print(f"[INFO] Downloading C-MAPSS dataset from NASA...")
        urllib.request.urlretrieve(CMAPSS_URL, zip_path)
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(output_dir)
        os.remove(zip_path)
        print(f"  [OK] Downloaded and extracted to {output_dir}")
    except Exception as e:
        print(f"[WARN] Download failed ({e}). Generating synthetic data...")
        generate_synthetic_cmapss(output_dir)


if __name__ == "__main__":
    config.ensure_dirs()
    download_cmapss(config.RAW_DATA_DIR)
