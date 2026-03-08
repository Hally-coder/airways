"""
Airways — One-Click Full Pipeline Runner
==========================================
Runs all data generation, ML training, and analysis steps.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def run_step(name, func):
    """Run a pipeline step with timing."""
    print(f"\n{'=' * 60}")
    print(f"  > {name}")
    print(f"{'=' * 60}")
    start = time.time()
    try:
        result = func()
        elapsed = time.time() - start
        print(f"  [OK] {name} completed in {elapsed:.1f}s")
        return result
    except Exception as e:
        elapsed = time.time() - start
        print(f"  [FAIL] {name} failed after {elapsed:.1f}s: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    print("=" * 60)
    print("  AIRWAYS - Full Pipeline Runner")
    print("=" * 60)

    config.ensure_dirs()
    total_start = time.time()

    # ── Phase 1: Data Generation ──────────────────────────────
    from data.download_data import download_cmapss
    run_step("Download/Generate C-MAPSS Data", lambda: download_cmapss(config.RAW_DATA_DIR))

    # ── Phase 2: Predictive Maintenance ───────────────────────
    from maintenance.preprocessing import run_preprocessing
    result = run_step("Preprocessing Pipeline", run_preprocessing)

    if result:
        train_df, val_df, test_df, rul_true, feature_cols = result

        from maintenance.anomaly_detection import run_anomaly_detection
        run_step("Anomaly Detection (Isolation Forest)", 
                 lambda: run_anomaly_detection(train_df, val_df))

        from maintenance.rul_xgboost import train_xgboost
        xgb_result = run_step("XGBoost RUL Training", 
                              lambda: train_xgboost(train_df, val_df))

        from maintenance.rul_lstm import train_lstm
        lstm_result = run_step("LSTM RUL Training", 
                               lambda: train_lstm(train_df, val_df))

        if xgb_result and lstm_result:
            from maintenance.model_comparison import run_comparison
            run_step("Model Comparison", run_comparison)

        if xgb_result:
            from maintenance.shap_analysis import run_shap_analysis
            model = xgb_result[0]
            run_step("SHAP Analysis", 
                     lambda: run_shap_analysis(model, None, val_df))

    # ── Phase 3: Passenger Flow ───────────────────────────────
    from passenger_flow.generate_data import generate_all_data
    run_step("Passenger Data Generation", generate_all_data)

    from passenger_flow.simulation import run_both_scenarios
    run_step("Passenger Flow Simulation", run_both_scenarios)

    from passenger_flow.optimization import run_optimization_analysis
    run_step("Optimization Analysis", run_optimization_analysis)

    # ── Done ──────────────────────────────────────────────────
    total_elapsed = time.time() - total_start
    print(f"\n{'=' * 60}")
    print(f"  ALL PIPELINES COMPLETE - {total_elapsed:.1f}s total")
    print(f"{'=' * 60}")
    print(f"\n  Launch dashboard: streamlit run dashboard/app.py")
    print(f"  Open: http://localhost:8501")


if __name__ == "__main__":
    main()
