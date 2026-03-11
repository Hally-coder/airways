"""
Anomaly Detection — Isolation Forest on Engine Sensor Data
============================================================
Detects anomalous engine cycles that correlate with degradation.
Generates annotated datasets and visualization plots.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from maintenance.preprocessing import get_feature_columns


def run_anomaly_detection(train_df: pd.DataFrame = None, val_df: pd.DataFrame = None):
    """
    Run Isolation Forest anomaly detection on engine sensor data.
    Returns annotated dataframe with anomaly scores and labels.
    """
    config.ensure_dirs()

    if train_df is None:
        train_df = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, "train.csv"))
    if val_df is None:
        val_df = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, "val.csv"))

    full_df = pd.concat([train_df, val_df], ignore_index=True)
    feature_cols = get_feature_columns(full_df)

    print("=" * 60)
    print("  Isolation Forest - Anomaly Detection")
    print("=" * 60)

    # ── Fit Isolation Forest ──────────────────────────────────
    iso_forest = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        max_samples="auto",
        random_state=config.SEED,
        n_jobs=-1,
    )

    X = full_df[feature_cols].values
    iso_forest.fit(X)

    # Anomaly scores (lower = more anomalous)
    full_df["anomaly_score"] = iso_forest.decision_function(X)
    full_df["anomaly_label"] = iso_forest.predict(X)  # -1 = anomaly, 1 = normal

    n_anomalies = (full_df["anomaly_label"] == -1).sum()
    print(f"  Detected {n_anomalies} anomalous cycles ({n_anomalies/len(full_df)*100:.1f}%)")

    # ── Analysis: anomaly score vs RUL ────────────────────────
    if "RUL" in full_df.columns:
        corr = full_df["anomaly_score"].corr(full_df["RUL"])
        print(f"  Correlation(anomaly_score, RUL) = {corr:.3f}")

        # Anomaly rate by RUL bucket
        full_df["rul_bucket"] = pd.cut(full_df["RUL"],
                                       bins=[0, 25, 50, 75, 100, 125],
                                       labels=["0-25", "26-50", "51-75", "76-100", "101-125"])
        anomaly_rates = full_df.groupby("rul_bucket", observed=True).apply(
            lambda g: (g["anomaly_label"] == -1).mean() * 100
        )
        print("\n  Anomaly rate by RUL bucket:")
        for bucket, rate in anomaly_rates.items():
            bar = "#" * int(rate)
            print(f"    RUL {bucket:>8s}: {rate:5.1f}% {bar}")

    # ── Generate Plots ────────────────────────────────────────
    _plot_anomaly_scatter(full_df)
    _plot_anomaly_score_distribution(full_df)
    _plot_engine_timeline(full_df)

    # ── Save annotated data ───────────────────────────────────
    output_path = os.path.join(config.MAINTENANCE_OUTPUT, "anomaly_results.csv")
    full_df.to_csv(output_path, index=False)
    print(f"\n[SAVED] Anomaly results -> {output_path}")

    return full_df, iso_forest


def _plot_anomaly_scatter(df: pd.DataFrame):
    """Scatter plot of anomaly scores across engine lifetime."""
    fig, ax = plt.subplots(figsize=(14, 6))

    normal = df[df["anomaly_label"] == 1]
    anomalous = df[df["anomaly_label"] == -1]

    ax.scatter(normal["RUL"], normal["anomaly_score"],
               c="#3b82f6", alpha=0.3, s=5, label="Normal")
    ax.scatter(anomalous["RUL"], anomalous["anomaly_score"],
               c="#ef4444", alpha=0.6, s=15, label="Anomaly", marker="x")

    ax.set_xlabel("Remaining Useful Life (cycles)", fontsize=12)
    ax.set_ylabel("Anomaly Score", fontsize=12)
    ax.set_title("Isolation Forest: Anomaly Score vs. Engine RUL", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.invert_xaxis()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(config.MAINTENANCE_OUTPUT, "anomaly_scatter.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [OK] Plot -> {path}")


def _plot_anomaly_score_distribution(df: pd.DataFrame):
    """Distribution of anomaly scores for normal vs anomalous."""
    fig, ax = plt.subplots(figsize=(10, 5))

    for label, color, name in [(-1, "#ef4444", "Anomaly"), (1, "#3b82f6", "Normal")]:
        subset = df[df["anomaly_label"] == label]["anomaly_score"]
        ax.hist(subset, bins=50, alpha=0.6, color=color, label=name, density=True)

    ax.set_xlabel("Anomaly Score", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Anomaly Score Distribution", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(config.MAINTENANCE_OUTPUT, "anomaly_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [OK] Plot -> {path}")


def _plot_engine_timeline(df: pd.DataFrame, n_engines: int = 6):
    """Timeline of anomaly detections for sample engines."""
    engines = sorted(df["unit_id"].unique())[:n_engines]

    fig, axes = plt.subplots(n_engines, 1, figsize=(14, 2.5 * n_engines), sharex=False)
    if n_engines == 1:
        axes = [axes]

    for ax, uid in zip(axes, engines):
        eng = df[df["unit_id"] == uid].sort_values("time_cycles")
        colors = ["#ef4444" if a == -1 else "#3b82f6" for a in eng["anomaly_label"]]
        ax.scatter(eng["time_cycles"], eng["anomaly_score"], c=colors, s=8, alpha=0.7)
        ax.set_ylabel("Score", fontsize=9)
        ax.set_title(f"Engine {uid}", fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color="#6b7280", linestyle="--", linewidth=0.8)

    axes[-1].set_xlabel("Cycle", fontsize=12)
    fig.suptitle("Anomaly Detection Timeline per Engine", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()

    path = os.path.join(config.MAINTENANCE_OUTPUT, "anomaly_timeline.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] Plot -> {path}")


if __name__ == "__main__":
    run_anomaly_detection()
