"""
Model Comparison — XGBoost vs LSTM
====================================
Side-by-side analysis of where each model wins and why.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def load_results():
    """Load metrics and predictions from both models."""
    with open(os.path.join(config.MAINTENANCE_OUTPUT, "xgboost_metrics.json"), encoding="utf-8") as f:
        xgb_metrics = json.load(f)
    with open(os.path.join(config.MAINTENANCE_OUTPUT, "lstm_metrics.json"), encoding="utf-8") as f:
        lstm_metrics = json.load(f)

    xgb_preds = pd.read_csv(os.path.join(config.MAINTENANCE_OUTPUT, "xgboost_predictions.csv"))
    lstm_preds = pd.read_csv(os.path.join(config.MAINTENANCE_OUTPUT, "lstm_predictions.csv"))

    return xgb_metrics, lstm_metrics, xgb_preds, lstm_preds


def run_comparison():
    """Generate comprehensive model comparison analysis."""
    config.ensure_dirs()

    print("=" * 60)
    print("  Model Comparison: XGBoost vs LSTM")
    print("=" * 60)

    xgb_m, lstm_m, xgb_p, lstm_p = load_results()

    # ── Metrics Table ─────────────────────────────────────────
    comparison = {
        "Metric": ["RMSE", "MAE", "R²"],
        "XGBoost": [xgb_m["val_rmse"], xgb_m["val_mae"], xgb_m["val_r2"]],
        "LSTM": [lstm_m["val_rmse"], lstm_m["val_mae"], lstm_m["val_r2"]],
        "Winner": []
    }

    for i in range(3):
        if i < 2:  # RMSE, MAE: lower is better
            winner = "XGBoost" if comparison["XGBoost"][i] < comparison["LSTM"][i] else "LSTM"
        else:  # R²: higher is better
            winner = "XGBoost" if comparison["XGBoost"][i] > comparison["LSTM"][i] else "LSTM"
        comparison["Winner"].append(winner)

    comp_df = pd.DataFrame(comparison)
    print("\n  Validation Metrics:")
    print(comp_df.to_string(index=False))

    # ── Segmented Analysis by RUL Range ───────────────────────
    # Group by actual RUL ranges to see where each model excels
    rul_bins = [0, 25, 50, 75, 100, 125]
    rul_labels = ["0-25\n(Critical)", "26-50\n(Warning)", "51-75\n(Attention)",
                  "76-100\n(Normal)", "101-125\n(Healthy)"]

    xgb_p["rul_range"] = pd.cut(xgb_p["RUL"], bins=rul_bins, labels=rul_labels)
    lstm_p["rul_range"] = pd.cut(lstm_p["actual_RUL"], bins=rul_bins, labels=rul_labels)

    xgb_rmse_by_range = xgb_p.groupby("rul_range", observed=True).apply(
        lambda g: np.sqrt(np.mean(g["error"] ** 2))
    )
    lstm_rmse_by_range = lstm_p.groupby("rul_range", observed=True).apply(
        lambda g: np.sqrt(np.mean(g["error"] ** 2))
    )

    print("\n  RMSE by RUL Range:")
    print(f"  {'Range':<18s} {'XGBoost':>10s} {'LSTM':>10s} {'Better':>10s}")
    print("  " + "-" * 50)
    for label in rul_labels:
        xgb_val = xgb_rmse_by_range.get(label, float("nan"))
        lstm_val = lstm_rmse_by_range.get(label, float("nan"))
        better = "XGBoost" if xgb_val < lstm_val else "LSTM"
        label_print = label.replace("\n", " ")
        print(f"  {label_print:<18s} {xgb_val:>10.2f} {lstm_val:>10.2f} {better:>10s}")

    # ── Plots ─────────────────────────────────────────────────
    _plot_metrics_comparison(xgb_m, lstm_m)
    _plot_rmse_by_range(xgb_rmse_by_range, lstm_rmse_by_range, rul_labels)
    _plot_error_comparison(xgb_p, lstm_p)

    # ── Save comparison summary ───────────────────────────────
    summary = {
        "xgboost": xgb_m,
        "lstm": lstm_m,
        "comparison_table": comparison,
    }
    with open(os.path.join(config.MAINTENANCE_OUTPUT, "model_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\n[SAVED] Comparison → {config.MAINTENANCE_OUTPUT}")
    return summary


def _plot_metrics_comparison(xgb_m, lstm_m):
    """Bar chart comparing key metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    metrics_to_plot = [
        ("RMSE ↓", "val_rmse"),
        ("MAE ↓", "val_mae"),
        ("R² ↑", "val_r2"),
    ]

    colors = ["#3b82f6", "#8b5cf6"]

    for ax, (title, key) in zip(axes, metrics_to_plot):
        vals = [xgb_m[key], lstm_m[key]]
        bars = ax.bar(["XGBoost", "LSTM"], vals, color=colors, alpha=0.85,
                      edgecolor="#1e293b", linewidth=1.5)

        # Annotate bars
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01 * max(vals),
                    f"{val:.3f}", ha="center", va="bottom", fontsize=12, fontweight="bold")

        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle("Model Comparison: XGBoost vs LSTM", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(config.MAINTENANCE_OUTPUT, "model_comparison_metrics.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Plot → {path}")


def _plot_rmse_by_range(xgb_rmse, lstm_rmse, labels):
    """Grouped bar chart showing RMSE by RUL range."""
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(labels))
    width = 0.35

    xgb_vals = [xgb_rmse.get(l, 0) for l in labels]
    lstm_vals = [lstm_rmse.get(l, 0) for l in labels]

    bars1 = ax.bar(x - width / 2, xgb_vals, width, label="XGBoost",
                   color="#3b82f6", alpha=0.85)
    bars2 = ax.bar(x + width / 2, lstm_vals, width, label="LSTM",
                   color="#8b5cf6", alpha=0.85)

    ax.set_xlabel("RUL Range", fontsize=12)
    ax.set_ylabel("RMSE", fontsize=12)
    ax.set_title("Where Each Model Wins: RMSE by RUL Range", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l.replace("\n", " ") for l in labels], fontsize=10)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    path = os.path.join(config.MAINTENANCE_OUTPUT, "model_comparison_by_range.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ Plot → {path}")


def _plot_error_comparison(xgb_p, lstm_p):
    """Overlapping error distributions for both models."""
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.hist(xgb_p["error"], bins=60, alpha=0.55, color="#3b82f6",
            label=f'XGBoost (μ={xgb_p["error"].mean():.1f})', density=True)
    ax.hist(lstm_p["error"], bins=60, alpha=0.55, color="#8b5cf6",
            label=f'LSTM (μ={lstm_p["error"].mean():.1f})', density=True)

    ax.axvline(x=0, color="#ef4444", linestyle="--", linewidth=2)
    ax.set_xlabel("Prediction Error (pred - actual)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Error Distribution Comparison", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(config.MAINTENANCE_OUTPUT, "model_error_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ Plot → {path}")


if __name__ == "__main__":
    run_comparison()
