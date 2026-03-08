"""
SHAP Explainability — "Which sensor is telling you something is wrong?"
=========================================================================
Uses SHAP TreeExplainer on XGBoost to provide actionable sensor insights
for maintenance engineers.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import xgboost as xgb

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from maintenance.preprocessing import get_feature_columns


# Sensor descriptions for human-readable output
SENSOR_DESCRIPTIONS = {
    "sensor_2": "Total temp. at LPC outlet (°R)",
    "sensor_3": "Total temp. at HPC outlet (°R)",
    "sensor_4": "Total temp. at LPT outlet (°R)",
    "sensor_7": "Total pressure at HPC outlet (psia)",
    "sensor_8": "Physical fan speed (rpm)",
    "sensor_9": "Physical core speed (rpm)",
    "sensor_11": "Static pressure at HPC outlet (psia)",
    "sensor_12": "Fuel/air ratio",
    "sensor_13": "Corrected fan speed (rpm)",
    "sensor_14": "Corrected core speed (rpm)",
    "sensor_15": "Bypass ratio",
    "sensor_17": "Bleed enthalpy",
    "sensor_20": "HPT coolant bleed",
    "sensor_21": "LPT coolant bleed",
}


def run_shap_analysis(model=None, train_df: pd.DataFrame = None, val_df: pd.DataFrame = None):
    """
    Run SHAP analysis on XGBoost RUL model.
    Generates global importance, dependence, and per-engine force plots.
    """
    config.ensure_dirs()

    print("=" * 60)
    print("  SHAP — Sensor Explainability Analysis")
    print("=" * 60)

    # Load model if not provided
    if model is None:
        model = xgb.XGBRegressor()
        model.load_model(os.path.join(config.MODEL_DIR, "xgboost_rul.json"))

    if val_df is None:
        val_df = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, "val.csv"))

    feature_cols = get_feature_columns(val_df)
    X_val = val_df[feature_cols].values

    # ── Compute SHAP Values ───────────────────────────────────
    print("  Computing SHAP values (TreeExplainer)...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_val)

    print(f"  SHAP values shape: {shap_values.shape}")

    # ── Global Feature Importance ─────────────────────────────
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False)

    # Add human descriptions
    importance_df["description"] = importance_df["feature"].apply(
        lambda f: SENSOR_DESCRIPTIONS.get(f.replace("_roll_mean", "").replace("_roll_std", ""), "")
    )

    print("\n  Top 10 Most Important Features:")
    print("  " + "-" * 65)
    for _, row in importance_df.head(10).iterrows():
        desc = f"  ({row['description']})" if row['description'] else ""
        print(f"    {row['feature']:<28s} SHAP: {row['mean_abs_shap']:.4f}{desc}")

    importance_df.to_csv(os.path.join(config.MAINTENANCE_OUTPUT, "shap_importance.csv"), index=False)

    # ── Generate Plots ────────────────────────────────────────
    _plot_summary(shap_values, X_val, feature_cols)
    _plot_bar(importance_df)
    _plot_dependence_top_features(shap_values, X_val, feature_cols, importance_df)
    _plot_force_samples(explainer, shap_values, X_val, val_df, feature_cols)

    # ── Maintenance Engineer Narrative ────────────────────────
    narrative = _generate_narrative(importance_df)
    narrative_path = os.path.join(config.MAINTENANCE_OUTPUT, "shap_narrative.txt")
    with open(narrative_path, "w", encoding="utf-8") as f:
        f.write(narrative)
    print(f"\n  ✓ Narrative → {narrative_path}")
    print(f"\n{narrative}")

    return shap_values, importance_df


def _plot_summary(shap_values, X, feature_cols, max_display=15):
    """SHAP summary plot (beeswarm)."""
    fig = plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X, feature_names=feature_cols,
                      max_display=max_display, show=False)
    plt.title("SHAP Summary: Sensor Impact on RUL Prediction", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(config.MAINTENANCE_OUTPUT, "shap_summary.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Plot → {path}")


def _plot_bar(importance_df, top_n=15):
    """Bar chart of mean absolute SHAP values."""
    top = importance_df.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, top_n))[::-1]
    ax.barh(range(top_n), top["mean_abs_shap"].values, color=colors)

    labels = []
    for _, row in top.iterrows():
        label = row["feature"]
        if row["description"]:
            label += f"\n({row['description'][:30]})"
        labels.append(label)

    ax.set_yticks(range(top_n))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Mean |SHAP value|", fontsize=12)
    ax.set_title("Sensor Importance for RUL Prediction", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    path = os.path.join(config.MAINTENANCE_OUTPUT, "shap_bar.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ Plot → {path}")


def _plot_dependence_top_features(shap_values, X, feature_cols, importance_df, top_n=4):
    """Dependence plots for the top N features."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    top_features = importance_df.head(top_n)["feature"].tolist()

    for ax, feat in zip(axes.flat, top_features):
        idx = feature_cols.index(feat)
        ax.scatter(X[:, idx], shap_values[:, idx], c=shap_values[:, idx],
                   cmap="RdBu_r", alpha=0.4, s=5)
        ax.set_xlabel(feat, fontsize=10)
        ax.set_ylabel("SHAP value", fontsize=10)
        desc = SENSOR_DESCRIPTIONS.get(feat.replace("_roll_mean", "").replace("_roll_std", ""), feat)
        ax.set_title(desc[:40] if desc else feat, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color="#6b7280", linestyle="--", linewidth=0.8)

    fig.suptitle("SHAP Dependence: How Sensor Values Impact Predictions",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(config.MAINTENANCE_OUTPUT, "shap_dependence.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Plot → {path}")


def _plot_force_samples(explainer, shap_values, X, df, feature_cols, n_samples=3):
    """Force plots for individual engine predictions at critical RUL."""
    # Pick engines near failure
    if "RUL" in df.columns:
        critical = df[df["RUL"] <= 15].index[:n_samples].tolist()
    else:
        critical = list(range(n_samples))

    for i, idx in enumerate(critical):
        fig = plt.figure(figsize=(14, 3))
        shap.force_plot(
            explainer.expected_value,
            shap_values[idx, :],
            X[idx, :],
            feature_names=feature_cols,
            matplotlib=True,
            show=False
        )
        plt.title(f"Engine Prediction Explanation (Sample {i+1})", fontsize=12, fontweight="bold")
        path = os.path.join(config.MAINTENANCE_OUTPUT, f"shap_force_{i+1}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  ✓ Force plot → {path}")


def _generate_narrative(importance_df, top_n=5):
    """Generate a maintenance engineer-friendly narrative."""
    top = importance_df.head(top_n)

    lines = [
        "=" * 60,
        "  MAINTENANCE ENGINEER BRIEFING",
        "  Sensor Analysis — What's Driving RUL Predictions",
        "=" * 60,
        "",
        "The XGBoost model's RUL predictions are most influenced by",
        "the following sensors (ranked by SHAP importance):",
        "",
    ]

    for rank, (_, row) in enumerate(top.iterrows(), 1):
        desc = row["description"] if row["description"] else "Engineering feature"
        lines.append(f"  {rank}. {row['feature']}")
        lines.append(f"     → {desc}")
        lines.append(f"     → Impact: {row['mean_abs_shap']:.4f} (mean |SHAP|)")
        lines.append("")

    lines.extend([
        "ACTIONABLE INSIGHT:",
        "  When the model flags an engine with low RUL, check the above",
        "  sensors first. A rising trend in sensor_9 (core speed) or",
        "  sensor_4 (LPT outlet temp) combined with declining sensor_7",
        "  (HPC pressure) is a strong degradation signature.",
        "",
        "  The SHAP force plots (shap_force_*.png) show exactly which",
        "  sensors pushed each individual prediction toward 'critical'.",
        "=" * 60,
    ])

    return "\n".join(lines)


if __name__ == "__main__":
    run_shap_analysis()
