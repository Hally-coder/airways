"""
XGBoost — Remaining Useful Life Prediction
============================================
Tree-based RUL regression on tabular engineered features.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from maintenance.preprocessing import get_feature_columns


def asymmetric_score(y_true, y_pred):
    """
    Asymmetric scoring: penalizes late predictions (under-estimating RUL)
    more heavily than early predictions. Simulates real-world cost where
    missing a failure is far more expensive than premature maintenance.
    """
    diff = y_pred - y_true
    scores = np.where(diff < 0,
                      np.exp(-diff / 13) - 1,    # late: exponential penalty
                      np.exp(diff / 10) - 1)      # early: gentler penalty
    return np.sum(scores)


def train_xgboost(train_df: pd.DataFrame = None, val_df: pd.DataFrame = None):
    """Train XGBoost RUL regressor and evaluate."""
    config.ensure_dirs()

    if train_df is None:
        train_df = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, "train.csv"))
    if val_df is None:
        val_df = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, "val.csv"))

    feature_cols = get_feature_columns(train_df)

    X_train = train_df[feature_cols].values
    y_train = train_df["RUL"].values
    X_val = val_df[feature_cols].values
    y_val = val_df["RUL"].values

    print("=" * 60)
    print("  XGBoost - RUL Prediction")
    print("=" * 60)
    print(f"  Train: {X_train.shape}, Val: {X_val.shape}")
    print(f"  Features: {len(feature_cols)}")

    # ── Train ─────────────────────────────────────────────────
    model = xgb.XGBRegressor(**config.XGB_PARAMS)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=20,
    )

    # ── Predict & Evaluate ────────────────────────────────────
    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)

    metrics = {
        "train_rmse": float(np.sqrt(mean_squared_error(y_train, y_pred_train))),
        "val_rmse": float(np.sqrt(mean_squared_error(y_val, y_pred_val))),
        "train_mae": float(mean_absolute_error(y_train, y_pred_train)),
        "val_mae": float(mean_absolute_error(y_val, y_pred_val)),
        "train_r2": float(r2_score(y_train, y_pred_train)),
        "val_r2": float(r2_score(y_val, y_pred_val)),
        "val_asym_score": float(asymmetric_score(y_val, y_pred_val)),
    }

    print(f"\n  Results:")
    print(f"    Train RMSE: {metrics['train_rmse']:.2f}  |  Val RMSE: {metrics['val_rmse']:.2f}")
    print(f"    Train MAE:  {metrics['train_mae']:.2f}  |  Val MAE:  {metrics['val_mae']:.2f}")
    print(f"    Train R2:   {metrics['train_r2']:.4f}  |  Val R2:   {metrics['val_r2']:.4f}")
    print(f"    Asymmetric Score: {metrics['val_asym_score']:.0f}")

    # ── Save Model & Results ──────────────────────────────────
    model_path = os.path.join(config.MODEL_DIR, "xgboost_rul.json")
    model.save_model(model_path)
    print(f"\n  [OK] Model -> {model_path}")

    metrics_path = os.path.join(config.MAINTENANCE_OUTPUT, "xgboost_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Save predictions for comparison
    val_results = val_df[["unit_id", "time_cycles", "RUL"]].copy()
    val_results["predicted_RUL"] = y_pred_val
    val_results["error"] = y_pred_val - y_val
    results_path = os.path.join(config.MAINTENANCE_OUTPUT, "xgboost_predictions.csv")
    val_results.to_csv(results_path, index=False)

    # ── Plots ─────────────────────────────────────────────────
    _plot_predictions(y_val, y_pred_val)
    _plot_error_distribution(y_val, y_pred_val)
    _plot_feature_importance(model, feature_cols)

    return model, metrics, feature_cols


def _plot_predictions(y_true, y_pred):
    """Scatter plot: predicted vs actual RUL."""
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(y_true, y_pred, c="#3b82f6", alpha=0.3, s=8)
    lims = [0, config.RUL_CAP + 10]
    ax.plot(lims, lims, "--", c="#ef4444", linewidth=2, label="Perfect prediction")

    ax.set_xlabel("Actual RUL", fontsize=12)
    ax.set_ylabel("Predicted RUL", fontsize=12)
    ax.set_title("XGBoost: Predicted vs Actual RUL", fontsize=14, fontweight="bold")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")

    plt.tight_layout()
    path = os.path.join(config.MAINTENANCE_OUTPUT, "xgboost_pred_vs_actual.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [OK] Plot -> {path}")


def _plot_error_distribution(y_true, y_pred):
    """Distribution of prediction errors."""
    errors = y_pred - y_true

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(errors, bins=60, color="#8b5cf6", alpha=0.7, edgecolor="#6d28d9")
    ax.axvline(x=0, color="#ef4444", linestyle="--", linewidth=2)
    ax.axvline(x=np.mean(errors), color="#f59e0b", linestyle="-", linewidth=2,
               label=f"Mean error: {np.mean(errors):.1f}")

    ax.set_xlabel("Prediction Error (pred - actual)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("XGBoost: Error Distribution", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(config.MAINTENANCE_OUTPUT, "xgboost_error_dist.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [OK] Plot -> {path}")


def _plot_feature_importance(model, feature_cols, top_n=15):
    """Bar chart of top feature importances."""
    importance = model.feature_importances_
    idx = np.argsort(importance)[-top_n:]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(range(top_n), importance[idx], color="#10b981", alpha=0.8)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_cols[i] for i in idx], fontsize=10)
    ax.set_xlabel("Feature Importance (gain)", fontsize=12)
    ax.set_title("XGBoost: Top Feature Importances", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    path = os.path.join(config.MAINTENANCE_OUTPUT, "xgboost_feature_importance.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [OK] Plot -> {path}")


if __name__ == "__main__":
    train_xgboost()
