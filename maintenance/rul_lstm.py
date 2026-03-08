"""
LSTM — Sequential RUL Prediction
==================================
Deep learning model exploiting temporal patterns in sensor data.
Uses sliding windows per engine for sequence-to-one prediction.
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from maintenance.preprocessing import get_feature_columns


def create_sequences(df: pd.DataFrame, feature_cols: list, seq_len: int):
    """
    Create sliding window sequences per engine.
    For each engine, slides a window of seq_len cycles and uses
    the RUL at the last timestep as the target.
    """
    X, y = [], []
    for uid in df["unit_id"].unique():
        engine = df[df["unit_id"] == uid].sort_values("time_cycles")
        features = engine[feature_cols].values
        rul = engine["RUL"].values

        for i in range(len(features) - seq_len + 1):
            X.append(features[i:i + seq_len])
            y.append(rul[i + seq_len - 1])

    return np.array(X), np.array(y)


def build_lstm_model(n_features: int, seq_len: int):
    """Build 2-layer LSTM with dropout."""
    # Lazy import to avoid TF loading unless needed
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential([
        layers.LSTM(config.LSTM_UNITS_1, return_sequences=True,
                    input_shape=(seq_len, n_features)),
        layers.Dropout(config.LSTM_DROPOUT),
        layers.LSTM(config.LSTM_UNITS_2, return_sequences=False),
        layers.Dropout(config.LSTM_DROPOUT),
        layers.Dense(32, activation="relu"),
        layers.Dense(1)
    ])

    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss="mse", metrics=["mae"])
    return model


def train_lstm(train_df: pd.DataFrame = None, val_df: pd.DataFrame = None):
    """Train LSTM RUL model and evaluate."""
    import tensorflow as tf
    from tensorflow import keras

    config.ensure_dirs()
    tf.random.set_seed(config.SEED)

    if train_df is None:
        train_df = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, "train.csv"))
    if val_df is None:
        val_df = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, "val.csv"))

    feature_cols = get_feature_columns(train_df)

    print("=" * 60)
    print("  LSTM — Sequential RUL Prediction")
    print("=" * 60)

    # ── Create Sequences ──────────────────────────────────────
    print(f"  Creating {config.SEQUENCE_LENGTH}-step sequences...")
    X_train, y_train = create_sequences(train_df, feature_cols, config.SEQUENCE_LENGTH)
    X_val, y_val = create_sequences(val_df, feature_cols, config.SEQUENCE_LENGTH)

    print(f"  Train sequences: {X_train.shape}")
    print(f"  Val sequences:   {X_val.shape}")

    # ── Build & Train ─────────────────────────────────────────
    model = build_lstm_model(len(feature_cols), config.SEQUENCE_LENGTH)
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.LSTM_PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config.LSTM_EPOCHS,
        batch_size=config.LSTM_BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    # ── Evaluate ──────────────────────────────────────────────
    y_pred_train = model.predict(X_train, verbose=0).flatten()
    y_pred_val = model.predict(X_val, verbose=0).flatten()

    metrics = {
        "train_rmse": float(np.sqrt(mean_squared_error(y_train, y_pred_train))),
        "val_rmse": float(np.sqrt(mean_squared_error(y_val, y_pred_val))),
        "train_mae": float(mean_absolute_error(y_train, y_pred_train)),
        "val_mae": float(mean_absolute_error(y_val, y_pred_val)),
        "train_r2": float(r2_score(y_train, y_pred_train)),
        "val_r2": float(r2_score(y_val, y_pred_val)),
        "epochs_trained": len(history.history["loss"]),
    }

    print(f"\n  Results:")
    print(f"    Train RMSE: {metrics['train_rmse']:.2f}  |  Val RMSE: {metrics['val_rmse']:.2f}")
    print(f"    Train MAE:  {metrics['train_mae']:.2f}  |  Val MAE:  {metrics['val_mae']:.2f}")
    print(f"    Train R²:   {metrics['train_r2']:.4f}  |  Val R²:   {metrics['val_r2']:.4f}")
    print(f"    Epochs: {metrics['epochs_trained']}")

    # ── Save ──────────────────────────────────────────────────
    model_path = os.path.join(config.MODEL_DIR, "lstm_rul.keras")
    model.save(model_path)
    print(f"\n  ✓ Model → {model_path}")

    metrics_path = os.path.join(config.MAINTENANCE_OUTPUT, "lstm_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Save predictions
    val_results = pd.DataFrame({
        "actual_RUL": y_val,
        "predicted_RUL": y_pred_val,
        "error": y_pred_val - y_val,
    })
    val_results.to_csv(os.path.join(config.MAINTENANCE_OUTPUT, "lstm_predictions.csv"), index=False)

    # ── Plots ─────────────────────────────────────────────────
    _plot_training_history(history)
    _plot_predictions(y_val, y_pred_val)
    _plot_error_distribution(y_val, y_pred_val)

    return model, metrics, history


def _plot_training_history(history):
    """Training and validation loss curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history.history["loss"], label="Train", color="#3b82f6", linewidth=2)
    ax1.plot(history.history["val_loss"], label="Validation", color="#ef4444", linewidth=2)
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss (MSE)", fontsize=12)
    ax1.set_title("Training Loss", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    ax2.plot(history.history["mae"], label="Train", color="#3b82f6", linewidth=2)
    ax2.plot(history.history["val_mae"], label="Validation", color="#ef4444", linewidth=2)
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("MAE", fontsize=12)
    ax2.set_title("Training MAE", fontsize=14, fontweight="bold")
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(config.MAINTENANCE_OUTPUT, "lstm_training_history.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ Plot → {path}")


def _plot_predictions(y_true, y_pred):
    """Predicted vs actual RUL scatter."""
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(y_true, y_pred, c="#8b5cf6", alpha=0.3, s=8)
    lims = [0, config.RUL_CAP + 10]
    ax.plot(lims, lims, "--", c="#ef4444", linewidth=2, label="Perfect prediction")

    ax.set_xlabel("Actual RUL", fontsize=12)
    ax.set_ylabel("Predicted RUL", fontsize=12)
    ax.set_title("LSTM: Predicted vs Actual RUL", fontsize=14, fontweight="bold")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")

    plt.tight_layout()
    path = os.path.join(config.MAINTENANCE_OUTPUT, "lstm_pred_vs_actual.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ Plot → {path}")


def _plot_error_distribution(y_true, y_pred):
    """Error distribution histogram."""
    errors = y_pred - y_true

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(errors, bins=60, color="#f59e0b", alpha=0.7, edgecolor="#d97706")
    ax.axvline(x=0, color="#ef4444", linestyle="--", linewidth=2)
    ax.axvline(x=np.mean(errors), color="#8b5cf6", linestyle="-", linewidth=2,
               label=f"Mean error: {np.mean(errors):.1f}")

    ax.set_xlabel("Prediction Error (pred - actual)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("LSTM: Error Distribution", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(config.MAINTENANCE_OUTPUT, "lstm_error_dist.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ Plot → {path}")


if __name__ == "__main__":
    train_lstm()
