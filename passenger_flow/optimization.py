"""
Optimization Analysis — Staff Reallocation Impact
===================================================
Quantifies the impact of reallocating check-in counters
to security lanes during the 07:00–09:00 morning peak.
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
from passenger_flow.database import get_connection


def _time_to_minutes(t: str) -> float:
    parts = t.split(":")
    return int(parts[0]) * 60 + int(parts[1])


def run_optimization_analysis():
    """Compare baseline vs optimized scenarios and quantify improvements."""
    config.ensure_dirs()

    conn = get_connection()

    baseline = pd.read_sql(
        "SELECT * FROM simulation_results WHERE scenario='baseline'", conn
    )
    optimized = pd.read_sql(
        "SELECT * FROM simulation_results WHERE scenario='optimized'", conn
    )
    passengers = pd.read_sql("SELECT * FROM passengers", conn)
    flights = pd.read_sql("SELECT * FROM flights", conn)
    conn.close()

    print("=" * 60)
    print("  Optimization Analysis — Staff Reallocation Impact")
    print("=" * 60)

    # ── Merge with passenger/flight data for time analysis ────
    # Add arrival hour for time-based analysis
    for df in [baseline, optimized]:
        if "pax_id" in df.columns and df["pax_id"].notna().any():
            merged = df.merge(passengers[["pax_id", "arrival_time", "flight_id"]],
                              on="pax_id", how="left")
            merged["arrival_hour"] = merged["arrival_time"].apply(
                lambda t: int(t.split(":")[0]) if pd.notna(t) else None
            )
            df["arrival_hour"] = merged["arrival_hour"]
        else:
            df["arrival_hour"] = (df["checkin_start"] // 60).astype(int)

    # ── Overall Comparison ────────────────────────────────────
    results = {}

    for label, df in [("baseline", baseline), ("optimized", optimized)]:
        results[label] = {
            "avg_checkin_wait": float(df["checkin_wait"].mean()),
            "avg_security_wait": float(df["security_wait"].mean()),
            "avg_total_time": float(df["total_time"].mean()),
            "max_security_wait": float(df["security_wait"].max()),
            "p95_security_wait": float(df["security_wait"].quantile(0.95)),
            "missed_flights": int(df["missed_flight"].sum()),
            "total_passengers": len(df),
        }

    print("\n  Overall Metrics:")
    print(f"  {'Metric':<25s} {'Baseline':>10s} {'Optimized':>10s} {'Change':>10s}")
    print("  " + "-" * 58)

    for metric in ["avg_security_wait", "max_security_wait", "p95_security_wait",
                    "avg_checkin_wait", "avg_total_time", "missed_flights"]:
        b = results["baseline"][metric]
        o = results["optimized"][metric]
        if b > 0:
            change_pct = (o - b) / b * 100
        else:
            change_pct = 0
        sign = "↓" if change_pct < 0 else "↑"
        print(f"  {metric:<25s} {b:>10.1f} {o:>10.1f} {sign}{abs(change_pct):>8.1f}%")

    # ── Morning Peak Analysis (07:00-09:00) ───────────────────
    peak_baseline = baseline[baseline["arrival_hour"].isin([7, 8])]
    peak_optimized = optimized[optimized["arrival_hour"].isin([7, 8])]

    if len(peak_baseline) > 0 and len(peak_optimized) > 0:
        peak_reduction = (
            (peak_baseline["security_wait"].mean() - peak_optimized["security_wait"].mean())
            / peak_baseline["security_wait"].mean() * 100
        )
        results["peak_security_wait_reduction_pct"] = float(peak_reduction)

        print(f"\n  ★ MORNING PEAK (07:00–09:00):")
        print(f"    Baseline avg security wait:  {peak_baseline['security_wait'].mean():.1f} min")
        print(f"    Optimized avg security wait: {peak_optimized['security_wait'].mean():.1f} min")
        print(f"    Reduction:                   {peak_reduction:.1f}%")
        print(f"    Passengers affected:         {len(peak_baseline)}")

    # ── Hourly Breakdown ──────────────────────────────────────
    hourly = {}
    for hour in range(4, 23):
        b_hour = baseline[baseline["arrival_hour"] == hour]
        o_hour = optimized[optimized["arrival_hour"] == hour]
        if len(b_hour) > 0:
            hourly[hour] = {
                "baseline_security": float(b_hour["security_wait"].mean()),
                "optimized_security": float(o_hour["security_wait"].mean()) if len(o_hour) > 0 else 0,
                "n_passengers": len(b_hour),
            }

    results["hourly"] = hourly

    # ── Generate Plots ────────────────────────────────────────
    _plot_hourly_comparison(hourly)
    _plot_wait_distribution(baseline, optimized)
    _plot_peak_improvement(peak_baseline, peak_optimized)
    _plot_cumulative_wait(baseline, optimized)

    # ── Save Results ──────────────────────────────────────────
    output_path = os.path.join(config.PASSENGER_OUTPUT, "optimization_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n[SAVED] Results → {output_path}")

    return results


def _plot_hourly_comparison(hourly):
    """Hourly security wait time comparison."""
    hours = sorted(hourly.keys())
    baseline_waits = [hourly[h]["baseline_security"] for h in hours]
    optimized_waits = [hourly[h]["optimized_security"] for h in hours]
    n_pax = [hourly[h]["n_passengers"] for h in hours]

    fig, ax1 = plt.subplots(figsize=(14, 6))

    x = np.arange(len(hours))
    width = 0.35

    bars1 = ax1.bar(x - width / 2, baseline_waits, width, label="Baseline",
                    color="#ef4444", alpha=0.8)
    bars2 = ax1.bar(x + width / 2, optimized_waits, width, label="Optimized",
                    color="#10b981", alpha=0.8)

    # Highlight peak hours
    for i, h in enumerate(hours):
        if h in [7, 8]:
            ax1.axvspan(i - 0.5, i + 0.5, alpha=0.1, color="#f59e0b")

    ax1.set_xlabel("Hour of Day", fontsize=12)
    ax1.set_ylabel("Avg Security Wait (min)", fontsize=12)
    ax1.set_title("Security Wait Times: Baseline vs Optimized", fontsize=14, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{h:02d}:00" for h in hours], rotation=45, fontsize=9)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3, axis="y")

    # Passenger volume as secondary axis
    ax2 = ax1.twinx()
    ax2.plot(x, n_pax, "--", color="#6b7280", alpha=0.5, linewidth=1.5, label="Pax volume")
    ax2.set_ylabel("Passengers", fontsize=10, color="#6b7280")
    ax2.tick_params(axis="y", labelcolor="#6b7280")

    plt.tight_layout()
    path = os.path.join(config.PASSENGER_OUTPUT, "hourly_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ Plot → {path}")


def _plot_wait_distribution(baseline, optimized):
    """Overlapping wait time distributions."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Security wait
    ax1.hist(baseline["security_wait"], bins=50, alpha=0.6, color="#ef4444",
             label="Baseline", density=True)
    ax1.hist(optimized["security_wait"], bins=50, alpha=0.6, color="#10b981",
             label="Optimized", density=True)
    ax1.set_xlabel("Security Wait (min)", fontsize=12)
    ax1.set_ylabel("Density", fontsize=12)
    ax1.set_title("Security Wait Distribution", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Total time
    ax2.hist(baseline["total_time"], bins=50, alpha=0.6, color="#ef4444",
             label="Baseline", density=True)
    ax2.hist(optimized["total_time"], bins=50, alpha=0.6, color="#10b981",
             label="Optimized", density=True)
    ax2.set_xlabel("Total Time (min)", fontsize=12)
    ax2.set_ylabel("Density", fontsize=12)
    ax2.set_title("Total Processing Time Distribution", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(config.PASSENGER_OUTPUT, "wait_distributions.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ Plot → {path}")


def _plot_peak_improvement(peak_baseline, peak_optimized):
    """Before/after for morning peak period."""
    fig, ax = plt.subplots(figsize=(10, 6))

    metrics = ["security_wait", "checkin_wait", "total_time"]
    labels = ["Security Wait", "Check-in Wait", "Total Time"]

    b_vals = [peak_baseline[m].mean() for m in metrics]
    o_vals = [peak_optimized[m].mean() for m in metrics]

    x = np.arange(len(labels))
    width = 0.35

    bars1 = ax.bar(x - width / 2, b_vals, width, label="Baseline",
                   color="#ef4444", alpha=0.85, edgecolor="#b91c1c")
    bars2 = ax.bar(x + width / 2, o_vals, width, label="Optimized",
                   color="#10b981", alpha=0.85, edgecolor="#047857")

    # Annotate with values
    for bar, val in zip(bars1, b_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{val:.1f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    for bar, val in zip(bars2, o_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{val:.1f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylabel("Minutes", fontsize=12)
    ax.set_title("Morning Peak (07:00–09:00): Before vs After Optimization",
                 fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    path = os.path.join(config.PASSENGER_OUTPUT, "peak_improvement.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ Plot → {path}")


def _plot_cumulative_wait(baseline, optimized):
    """Cumulative distribution of security wait times."""
    fig, ax = plt.subplots(figsize=(10, 6))

    for label, df, color in [("Baseline", baseline, "#ef4444"),
                              ("Optimized", optimized, "#10b981")]:
        sorted_waits = np.sort(df["security_wait"].values)
        cumulative = np.arange(1, len(sorted_waits) + 1) / len(sorted_waits) * 100
        ax.plot(sorted_waits, cumulative, color=color, linewidth=2, label=label)

    ax.axhline(y=95, color="#6b7280", linestyle="--", linewidth=1, alpha=0.5)
    ax.text(ax.get_xlim()[1] * 0.7, 96, "95th percentile", fontsize=10, color="#6b7280")

    ax.set_xlabel("Security Wait Time (min)", fontsize=12)
    ax.set_ylabel("Cumulative % of Passengers", fontsize=12)
    ax.set_title("Cumulative Wait Time Distribution", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(config.PASSENGER_OUTPUT, "cumulative_wait.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ Plot → {path}")


if __name__ == "__main__":
    run_optimization_analysis()
