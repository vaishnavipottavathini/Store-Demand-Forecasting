"""Step 4: Generate clean portfolio charts comparing Actual vs. Baseline vs. ML Forecast."""

from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    val_df = pd.read_csv(base_dir / "val_predictions.csv", parse_dates=["date"])

    # Aggregate daily demand across all 10 stores and 50 items
    daily = (
        val_df.groupby("date")[["sales", "pred_baseline", "pred_ml"]]
        .sum()
        .reset_index()
    )

    base_mae = float(np.abs(val_df["sales"] - val_df["pred_baseline"]).mean())
    ml_mae = float(np.abs(val_df["sales"] - val_df["pred_ml"]).mean())
    improvement = (base_mae - ml_mae) / base_mae * 100.0

    # Sample single SKU (Store 1, Item 15) for granular view
    sku = val_df[(val_df["store"] == 1) & (val_df["item"] == 15)].copy()

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#CCCCCC", "axes.linewidth": 0.8})
    fig = plt.figure(figsize=(13, 8.5), dpi=150, facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.25)

    # Panel 1 (Top wide): Total Daily Sales - Actual vs Baseline vs ML
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(daily["date"], daily["sales"], label="Actual Sales", color="#111827", linewidth=2.2)
    ax1.plot(
        daily["date"],
        daily["pred_baseline"],
        label="Baseline (Last Week's Sales)",
        color="#9CA3AF",
        linestyle="--",
        linewidth=1.5,
    )
    ax1.plot(
        daily["date"],
        daily["pred_ml"],
        label="Gradient Boosting ML Forecast",
        color="#2563EB",
        linewidth=2.0,
    )
    ax1.set_title(
        "Total Daily Demand Across All Stores & Items (Oct - Dec 2017)",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("Total Units Sold")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="upper right", ncol=3)

    # Panel 2 (Bottom left): MAE Comparison Bar Chart
    ax2 = fig.add_subplot(gs[1, 0])
    models = ["Baseline\n(Last Week)", "Gradient Boosting\nML Model"]
    maes = [base_mae, ml_mae]
    colors = ["#9CA3AF", "#2563EB"]
    bars = ax2.bar(models, maes, color=colors, width=0.5)
    ax2.set_ylim(0, max(maes) * 1.25)
    ax2.set_ylabel("Mean Absolute Error (Units / Day)")
    ax2.set_title(
        f"Forecast Error Comparison ({improvement:.1f}% Lower MAE)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, val in zip(bars, maes):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.25,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=11,
        )

    # Panel 3 (Bottom right): Single Store-Item Example (Store 1, Item 15)
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(sku["date"], sku["sales"], label="Actual", color="#111827", linewidth=1.8)
    ax3.plot(sku["date"], sku["pred_ml"], label="ML Forecast", color="#2563EB", linewidth=1.6, alpha=0.9)
    ax3.set_title(
        "Item-Level Forecast: Store 1, Item 15",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax3.set_ylabel("Daily Units Sold")
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax3.tick_params(axis="x", rotation=20)
    ax3.grid(axis="y", linestyle=":", alpha=0.5)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(frameon=False, loc="upper right")

    fig.suptitle(
        "Store Item Demand Forecasting — Actual vs. Predicted Performance",
        fontsize=15,
        fontweight="bold",
        y=0.97,
    )

    out_path = base_dir / "forecast_dashboard.png"
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved chart to {out_path}")


if __name__ == "__main__":
    main()
