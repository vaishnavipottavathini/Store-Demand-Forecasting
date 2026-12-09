"""Step 1 & 2: Load store-item sales data and evaluate a simple 'Last Week's Sales' baseline."""

from pathlib import Path
import numpy as np
import pandas as pd


def evaluate_forecast(y_true: pd.Series, y_pred: pd.Series, label: str) -> dict:
    """Compute MAE, RMSE, and WAPE for a forecast."""
    errors = y_true - y_pred
    mae = float(np.abs(errors).mean())
    rmse = float(np.sqrt((errors ** 2).mean()))
    wape = float(np.abs(errors).sum() / y_true.sum() * 100.0)
    print(f"\n--- {label} ---")
    print(f"MAE  (avg units off per day): {mae:.2f}")
    print(f"RMSE (penalizes big misses) : {rmse:.2f}")
    print(f"WAPE (overall % error)      : {wape:.2f}%")
    return {"model": label, "mae": mae, "rmse": rmse, "wape": wape}


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    df = pd.read_csv(base_dir / "train.csv", parse_dates=["date"])
    df = df.sort_values(["store", "item", "date"]).reset_index(drop=True)

    # Simple baseline: predict today's sales = sales from exactly 7 days ago (same store & item)
    df["baseline_last_week"] = df.groupby(["store", "item"])["sales"].shift(7)

    # Hold out the final 3 months (Oct-Dec 2017) to mirror the 3-month forecast task
    val_mask = df["date"] >= "2017-10-01"
    val_df = df.loc[val_mask].copy()

    print(f"Total rows      : {len(df):,}")
    print(f"Validation rows : {len(val_df):,} ({val_df['date'].min().date()} to {val_df['date'].max().date()})")

    evaluate_forecast(
        val_df["sales"],
        val_df["baseline_last_week"],
        "Baseline (Last Week's Sales)",
    )


if __name__ == "__main__":
    main()
