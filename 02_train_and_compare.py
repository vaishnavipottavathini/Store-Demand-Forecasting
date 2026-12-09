"""Step 3: Train a Gradient Boosting demand model and compare it against the Last Week's Sales baseline."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """Return MAE, RMSE, and WAPE."""
    errors = y_true - y_pred
    return {
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt((errors ** 2).mean())),
        "wape": float(np.abs(errors).sum() / y_true.sum() * 100.0),
    }


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create calendar and leak-free lag/rolling features (>= 7 days prior)."""
    out = df.copy()
    out["year"] = out["date"].dt.year
    out["month"] = out["date"].dt.month
    out["day_of_week"] = out["date"].dt.dayofweek
    out["day_of_year"] = out["date"].dt.dayofyear
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    grp = out.groupby(["store", "item"])["sales"]
    out["lag_7"] = grp.shift(7)
    out["lag_14"] = grp.shift(14)
    out["lag_28"] = grp.shift(28)
    out["rolling_mean_7"] = grp.transform(lambda s: s.shift(7).rolling(7).mean())
    out["rolling_mean_28"] = grp.transform(lambda s: s.shift(7).rolling(28).mean())
    return out


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    df = pd.read_csv(base_dir / "train.csv", parse_dates=["date"])
    df = df.sort_values(["store", "item", "date"]).reset_index(drop=True)
    df = add_features(df)

    feature_cols = [
        "store",
        "item",
        "year",
        "month",
        "day_of_week",
        "day_of_year",
        "is_weekend",
        "lag_7",
        "lag_14",
        "lag_28",
        "rolling_mean_7",
        "rolling_mean_28",
    ]

    # Drop early rows without full 35-day lag history
    model_df = df.dropna(subset=feature_cols).copy()

    train_df = model_df[model_df["date"] < "2017-10-01"]
    val_df = model_df[model_df["date"] >= "2017-10-01"].copy()

    model = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.08,
        max_depth=8,
        categorical_features=["store", "item", "month", "day_of_week"],
        random_state=42,
    )
    model.fit(train_df[feature_cols], train_df["sales"])

    val_df["pred_baseline"] = val_df["lag_7"]
    val_df["pred_ml"] = np.clip(model.predict(val_df[feature_cols]), 0, None)

    base_metrics = compute_metrics(val_df["sales"], val_df["pred_baseline"])
    ml_metrics = compute_metrics(val_df["sales"], val_df["pred_ml"])
    mae_improvement = (base_metrics["mae"] - ml_metrics["mae"]) / base_metrics["mae"] * 100.0

    print("=== Model Comparison (Validation: Oct-Dec 2017) ===")
    print(f"Baseline (Last Week) -> MAE: {base_metrics['mae']:.2f} | RMSE: {base_metrics['rmse']:.2f} | WAPE: {base_metrics['wape']:.2f}%")
    print(f"Gradient Boosting ML -> MAE: {ml_metrics['mae']:.2f} | RMSE: {ml_metrics['rmse']:.2f} | WAPE: {ml_metrics['wape']:.2f}%")
    print(f"MAE Improvement      -> {mae_improvement:.1f}% lower error than baseline!")

    # Error analysis: check biggest misses and monthly error breakdown
    val_df["abs_error"] = np.abs(val_df["sales"] - val_df["pred_ml"])
    val_df["month_name"] = val_df["date"].dt.strftime("%Y-%m")
    print("\nError by validation month:")
    print(val_df.groupby("month_name")[["sales", "pred_ml", "abs_error"]].mean().round(2))

    print("\nTop 5 worst single-day misses (to inspect where the model struggles):")
    worst = val_df.sort_values("abs_error", ascending=False).head(5)
    print(worst[["date", "store", "item", "sales", "pred_ml", "abs_error"]].to_string(index=False))

    val_df[["date", "store", "item", "sales", "pred_baseline", "pred_ml", "abs_error"]].to_csv(
        base_dir / "val_predictions.csv", index=False
    )
    print("\nSaved validation predictions to val_predictions.csv")


if __name__ == "__main__":
    main()
