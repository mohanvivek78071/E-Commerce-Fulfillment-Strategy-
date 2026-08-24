"""
demand_forecasting.py
----------------------
Forecasts daily demand (units ordered) per product x region using a
Random Forest regressor trained on calendar, lag, and promotion features.

This is intentionally a classic tabular-ML approach (feature engineering +
tree ensemble) rather than a black-box time series library, so the
pipeline is transparent and easy to extend (e.g., swap in XGBoost/Prophet).

Run:
    python src/demand_forecasting.py
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

FORECAST_HORIZON_DAYS = 14


def load_daily_demand() -> pd.DataFrame:
    orders = pd.read_csv(os.path.join(RAW_DIR, "orders.csv"), parse_dates=["date"])
    daily = (
        orders.groupby(["date", "category", "region"])
        .agg(units_ordered=("units_ordered", "sum"), on_promotion=("on_promotion", "max"))
        .reset_index()
    )
    # ensure every category x region has a row for every date (fill zeros)
    all_dates = pd.date_range(daily.date.min(), daily.date.max(), freq="D")
    cats = daily.category.unique()
    regions = daily.region.unique()
    full_index = pd.MultiIndex.from_product([all_dates, cats, regions], names=["date", "category", "region"])
    daily = (
        daily.set_index(["date", "category", "region"])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )
    return daily


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["category", "region", "date"]).copy()
    df["day_of_week"] = df.date.dt.dayofweek
    df["is_weekend"] = (df.day_of_week >= 5).astype(int)
    df["month"] = df.date.dt.month
    df["day_of_year"] = df.date.dt.dayofyear

    group_cols = ["category", "region"]
    for lag in [1, 7, 14]:
        df[f"lag_{lag}"] = df.groupby(group_cols)["units_ordered"].shift(lag)
    df["rolling_mean_7"] = (
        df.groupby(group_cols)["units_ordered"].shift(1).rolling(7).mean().reset_index(level=[0, 1], drop=True)
        if False else
        df.groupby(group_cols)["units_ordered"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    )
    df["rolling_mean_14"] = df.groupby(group_cols)["units_ordered"].transform(
        lambda s: s.shift(1).rolling(14, min_periods=1).mean()
    )
    df = df.dropna(subset=["lag_1", "lag_7", "lag_14"])

    df = pd.get_dummies(df, columns=["category", "region"], prefix=["cat", "reg"])
    return df


FEATURE_COLS_BASE = [
    "day_of_week", "is_weekend", "month", "day_of_year",
    "lag_1", "lag_7", "lag_14", "rolling_mean_7", "rolling_mean_14", "on_promotion",
]


def train_and_forecast():
    daily = load_daily_demand()
    featured = add_features(daily)

    dummy_cols = [c for c in featured.columns if c.startswith("cat_") or c.startswith("reg_")]
    feature_cols = FEATURE_COLS_BASE + dummy_cols

    cutoff = featured.date.max() - pd.Timedelta(days=FORECAST_HORIZON_DAYS)
    train = featured[featured.date <= cutoff]
    test = featured[featured.date > cutoff]

    X_train, y_train = train[feature_cols], train.units_ordered
    X_test, y_test = test[feature_cols], test.units_ordered

    model = RandomForestRegressor(
        n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)

    preds = np.clip(model.predict(X_test), 0, None)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    test = test.copy()
    test["predicted_units"] = np.round(preds, 1)

    # recover category/region labels from dummy columns for readability
    cat_col = [c for c in dummy_cols if c.startswith("cat_")]
    reg_col = [c for c in dummy_cols if c.startswith("reg_")]
    test["category"] = test[cat_col].idxmax(axis=1).str.replace("cat_", "", regex=False)
    test["region"] = test[reg_col].idxmax(axis=1).str.replace("reg_", "", regex=False)

    result = test[["date", "category", "region", "units_ordered", "predicted_units", "on_promotion"]]
    result = result.rename(columns={"units_ordered": "actual_units"})
    result.to_csv(os.path.join(OUT_DIR, "demand_forecast_backtest.csv"), index=False)

    # feature importance
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    importances.to_csv(os.path.join(OUT_DIR, "forecast_feature_importance.csv"), header=["importance"])

    metrics = {"mae": round(mae, 3), "rmse": round(rmse, 3), "horizon_days": FORECAST_HORIZON_DAYS}
    pd.DataFrame([metrics]).to_csv(os.path.join(OUT_DIR, "forecast_metrics.csv"), index=False)

    # ---- forward forecast: next FORECAST_HORIZON_DAYS beyond available data ----
    forward_rows = []
    last_date = daily.date.max()
    history = daily.copy()

    for step in range(1, FORECAST_HORIZON_DAYS + 1):
        target_date = last_date + pd.Timedelta(days=step)
        feats_frame = add_features(
            pd.concat([
                history,
                pd.DataFrame({
                    "date": [target_date] * (len(history.category.unique()) * len(history.region.unique())),
                    "category": np.repeat(history.category.unique(), len(history.region.unique())),
                    "region": np.tile(history.region.unique(), len(history.category.unique())),
                    "units_ordered": 0,
                    "on_promotion": 0,
                })
            ])
        )
        today_feats = feats_frame[feats_frame.date == target_date]
        if today_feats.empty:
            continue
        X_today = today_feats[feature_cols]
        pred_today = np.clip(model.predict(X_today), 0, None)

        cat_lbl = today_feats[cat_col].idxmax(axis=1).str.replace("cat_", "", regex=False).values
        reg_lbl = today_feats[reg_col].idxmax(axis=1).str.replace("reg_", "", regex=False).values

        step_df = pd.DataFrame({
            "date": target_date, "category": cat_lbl, "region": reg_lbl,
            "predicted_units": np.round(pred_today, 1),
        })
        forward_rows.append(step_df)

        # append predictions to history so next step's lags include them
        append_hist = step_df.rename(columns={"predicted_units": "units_ordered"}).copy()
        append_hist["on_promotion"] = 0
        history = pd.concat([history, append_hist], ignore_index=True)

    forward_forecast = pd.concat(forward_rows, ignore_index=True) if forward_rows else pd.DataFrame()
    forward_forecast.to_csv(os.path.join(OUT_DIR, "demand_forecast_forward.csv"), index=False)

    return {
        "metrics": metrics,
        "backtest": result,
        "forward_forecast": forward_forecast,
        "feature_importance": importances,
        "model": model,
    }


if __name__ == "__main__":
    out = train_and_forecast()
    print("=== Forecast backtest metrics ===")
    print(out["metrics"])
    print("\nTop feature importances:")
    print(out["feature_importance"].head(8))
    print("\nSaved forecast outputs to outputs/")
