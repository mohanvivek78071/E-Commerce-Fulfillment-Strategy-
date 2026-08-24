"""
risk_indicators.py
-------------------
Derives risk flags for products/regions using forecasted demand,
current inventory levels, and warehouse capacity:

    - Stockout risk:   forecasted demand over lead time > on-hand + safety stock
    - Overstock risk:  on-hand stock far exceeds forecasted near-term demand
    - Fulfillment risk: historical avg fulfillment time trending high
    - Capacity risk:   forecasted regional demand approaches/exceeds
                        warehouse daily capacity

Run (after kpi_analysis.py and demand_forecasting.py have produced their
outputs):
    python src/risk_indicators.py
"""

import os
import numpy as np
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def load_inputs():
    inventory = pd.read_csv(os.path.join(RAW_DIR, "inventory.csv"))
    warehouses = pd.read_csv(os.path.join(RAW_DIR, "warehouses.csv"))
    orders = pd.read_csv(os.path.join(RAW_DIR, "orders.csv"), parse_dates=["date"])

    forward_path = os.path.join(OUT_DIR, "demand_forecast_forward.csv")
    if not os.path.exists(forward_path):
        raise FileNotFoundError(
            "Run demand_forecasting.py first to generate demand_forecast_forward.csv"
        )
    forecast = pd.read_csv(forward_path, parse_dates=["date"])
    return inventory, warehouses, orders, forecast


def stockout_overstock_risk(inventory: pd.DataFrame, forecast: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    # category-level forecast -> approximate per-product share using historical
    # ordered-unit share within (category, region)
    hist_share = (
        orders.groupby(["category", "region", "product_id"]).units_ordered.sum().reset_index()
    )
    cat_region_total = hist_share.groupby(["category", "region"]).units_ordered.transform("sum")
    hist_share["share"] = hist_share.units_ordered / cat_region_total.replace(0, np.nan)

    fc_total = forecast.groupby(["category", "region"]).predicted_units.sum().reset_index()
    fc_total = fc_total.rename(columns={"predicted_units": "forecast_14d_units"})

    merged = hist_share.merge(fc_total, on=["category", "region"], how="left")
    merged["product_forecast_14d"] = (merged.share.fillna(0) * merged.forecast_14d_units.fillna(0)).round(1)

    risk = inventory.merge(
        merged[["product_id", "region", "product_forecast_14d"]], on=["product_id", "region"], how="left"
    )
    risk["product_forecast_14d"] = risk.product_forecast_14d.fillna(0)

    # demand expected during supplier lead time
    risk["expected_demand_during_leadtime"] = (
        risk.product_forecast_14d / 14 * risk.lead_time_days
    ).round(1)

    risk["stockout_risk"] = (
        risk.expected_demand_during_leadtime > (risk.on_hand_units + risk.safety_stock) * 0.9
    )
    risk["overstock_risk"] = (
        risk.on_hand_units > (risk.product_forecast_14d * 2.5 + risk.safety_stock * 3)
    ) & (risk.product_forecast_14d < risk.on_hand_units * 0.15)

    risk["stockout_risk_level"] = np.select(
        [
            risk.expected_demand_during_leadtime > (risk.on_hand_units + risk.safety_stock),
            risk.expected_demand_during_leadtime > (risk.on_hand_units + risk.safety_stock) * 0.8,
        ],
        ["High", "Medium"],
        default="Low",
    )
    return risk


def fulfillment_risk(orders: pd.DataFrame) -> pd.DataFrame:
    orders = orders.copy()
    orders["week"] = orders.date.dt.to_period("W").apply(lambda p: p.start_time)
    weekly = orders.groupby(["region", "week"]).fulfillment_days.mean().reset_index()

    trend = []
    for region, grp in weekly.groupby("region"):
        grp = grp.sort_values("week")
        if len(grp) < 4:
            continue
        recent = grp.tail(4).fulfillment_days.mean()
        prior = grp.head(max(len(grp) - 4, 1)).fulfillment_days.mean()
        pct_change = round(100 * (recent - prior) / prior, 1) if prior else 0
        trend.append({
            "region": region,
            "recent_avg_fulfillment_days": round(recent, 2),
            "prior_avg_fulfillment_days": round(prior, 2),
            "pct_change": pct_change,
            "fulfillment_risk_level": "High" if pct_change > 15 else ("Medium" if pct_change > 5 else "Low"),
        })
    return pd.DataFrame(trend)


def capacity_risk(warehouses: pd.DataFrame, forecast: pd.DataFrame) -> pd.DataFrame:
    fc_region_daily = (
        forecast.groupby(["region", "date"]).predicted_units.sum().reset_index()
    )
    fc_peak = fc_region_daily.groupby("region").predicted_units.max().reset_index()
    fc_peak.columns = ["region", "forecast_peak_daily_units"]
    fc_avg = fc_region_daily.groupby("region").predicted_units.mean().reset_index()
    fc_avg.columns = ["region", "forecast_avg_daily_units"]

    merged = warehouses.merge(fc_peak, on="region").merge(fc_avg, on="region")
    merged["peak_utilization_forecast_pct"] = (
        100 * merged.forecast_peak_daily_units / merged.daily_capacity_units
    ).round(1)
    merged["avg_utilization_forecast_pct"] = (
        100 * merged.forecast_avg_daily_units / merged.daily_capacity_units
    ).round(1)
    merged["capacity_risk_level"] = np.select(
        [merged.peak_utilization_forecast_pct >= 95, merged.peak_utilization_forecast_pct >= 80],
        ["High", "Medium"],
        default="Low",
    )
    return merged


def run_all(save: bool = True):
    inventory, warehouses, orders, forecast = load_inputs()

    stock_risk = stockout_overstock_risk(inventory, forecast, orders)
    fulfill_risk = fulfillment_risk(orders)
    cap_risk = capacity_risk(warehouses, forecast)

    if save:
        stock_risk.to_csv(os.path.join(OUT_DIR, "risk_stockout_overstock.csv"), index=False)
        fulfill_risk.to_csv(os.path.join(OUT_DIR, "risk_fulfillment.csv"), index=False)
        cap_risk.to_csv(os.path.join(OUT_DIR, "risk_capacity.csv"), index=False)

    return {"stock_risk": stock_risk, "fulfillment_risk": fulfill_risk, "capacity_risk": cap_risk}


if __name__ == "__main__":
    results = run_all()
    print("=== Stockout risk summary ===")
    print(results["stock_risk"].stockout_risk_level.value_counts())
    print("\n=== Capacity risk by region ===")
    print(results["capacity_risk"][["region", "peak_utilization_forecast_pct", "capacity_risk_level"]])
    print("\nSaved risk outputs to outputs/")
