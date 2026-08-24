"""
kpi_analysis.py
----------------
Computes core operational KPIs from the raw orders/inventory/warehouse
tables:

    - Order fulfillment rate
    - Average fulfillment time (days)
    - Return rate
    - Stockout rate (proxy: orders with units_fulfilled < units_ordered)
    - Revenue & lost revenue (from unfulfilled units)
    - Inventory turnover proxy
    - Warehouse capacity utilization

Can be run standalone (writes CSV summaries to outputs/) or imported by
the dashboard / forecasting modules.
"""

import os
import pandas as pd
import numpy as np

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def load_data():
    orders = pd.read_csv(os.path.join(RAW_DIR, "orders.csv"), parse_dates=["date"])
    products = pd.read_csv(os.path.join(RAW_DIR, "products.csv"))
    inventory = pd.read_csv(os.path.join(RAW_DIR, "inventory.csv"))
    warehouses = pd.read_csv(os.path.join(RAW_DIR, "warehouses.csv"))
    promotions = pd.read_csv(
        os.path.join(RAW_DIR, "promotions.csv"), parse_dates=["start_date", "end_date"]
    )
    return orders, products, inventory, warehouses, promotions


def compute_order_level_kpis(orders: pd.DataFrame) -> dict:
    total_ordered = orders.units_ordered.sum()
    total_fulfilled = orders.units_fulfilled.sum()
    total_returned = orders.units_returned.sum()
    revenue = (orders.units_fulfilled * orders.unit_price * (1 - orders.discount_pct / 100)).sum()
    lost_revenue = ((orders.units_ordered - orders.units_fulfilled) * orders.unit_price).sum()

    return {
        "total_units_ordered": int(total_ordered),
        "total_units_fulfilled": int(total_fulfilled),
        "fulfillment_rate_pct": round(100 * total_fulfilled / total_ordered, 2),
        "return_rate_pct": round(100 * total_returned / max(total_fulfilled, 1), 2),
        "avg_fulfillment_days": round(orders.fulfillment_days.mean(), 2),
        "p90_fulfillment_days": round(orders.fulfillment_days.quantile(0.9), 2),
        "stockout_order_rate_pct": round(
            100 * (orders.units_fulfilled < orders.units_ordered).mean(), 2
        ),
        "total_revenue": round(revenue, 2),
        "estimated_lost_revenue": round(lost_revenue, 2),
    }


def kpis_by_region(orders: pd.DataFrame) -> pd.DataFrame:
    g = orders.groupby("region").agg(
        units_ordered=("units_ordered", "sum"),
        units_fulfilled=("units_fulfilled", "sum"),
        units_returned=("units_returned", "sum"),
        avg_fulfillment_days=("fulfillment_days", "mean"),
        orders_count=("order_id", "count"),
    ).reset_index()
    g["fulfillment_rate_pct"] = (100 * g.units_fulfilled / g.units_ordered).round(2)
    g["return_rate_pct"] = (100 * g.units_returned / g.units_fulfilled.replace(0, np.nan)).round(2)
    g["stockout_rate_pct"] = orders.groupby("region").apply(
        lambda d: 100 * (d.units_fulfilled < d.units_ordered).mean()
    ).round(2).values
    return g.sort_values("units_ordered", ascending=False)


def kpis_by_category(orders: pd.DataFrame) -> pd.DataFrame:
    g = orders.groupby("category").agg(
        units_ordered=("units_ordered", "sum"),
        units_fulfilled=("units_fulfilled", "sum"),
        units_returned=("units_returned", "sum"),
        avg_fulfillment_days=("fulfillment_days", "mean"),
    ).reset_index()
    g["fulfillment_rate_pct"] = (100 * g.units_fulfilled / g.units_ordered).round(2)
    g["return_rate_pct"] = (100 * g.units_returned / g.units_fulfilled.replace(0, np.nan)).round(2)
    return g.sort_values("units_ordered", ascending=False)


def kpis_by_product(orders: pd.DataFrame, products: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    g = orders.groupby("product_id").agg(
        units_ordered=("units_ordered", "sum"),
        units_fulfilled=("units_fulfilled", "sum"),
        avg_fulfillment_days=("fulfillment_days", "mean"),
    ).reset_index()
    g["fulfillment_rate_pct"] = (100 * g.units_fulfilled / g.units_ordered).round(2)
    g = g.merge(products[["product_id", "product_name", "category"]], on="product_id")
    return g.sort_values("units_ordered", ascending=False).head(top_n)


def warehouse_capacity_utilization(orders: pd.DataFrame, warehouses: pd.DataFrame) -> pd.DataFrame:
    daily = orders.groupby(["region", "date"]).units_fulfilled.sum().reset_index()
    avg_daily = daily.groupby("region").units_fulfilled.mean().reset_index()
    avg_daily.columns = ["region", "avg_daily_units_fulfilled"]
    merged = warehouses.merge(avg_daily, on="region")
    merged["avg_utilization_pct"] = (
        100 * merged.avg_daily_units_fulfilled / merged.daily_capacity_units
    ).round(2)
    peak = daily.groupby("region").units_fulfilled.max().reset_index()
    peak.columns = ["region", "peak_daily_units_fulfilled"]
    merged = merged.merge(peak, on="region")
    merged["peak_utilization_pct"] = (
        100 * merged.peak_daily_units_fulfilled / merged.daily_capacity_units
    ).round(2)
    return merged


def run_all(save: bool = True):
    orders, products, inventory, warehouses, promotions = load_data()

    overall = compute_order_level_kpis(orders)
    region_kpis = kpis_by_region(orders)
    category_kpis = kpis_by_category(orders)
    product_kpis = kpis_by_product(orders, products)
    capacity_kpis = warehouse_capacity_utilization(orders, warehouses)

    if save:
        pd.DataFrame([overall]).to_csv(os.path.join(OUT_DIR, "kpi_overall.csv"), index=False)
        region_kpis.to_csv(os.path.join(OUT_DIR, "kpi_by_region.csv"), index=False)
        category_kpis.to_csv(os.path.join(OUT_DIR, "kpi_by_category.csv"), index=False)
        product_kpis.to_csv(os.path.join(OUT_DIR, "kpi_top_products.csv"), index=False)
        capacity_kpis.to_csv(os.path.join(OUT_DIR, "kpi_capacity_utilization.csv"), index=False)

    return {
        "overall": overall,
        "by_region": region_kpis,
        "by_category": category_kpis,
        "top_products": product_kpis,
        "capacity": capacity_kpis,
    }


if __name__ == "__main__":
    results = run_all()
    print("=== Overall KPIs ===")
    for k, v in results["overall"].items():
        print(f"  {k}: {v}")
    print("\nSaved KPI summaries to outputs/")
