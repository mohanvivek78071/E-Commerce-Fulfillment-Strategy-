"""
generate_data.py
-----------------
Generates a realistic synthetic e-commerce fulfillment operations dataset:
orders, inventory, product catalog, regions, fulfillment performance,
returns, promotions, and warehouse capacity.

Run:
    python data/generate_data.py

Outputs CSVs into data/raw/
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

OUT_DIR = os.path.join(os.path.dirname(__file__), "raw")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Reference dimensions
# ---------------------------------------------------------------------------

REGIONS = ["North", "South", "East", "West", "Central"]

CATEGORIES = {
    "Electronics": ["Smartphone", "Laptop", "Headphones", "Smartwatch", "Tablet"],
    "Apparel": ["T-Shirt", "Jeans", "Jacket", "Sneakers", "Dress"],
    "Home & Kitchen": ["Blender", "Cookware Set", "Vacuum Cleaner", "Air Fryer", "Bedding Set"],
    "Beauty": ["Skincare Kit", "Perfume", "Hair Dryer", "Makeup Set", "Trimmer"],
    "Sports": ["Yoga Mat", "Dumbbells", "Cycling Helmet", "Running Shoes", "Tent"],
}

N_PRODUCTS = 60
N_WAREHOUSES = len(REGIONS)  # one primary warehouse per region
N_DAYS = 365  # one year of daily history
START_DATE = datetime(2024, 1, 1)

# ---------------------------------------------------------------------------
# Product catalog
# ---------------------------------------------------------------------------

products = []
pid = 1000
for category, items in CATEGORIES.items():
    for item in items:
        for variant in range(1, (N_PRODUCTS // (len(CATEGORIES) * len(items))) + 2):
            if len(products) >= N_PRODUCTS:
                break
            base_price = {
                "Electronics": np.random.uniform(1500, 60000),
                "Apparel": np.random.uniform(400, 4000),
                "Home & Kitchen": np.random.uniform(800, 15000),
                "Beauty": np.random.uniform(200, 3500),
                "Sports": np.random.uniform(300, 8000),
            }[category]
            products.append({
                "product_id": f"P{pid}",
                "product_name": f"{item} {variant}",
                "category": category,
                "unit_cost": round(base_price * 0.6, 2),
                "unit_price": round(base_price, 2),
                "weight_kg": round(np.random.uniform(0.1, 12), 2),
            })
            pid += 1
products_df = pd.DataFrame(products).head(N_PRODUCTS)

# ---------------------------------------------------------------------------
# Warehouses / capacity (one per region, daily capacity in units)
# ---------------------------------------------------------------------------

warehouses = []
for region in REGIONS:
    warehouses.append({
        "region": region,
        "warehouse_id": f"WH-{region[:3].upper()}",
        "daily_capacity_units": np.random.randint(1200, 2600),
        "storage_capacity_units": np.random.randint(40000, 90000),
    })
warehouses_df = pd.DataFrame(warehouses)

# ---------------------------------------------------------------------------
# Promotions calendar (random campaigns through the two years)
# ---------------------------------------------------------------------------

promo_rows = []
n_promos = 24
for i in range(n_promos):
    start_offset = np.random.randint(0, N_DAYS - 10)
    duration = np.random.randint(2, 8)
    promo_rows.append({
        "promotion_id": f"PROMO{i+1:03d}",
        "start_date": START_DATE + timedelta(days=int(start_offset)),
        "end_date": START_DATE + timedelta(days=int(start_offset + duration)),
        "discount_pct": np.random.choice([10, 15, 20, 25, 30, 40]),
        "category": np.random.choice(list(CATEGORIES.keys())),
    })
promotions_df = pd.DataFrame(promo_rows)


def is_on_promotion(date, category):
    active = promotions_df[
        (promotions_df.start_date <= date)
        & (promotions_df.end_date >= date)
        & (promotions_df.category == category)
    ]
    if len(active) == 0:
        return 0, 0
    return 1, active.discount_pct.max()


# ---------------------------------------------------------------------------
# Daily demand -> orders (product x region x day), with seasonality,
# weekday effects, promo uplift, and noise
# ---------------------------------------------------------------------------

order_rows = []
order_id = 1

region_weight = {r: w for r, w in zip(REGIONS, np.random.dirichlet(np.ones(len(REGIONS)) * 3))}

for day_offset in range(N_DAYS):
    date = START_DATE + timedelta(days=day_offset)
    day_of_week = date.weekday()  # 0=Mon
    weekday_factor = 1.25 if day_of_week >= 5 else 1.0  # weekend bump
    month = date.month
    # simple yearly seasonality: Oct-Dec festive bump, Jul low
    season_factor = 1.0
    if month in (10, 11, 12):
        season_factor = 1.6
    elif month in (6, 7):
        season_factor = 0.8

    for _, prod in products_df.iterrows():
        base_demand = {
            "Electronics": 4, "Apparel": 6, "Home & Kitchen": 3,
            "Beauty": 5, "Sports": 3,
        }[prod.category]

        promo_flag, discount = is_on_promotion(date, prod.category)
        promo_factor = 1.0 + (discount / 100.0) * 1.8 if promo_flag else 1.0

        for region in REGIONS:
            lam = (
                base_demand
                * weekday_factor
                * season_factor
                * promo_factor
                * region_weight[region] * len(REGIONS)
            )
            units_ordered = np.random.poisson(max(lam, 0.05))
            if units_ordered == 0:
                continue

            # fulfillment time depends on capacity pressure + random ops noise
            base_fulfillment_days = np.random.gamma(shape=2.0, scale=1.1)
            if promo_flag:
                base_fulfillment_days *= 1.35  # promo strain
            fulfillment_days = round(max(base_fulfillment_days, 0.5), 2)

            # stockout chance rises with promo + weekend + festive season
            stockout_prob = 0.02 * promo_factor * weekday_factor * (season_factor > 1.2 and 1.4 or 1.0)
            stockout_flag = np.random.random() < min(stockout_prob, 0.35)
            units_fulfilled = 0 if stockout_flag else units_ordered
            if stockout_flag:
                units_fulfilled = max(0, units_ordered - np.random.randint(1, units_ordered + 1))

            # returns
            return_prob = 0.06 if prod.category == "Apparel" else 0.035
            units_returned = np.random.binomial(units_fulfilled, return_prob) if units_fulfilled > 0 else 0

            order_rows.append({
                "order_id": f"ORD{order_id:07d}",
                "date": date.strftime("%Y-%m-%d"),
                "product_id": prod.product_id,
                "category": prod.category,
                "region": region,
                "units_ordered": int(units_ordered),
                "units_fulfilled": int(units_fulfilled),
                "units_returned": int(units_returned),
                "fulfillment_days": fulfillment_days,
                "on_promotion": promo_flag,
                "discount_pct": int(discount) if promo_flag else 0,
                "unit_price": prod.unit_price,
            })
            order_id += 1

orders_df = pd.DataFrame(order_rows)

# ---------------------------------------------------------------------------
# Inventory snapshot (end-of-period on-hand stock per product x region)
# derived from cumulative ordered vs fulfilled, plus periodic restock
# ---------------------------------------------------------------------------

inv_rows = []
for region in REGIONS:
    for _, prod in products_df.iterrows():
        on_hand = np.random.randint(50, 800)
        reorder_point = int(on_hand * np.random.uniform(0.2, 0.35))
        safety_stock = int(reorder_point * np.random.uniform(0.4, 0.7))
        lead_time_days = np.random.randint(2, 12)
        inv_rows.append({
            "region": region,
            "product_id": prod.product_id,
            "category": prod.category,
            "on_hand_units": on_hand,
            "reorder_point": reorder_point,
            "safety_stock": safety_stock,
            "lead_time_days": lead_time_days,
        })
inventory_df = pd.DataFrame(inv_rows)

# ---------------------------------------------------------------------------
# Save all tables
# ---------------------------------------------------------------------------

products_df.to_csv(os.path.join(OUT_DIR, "products.csv"), index=False)
warehouses_df.to_csv(os.path.join(OUT_DIR, "warehouses.csv"), index=False)
promotions_df.to_csv(os.path.join(OUT_DIR, "promotions.csv"), index=False)
inventory_df.to_csv(os.path.join(OUT_DIR, "inventory.csv"), index=False)
orders_df.to_csv(os.path.join(OUT_DIR, "orders.csv"), index=False)

print(f"Generated {len(orders_df):,} order line records")
print(f"Products: {len(products_df)} | Warehouses: {len(warehouses_df)} | Promotions: {len(promotions_df)}")
print(f"Saved CSVs to: {OUT_DIR}")
