# 📦 E-Commerce Fulfillment Strategy & Operations Optimization

**Excel · Python · Machine Learning · Operations Analytics**

An end-to-end operations analytics project that turns raw e-commerce
operational data (orders, inventory, product categories, regions,
fulfillment time, returns, promotions, and warehouse capacity) into
KPIs, demand forecasts, and risk indicators that support inventory,
capacity, and resource-allocation decisions.

> **Note:** the dataset in this repo is synthetically generated
> (`data/generate_data.py`) so the project can be shared publicly. The
> pipeline, methodology, and dashboard are built exactly as they would
> be for a real operations dataset — swap in real CSVs with the same
> schema and everything downstream keeps working.

---

## What this project does

1. **Structures operational data** across 5 tables — orders, products,
   inventory, warehouses, and promotions — spanning multiple regions,
   product categories, and a full year of daily activity.
2. **Computes operational KPIs**: fulfillment rate, average/p90
   fulfillment time, return rate, stockout order rate, revenue, and
   estimated lost revenue — sliced by region, category, and product.
3. **Forecasts demand** 14 days ahead per product category × region
   using a Random Forest regression model trained on calendar, lag,
   rolling-average, and promotion features.
4. **Flags operational risk**:
   - **Stockout risk** — forecasted demand during supplier lead time
     vs. on-hand stock + safety stock
   - **Overstock risk** — on-hand stock far exceeding near-term
     forecasted demand
   - **Fulfillment risk** — regions where fulfillment time is
     trending up week-over-week
   - **Capacity risk** — regions where forecasted demand approaches
     or exceeds warehouse daily throughput capacity
5. **Presents everything in an interactive Streamlit dashboard** —
   KPI tracking, forecast charts, and a risk-flagged product table —
   for inventory, capacity, and resource-allocation decisions.

---

## Project structure

```
ecommerce-fulfillment-optimization/
├── data/
│   ├── generate_data.py        # synthetic data generator
│   └── raw/                    # generated CSVs (orders, inventory, products, warehouses, promotions)
├── src/
│   ├── kpi_analysis.py         # KPI computation (overall, by region/category/product, capacity)
│   ├── demand_forecasting.py   # Random Forest demand forecasting + backtest
│   └── risk_indicators.py      # stockout / overstock / fulfillment / capacity risk flags
├── dashboard/
│   └── app.py                  # Streamlit management dashboard
├── outputs/                    # generated KPI/forecast/risk CSVs (created by running the pipeline)
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# 1. clone and set up
git clone https://github.com/<your-username>/ecommerce-fulfillment-optimization.git
cd ecommerce-fulfillment-optimization
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt

# 2. generate the dataset (already included in data/raw, but you can regenerate)
python data/generate_data.py

# 3. run the analytics pipeline
python src/kpi_analysis.py
python src/demand_forecasting.py
python src/risk_indicators.py

# 4. launch the dashboard
streamlit run dashboard/app.py
```

The dashboard opens at `http://localhost:8501` with three tabs: **KPIs**,
**Demand Forecast**, and **Risk Indicators**.

---

## Data schema

| Table | Grain | Key fields |
|---|---|---|
| `orders.csv` | order line | date, product_id, category, region, units_ordered, units_fulfilled, units_returned, fulfillment_days, on_promotion, discount_pct, unit_price |
| `products.csv` | product | product_id, product_name, category, unit_cost, unit_price, weight_kg |
| `inventory.csv` | product × region | on_hand_units, reorder_point, safety_stock, lead_time_days |
| `warehouses.csv` | region | daily_capacity_units, storage_capacity_units |
| `promotions.csv` | campaign | start_date, end_date, discount_pct, category |

---

## Methodology notes

- **Forecasting**: tabular ML (Random Forest) with lag features (1/7/14
  day), rolling averages, calendar features (day-of-week, month,
  weekend flag), and a promotion flag. Backtested on a held-out
  14-day window; MAE/RMSE reported in the dashboard. The approach is
  intentionally transparent and easy to swap for XGBoost, LightGBM, or
  a classical time-series model (Prophet/ARIMA) — the feature
  engineering in `add_features()` is reusable either way.
- **Risk thresholds**: stockout/overstock/capacity risk levels use
  interpretable rule-based thresholds (e.g., forecasted lead-time
  demand vs. on-hand + safety stock) rather than opaque scores, so
  operations stakeholders can audit and tune them.
- **Excel**: the same KPI/forecast/risk CSVs in `outputs/` are
  designed to drop straight into an Excel PivotTable/dashboard
  workflow — this repo covers the Python/ML side of the stack.

---

## Possible extensions

- Swap the synthetic data for a real operational export with the same
  schema
- Add supplier/lead-time simulation for reorder-point optimization
- Deploy the dashboard (Streamlit Community Cloud, or containerize
  with Docker)
- Extend forecasting to SKU-level granularity with a hierarchical
  model

---

## License

MIT — free to use, adapt, and build on for your own portfolio or
learning purposes.
