"""
app.py
------
Streamlit management dashboard: KPI tracking, demand forecasts, and
risk indicators for the e-commerce fulfillment operations dataset.

Run:
    streamlit run dashboard/app.py
"""

import os
import sys
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import kpi_analysis, demand_forecasting, risk_indicators  # noqa: E402

st.set_page_config(page_title="Fulfillment Ops Dashboard", layout="wide")

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


@st.cache_data
def get_kpis():
    return kpi_analysis.run_all(save=False)


@st.cache_data
def get_forecast():
    forward_path = os.path.join(OUT_DIR, "demand_forecast_forward.csv")
    backtest_path = os.path.join(OUT_DIR, "demand_forecast_backtest.csv")
    metrics_path = os.path.join(OUT_DIR, "forecast_metrics.csv")
    if not (os.path.exists(forward_path) and os.path.exists(backtest_path)):
        out = demand_forecasting.train_and_forecast()
        return out["forward_forecast"], out["backtest"], out["metrics"]
    return (
        pd.read_csv(forward_path, parse_dates=["date"]),
        pd.read_csv(backtest_path, parse_dates=["date"]),
        pd.read_csv(metrics_path).iloc[0].to_dict(),
    )


@st.cache_data
def get_risk():
    stock_path = os.path.join(OUT_DIR, "risk_stockout_overstock.csv")
    if not os.path.exists(stock_path):
        return risk_indicators.run_all(save=False)
    return {
        "stock_risk": pd.read_csv(stock_path),
        "fulfillment_risk": pd.read_csv(os.path.join(OUT_DIR, "risk_fulfillment.csv")),
        "capacity_risk": pd.read_csv(os.path.join(OUT_DIR, "risk_capacity.csv")),
    }


st.title("📦 E-Commerce Fulfillment Strategy & Operations Dashboard")
st.caption("KPI tracking · demand forecasting · stockout / overstock / fulfillment / capacity risk")

kpis = get_kpis()
overall = kpis["overall"]

# ---------------------------------------------------------------------------
# Top KPI row
# ---------------------------------------------------------------------------
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Fulfillment Rate", f"{overall['fulfillment_rate_pct']}%")
c2.metric("Avg Fulfillment Time", f"{overall['avg_fulfillment_days']} days")
c3.metric("Return Rate", f"{overall['return_rate_pct']}%")
c4.metric("Stockout Order Rate", f"{overall['stockout_order_rate_pct']}%")
c5.metric("Est. Lost Revenue", f"₹{overall['estimated_lost_revenue']:,.0f}")

st.divider()

tab_kpi, tab_forecast, tab_risk = st.tabs(["📊 KPIs", "🔮 Demand Forecast", "⚠️ Risk Indicators"])

# ---------------------------------------------------------------------------
# KPI tab
# ---------------------------------------------------------------------------
with tab_kpi:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Fulfillment Rate by Region")
        fig = px.bar(
            kpis["by_region"], x="region", y="fulfillment_rate_pct",
            color="stockout_rate_pct", color_continuous_scale="RdYlGn_r",
            labels={"fulfillment_rate_pct": "Fulfillment Rate (%)"},
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Units Ordered by Category")
        fig = px.pie(kpis["by_category"], names="category", values="units_ordered", hole=0.45)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Warehouse Capacity Utilization")
    st.dataframe(kpis["capacity"], use_container_width=True)

    st.subheader("Top Products by Order Volume")
    st.dataframe(kpis["top_products"], use_container_width=True)

# ---------------------------------------------------------------------------
# Forecast tab
# ---------------------------------------------------------------------------
with tab_forecast:
    forward, backtest, metrics = get_forecast()

    m1, m2, m3 = st.columns(3)
    m1.metric("Backtest MAE", metrics["mae"])
    m2.metric("Backtest RMSE", metrics["rmse"])
    m3.metric("Forecast Horizon", f"{int(metrics['horizon_days'])} days")

    st.subheader("14-Day Forward Demand Forecast by Region")
    region_forward = forward.groupby(["date", "region"]).predicted_units.sum().reset_index()
    fig = px.line(region_forward, x="date", y="predicted_units", color="region", markers=True)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Backtest: Actual vs Predicted (last horizon)")
    bt_region = backtest.groupby(["date", "region"]).agg(
        actual_units=("actual_units", "sum"), predicted_units=("predicted_units", "sum")
    ).reset_index()
    region_pick = st.selectbox("Region", sorted(bt_region.region.unique()))
    sub = bt_region[bt_region.region == region_pick]
    fig2 = px.line(sub, x="date", y=["actual_units", "predicted_units"], markers=True)
    st.plotly_chart(fig2, use_container_width=True)

# ---------------------------------------------------------------------------
# Risk tab
# ---------------------------------------------------------------------------
with tab_risk:
    risk = get_risk()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Stockout Risk Distribution")
        counts = risk["stock_risk"].stockout_risk_level.value_counts().reset_index()
        counts.columns = ["risk_level", "count"]
        fig = px.bar(counts, x="risk_level", y="count", color="risk_level",
                     color_discrete_map={"High": "#d62728", "Medium": "#ff7f0e", "Low": "#2ca02c"})
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Capacity Risk by Region")
        fig = px.bar(
            risk["capacity_risk"], x="region", y="peak_utilization_forecast_pct",
            color="capacity_risk_level",
            color_discrete_map={"High": "#d62728", "Medium": "#ff7f0e", "Low": "#2ca02c"},
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Products Flagged for Stockout / Overstock Risk")
    flagged = risk["stock_risk"][
        (risk["stock_risk"].stockout_risk) | (risk["stock_risk"].overstock_risk)
    ]
    st.dataframe(flagged, use_container_width=True)

    st.subheader("Fulfillment Time Trend Risk by Region")
    st.dataframe(risk["fulfillment_risk"], use_container_width=True)

st.divider()
st.caption("Synthetic demo dataset generated for portfolio purposes. See README for methodology.")
