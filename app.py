import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="FMCG Inventory Intelligence System",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-left: 5px solid #1E40AF;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 10px;
        color: #0F172A;
    }
    .kpi-title {
        font-size: 0.85rem;
        font-weight: 600;
        color: #475569;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("FMCG Inventory Intelligence & Replenishment")
st.caption("MATH 461 Project | Demand Forecasting → Inventory Decision → Action → KPI Impact")

@st.cache_data
def load_artifacts():
    preds = pd.read_csv("reports/test_predictions.csv")
    comp = pd.read_csv("reports/improved_comparison.csv")
    bundle = joblib.load("models/improved_xgb.joblib")
    return preds, comp, bundle

preds_df, comp_df, model_bundle = load_artifacts()
residual_std = model_bundle["residual_std"]

with st.expander("Replenishment Policy Controls (Store, Lead Time & Service Level)", expanded=True):
    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([1, 1, 1])
    with c_ctrl1:
        selected_store = st.selectbox("Store ID", sorted(preds_df["Store_ID"].unique()))
    with c_ctrl2:
        lead_time = st.slider("Supplier Lead Time L (Days)", min_value=1, max_value=14, value=3)
    with c_ctrl3:
        service_level = st.selectbox(
            "Target Service Level",
            ["90% (Z=1.28)", "95% (Z=1.65)", "99% (Z=2.33)"],
            index=1,
        )

z_map = {"90% (Z=1.28)": 1.28, "95% (Z=1.65)": 1.65, "99% (Z=2.33)": 2.33}
z_val = z_map[service_level]

store_df = preds_df[preds_df["Store_ID"] == selected_store].copy()
latest_date = store_df["Date"].max()
latest_snapshot = store_df[store_df["Date"] == latest_date].copy()

safety_stock = z_val * residual_std * np.sqrt(lead_time)
latest_snapshot["Safety_Stock"] = np.round(safety_stock, 1)
latest_snapshot["Reorder_Point"] = np.round((latest_snapshot["Predicted_Demand"] * lead_time) + safety_stock, 1)
latest_snapshot["Recommended_Order"] = np.maximum(
    0, np.ceil(latest_snapshot["Reorder_Point"] - latest_snapshot["Inventory_Level"])
).astype(int)
latest_snapshot["Risk_Status"] = np.where(
    latest_snapshot["Inventory_Level"] < latest_snapshot["Predicted_Demand"],
    "CRITICAL: Stockout Risk",
    np.where(latest_snapshot["Inventory_Level"] < latest_snapshot["Reorder_Point"], "WARNING: Reorder Now", "HEALTHY"),
)

k1, k2, k3, k4 = st.columns(4)
kpis = [
    ("Active SKUs", f"{len(latest_snapshot)}"),
    ("Critical Alerts", f"{int((latest_snapshot['Risk_Status'] == 'CRITICAL: Stockout Risk').sum())}"),
    ("SKUs to Reorder", f"{int((latest_snapshot['Recommended_Order'] > 0).sum())}"),
    ("Total Order Units", f"{int(latest_snapshot['Recommended_Order'].sum()):,}"),
]
for col, (label, val) in zip([k1, k2, k3, k4], kpis):
    col.markdown(
        f'<div class="kpi-card"><div class="kpi-title">{label}</div><div class="kpi-value">{val}</div></div>',
        unsafe_allow_html=True,
    )

tab1, tab2, tab3 = st.tabs(["Stockout Alerts", "SKU Forecast", "Audit & KPIs"])

with tab1:
    st.subheader(f"Replenishment Action List ({selected_store} | {latest_date})")
    display_cols = [
        "Product_ID",
        "Category",
        "Inventory_Level",
        "Predicted_Demand",
        "Safety_Stock",
        "Reorder_Point",
        "Recommended_Order",
        "Risk_Status",
    ]
    st.dataframe(
        latest_snapshot[display_cols].sort_values("Recommended_Order", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

with tab2:
    selected_sku = st.selectbox("Select SKU (Product ID)", sorted(store_df["Product_ID"].unique()))
    sku_hist = store_df[store_df["Product_ID"] == selected_sku].tail(45)
    st.subheader(f"Demand vs. Inventory ({selected_store} - {selected_sku})")
    st.line_chart(sku_hist.set_index("Date")[["Demand", "Predicted_Demand", "Inventory_Level"]], use_container_width=True)

with tab3:
    st.subheader("Model Benchmark: Baseline vs. Audit-Improved")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
    st.info("Simulated Business Impact: Stockout rate reduced from 13.25% (observed) to 2.16% (ML dynamic policy) — an 83.66% relative reduction.")
    if os.path.exists("reports/shap_summary.png"):
        st.image("reports/shap_summary.png", caption="SHAP Feature Drivers", use_container_width=True)