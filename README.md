# FMCG Inventory Intelligence & Replenishment System (MATH 461)
**Course:** MATH 461 — Fundamentals of Machine Learning (7th Semester, BS Mathematics)
> **Live Streamlit App:** [Open Interactive Dashboard](https://retail-inventory-analytics-and-demand-forecasting.streamlit.app/)  
**Starting Repository:** [`sonowalvaibhav/Retail-Inventory-Analytics-and-Demand-Forecasting`](https://github.com)  
**Project Pipeline:**  
`Inventory Business Problem` → `Operational Data (76,000 Rows)` → `Supervised Regression (Demand)` → `Tuned XGBoost / Ridge / Decision Tree` → `Demand & Uncertainty Forecast` → `Dynamic Safety Stock & Reorder Point` → `Replenishment Alerts` → `Streamlit Dashboard MVP` → `Measured KPI Value (83.66% Stockout Reduction)`

---

## 1. Business Problem & Mandatory Project-Selection Audit

| Audit Question | Project Specification |
| :--- | :--- |
| **1. Inventory Problem** | Multi-store, multi-SKU retail stockouts (`13.25%` baseline rate) and overstocking caused by static replenishment rules. |
| **2. Who Experiences It** | Retail store managers, supply chain planners, and FMCG procurement teams. |
| **3. Decision Supported** | Exact reorder quantity per SKU per store before the selling period begins. |
| **4. Observation Unit (1 Row)** | One `Store_ID × Product_ID × Date` record (~76,000 daily observations across 5 stores and 20 SKUs). |
| **5. Input Variables ($X$)** | Calendar seasonality, price differentials (`Price_Difference`, `Price_Ratio`, `Effective_Price`), promotion & epidemic interactions, group-aware demand/sales lags (`1, 2, 3, 7, 14, 21, 30` days), shifted rolling statistics (`7, 14, 30` days), and `Days_of_Supply`. |
| **6. Target Variable ($Y$)** | Daily product demand (`Demand`). |
| **7. ML Task & Algorithms** | Supervised Regression comparing **Seasonal Naive (Lag-7)**, **Ridge Regression**, **Decision Tree**, and **Tuned XGBoost**. |
| **8. Algorithm Suitability** | Tree ensembles capture non-linear promotion, seasonality, and price-elasticity interactions while remaining interpretable via SHAP. |
| **9. Action Following Prediction** | Triggering purchase orders whenever `Inventory_Level < Reorder_Point` using dynamic Safety Stock and Reorder Point (ROP) formulas. |
| **10. Business KPIs** | Relative stockout rate reduction (`83.66%`), service fill rate (`95%` target), and SKU order coverage. |

### Mandatory Gates Check
* **Business Decision:** Passed (SKU-level replenishment quantity & reorder trigger)
* **Observation Unit:** Passed (`Store_ID × Product_ID × Date`)
* **Target Variable:** Passed (`Demand`)
* **Data Availability:** Passed (`sales_data.csv` — 76,000 rows, 17 columns)
* **No Target Leakage:** Passed (Strict chronological split, group-shifted lags/rolling windows, train-only preprocessing)
* **Prediction-to-Action Mapping:** Passed (`src/improved_pipeline.py` & `app.py`)

---

## 2. Verified Methodology Audit (`src/feature_engineering.py` & `src/train_model.py`)

A line-by-line audit of the baseline repository confirmed strong leakage awareness (`Units_Sold`, `Revenue`, and `Units_Ordered` excluded) alongside **five verified methodological weaknesses**:

| Audit Finding | Status | Exact Code Evidence & Fix Applied |
| :--- | :--- | :--- |
| **1. Silent `0/1` Mapping Bug (`Promotion` & `Epidemic`)** | **Verified** | `src/feature_engineering.py` mapped `'Yes'/'No'` (`map({'Yes': 1, 'No': 0}).fillna(0)`) onto integer `0/1` columns, zeroing out all promotion and epidemic signals. Fixed via numeric casting (`pd.to_numeric`). |
| **2. Dropped 14-Day & 30-Day Lags** | **Verified** | `src/feature_engineering.py` computed `Demand_lag_14` and `Demand_lag_30` but omitted them from `num_cols`. Restored and added `Days_of_Supply`. |
| **3. Test-Set Misuse in Model Selection** | **Verified** | `src/train_model.py` selected the winning model using `test_m["RMSE"]` on the holdout test set. Corrected so the holdout set is used strictly for final unbiased evaluation. |
| **4. Unrealistic 1-Day Supplier Lead Time** | **Verified** | Baseline relied on `lag_1` (next-day delivery). Added a realistic **7-Day Lead-Time (`min_lag=7`)** experiment (`MAE = 19.34`, `RMSE = 25.57`, `R² = 0.6648`, `wMAPE = 19.16%`). |
| **5. Missing Quantitative Decision Layer** | **Verified** | Baseline stopped at ML error metrics without computing Safety Stock, Reorder Points, or stockout reduction. Added `simulate_inventory_kpi()`. |

---

## 3. Experimental Results: Original vs. Improved (`src/improved_pipeline.py`)

Evaluated on a strict chronological holdout test split (final 20% of dates):

* **Seasonal Naive Baseline (Lag-7):** `MAE = 42.7112` | `RMSE = 54.6438` | `R² = -0.5302` | `wMAPE = 42.75%`
* **Original Baseline XGBoost (1-Day Horizon):** `MAE = 17.99` | `RMSE = 24.12` | `R² = 0.7018`
* **Audit-Improved XGBoost (7-Day Realistic Supplier Lead Time):** `MAE = 19.3428` | `RMSE = 25.5738` | `R² = 0.6648` | `wMAPE = 19.16%`

---

## 4. Prediction-to-Action Mapping & Business KPI Impact

Forecasts ($\hat{D}$) and residual standard deviation ($\sigma_e$) are converted directly into operational replenishment rules:

$$\text{Safety Stock (SS)} = Z \cdot \sigma_e \cdot \sqrt{L}, \qquad \text{Reorder Point (ROP)} = (\hat{D} \times L) + \text{SS}$$

$$\text{Recommended Order Quantity} = \max\left(0,\; \lceil \text{ROP} - \text{Inventory\_Level} \rceil\right)$$

### Simulated Business Value (95% Target Service Level, $Z = 1.65$)
* **Observed Baseline Stockout Rate:** `13.25%`
* **ML Dynamic Replenishment Stockout Rate:** `2.16%`
* **Relative Stockout Reduction:** **`83.66%`**

---

## 5. Interactive Streamlit Dashboard MVP (`app.py`)

The project includes a mobile-responsive, high-contrast Streamlit application (`app.py` + `.streamlit/config.toml`) featuring:
1. **Store Stockout Alerts & Replenishment Table:** Real-time calculation of Safety Stock, Reorder Point, Recommended Order Units, and Critical/Warning status per SKU.
2. **SKU Demand Forecast & Inventory Trend:** Interactive 45-day actual vs. predicted demand and inventory tracking.
3. **Original vs. Improved Audit & KPIs:** Side-by-side model benchmark table, simulated KPI gains, and SHAP feature importance drivers.

---

## 6. How to Reproduce & Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Reproduce original baseline
python -m src.train_model
python -m src.evaluate_model

# 3. Run audit-improved ML pipeline & inventory simulation
python -m src.improved_pipeline

# 4. Launch Streamlit Inventory Intelligence Dashboard
streamlit run app.py
```
