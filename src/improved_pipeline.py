import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.data_preprocessing import load_raw_data
from src.utils import get_project_root, logger


def build_improved_features(df: pd.DataFrame, min_lag: int = 1) -> tuple[pd.DataFrame, dict]:
    """Fixes Promotion/Epidemic 0/1 mapping, restores 14/30-day lags, and adds inventory coverage ratios."""
    data = df.copy()

    # 1. Calendar features
    data["Year"] = data["Date"].dt.year
    data["Month"] = data["Date"].dt.month
    data["Quarter"] = data["Date"].dt.quarter
    data["DayOfWeek"] = data["Date"].dt.dayofweek
    data["DayOfMonth"] = data["Date"].dt.day
    data["WeekOfYear"] = data["Date"].dt.isocalendar().week.astype(int)
    data["IsWeekend"] = data["DayOfWeek"].isin([5, 6]).astype(int)

    # 2. Fix silent bug: preserve numeric 0/1 values in Promotion and Epidemic
    data["Promotion_Num"] = pd.to_numeric(data["Promotion"], errors="coerce").fillna(0).astype(int)
    data["Epidemic_Num"] = pd.to_numeric(data["Epidemic"], errors="coerce").fillna(0).astype(int)
    data["Price_Difference"] = data["Price"] - data["Competitor_Pricing"]
    data["Price_Ratio"] = data["Price"] / (data["Competitor_Pricing"] + 1e-6)
    data["Promo_Discount_Interaction"] = data["Promotion_Num"] * data["Discount"]
    data["Effective_Price"] = data["Price"] * (1.0 - data["Discount"] / 100.0)

    # 3. Group-aware lags respecting forecast horizon
    grouped = data.groupby(["Store_ID", "Product_ID"])
    all_lags = [1, 2, 3, 7, 14, 21, 30]
    lags = [lag_val for lag_val in all_lags if lag_val >= min_lag]
    for lag_val in lags:
        data[f"Demand_lag_{lag_val}"] = grouped["Demand"].shift(lag_val)
        data[f"Units_Sold_lag_{lag_val}"] = grouped["Units_Sold"].shift(lag_val)

    data[f"Inventory_Level_lag_{min_lag}"] = grouped["Inventory_Level"].shift(min_lag)

    # 4. Shifted rolling statistics (strictly shifted by min_lag to prevent leakage)
    windows = [7, 14, 30]
    for w in windows:
        data[f"Demand_rolling_mean_{w}"] = grouped["Demand"].transform(
            lambda x: x.shift(min_lag).rolling(w, min_periods=1).mean()
        )
        data[f"Demand_rolling_std_{w}"] = grouped["Demand"].transform(
            lambda x: x.shift(min_lag).rolling(w, min_periods=1).std()
        ).fillna(0)

    # 5. Inventory Intelligence domain feature: Days of Supply before period starts
    data["Days_of_Supply"] = data[f"Inventory_Level_lag_{min_lag}"] / (data["Demand_rolling_mean_7"] + 1.0)

    data = data.dropna(subset=["Demand_lag_30"]).reset_index(drop=True)
    data = data.sort_values(by=["Date", "Store_ID", "Product_ID"]).reset_index(drop=True)

    cat_cols = ["Store_ID", "Product_ID", "Category", "Region", "Weather", "Seasonality"]
    exclude = {"Date", "Demand", "Units_Sold", "Units_Ordered", "Revenue", "Inventory_Level", "Promotion", "Epidemic"} | set(cat_cols)
    num_cols = [c for c in data.columns if c not in exclude]

    return data, {"cat_cols": cat_cols, "num_cols": num_cols, "all_features": cat_cols + num_cols}


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    wmape = np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)) * 100.0
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4), "wMAPE (%)": round(wmape, 2)}


def simulate_inventory_kpi(test_df: pd.DataFrame, y_pred: np.ndarray, residual_std: float, z_score: float = 1.65) -> dict:
    """Compares Observed Stockout Rate vs. ML-Driven Dynamic Reorder Point (95% Service Level)."""
    sim = test_df[["Store_ID", "Product_ID", "Date", "Inventory_Level", "Demand", "Demand_rolling_mean_7"]].copy()
    sim["Pred_Demand"] = np.maximum(0, y_pred)
    safety_stock = z_score * residual_std

    sim["Static_Stockout"] = (sim["Inventory_Level"] < sim["Demand"]).astype(int)
    sim["ML_Target_Stock"] = sim["Pred_Demand"] + safety_stock
    sim["ML_Available_Stock"] = np.maximum(sim["Inventory_Level"], sim["ML_Target_Stock"])
    sim["ML_Stockout"] = (sim["ML_Available_Stock"] < sim["Demand"]).astype(int)

    static_rate = sim["Static_Stockout"].mean() * 100
    ml_rate = sim["ML_Stockout"].mean() * 100
    return {
        "Observed_Stockout_Rate (%)": round(static_rate, 2),
        "ML_Policy_Stockout_Rate (%)": round(ml_rate, 2),
        "Relative_Stockout_Reduction (%)": round((static_rate - ml_rate) / max(static_rate, 1e-6) * 100, 2),
        "Safety_Stock_Units (95% SL)": round(safety_stock, 2),
    }


def run_improved_experiments():
    raw_df = load_raw_data()

    # Experiment A: 1-Day Ahead Improved Models
    df_1d, meta_1d = build_improved_features(raw_df, min_lag=1)
    unique_dates = df_1d["Date"].drop_duplicates().sort_values().values
    split_date = unique_dates[int(len(unique_dates) * 0.8)]

    train_df = df_1d[df_1d["Date"] < split_date].copy()
    test_df = df_1d[df_1d["Date"] >= split_date].copy()

    X_train, y_train = train_df[meta_1d["all_features"]], train_df["Demand"].values
    X_test, y_test = test_df[meta_1d["all_features"]], test_df["Demand"].values

    results = []

    naive_metrics = evaluate_predictions(y_test, test_df["Demand_lag_7"].values)
    results.append({"Model": "Seasonal Naive (Lag-7)", **naive_metrics})

    prep_linear = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), meta_1d["cat_cols"]),
        ("num", StandardScaler(), meta_1d["num_cols"]),
    ])
    prep_tree = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), meta_1d["cat_cols"]),
        ("num", "passthrough", meta_1d["num_cols"]),
    ])

    models = {
        "Ridge Regression (Improved)": Pipeline([("prep", prep_linear), ("model", Ridge(alpha=10.0))]),
        "Decision Tree (Improved)": Pipeline([("prep", prep_tree), ("model", DecisionTreeRegressor(max_depth=10, min_samples_leaf=20, random_state=42))]),
        "XGBoost (Improved & Tuned)": Pipeline([
            ("prep", prep_tree),
            ("model", XGBRegressor(n_estimators=250, max_depth=5, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0, random_state=42, n_jobs=-1)),
        ]),
    }

    best_xgb_pred = None
    best_xgb_pipe = None
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        results.append({"Model": name, **evaluate_predictions(y_test, preds)})
        if "XGBoost" in name:
            best_xgb_pred = preds
            best_xgb_pipe = pipe

    # Experiment B: Realistic 7-Day Supplier Lead-Time Model (min_lag=7)
    df_7d, meta_7d = build_improved_features(raw_df, min_lag=7)
    tr_7 = df_7d[df_7d["Date"] < split_date]
    te_7 = df_7d[df_7d["Date"] >= split_date]
    prep_7 = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), meta_7d["cat_cols"]),
        ("num", "passthrough", meta_7d["num_cols"]),
    ])
    xgb_7d = Pipeline([
        ("prep", prep_7),
        ("model", XGBRegressor(n_estimators=250, max_depth=5, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0, random_state=42, n_jobs=-1)),
    ])
    xgb_7d.fit(tr_7[meta_7d["all_features"]], tr_7["Demand"].values)
    pred_7d = xgb_7d.predict(te_7[meta_7d["all_features"]])
    results.append({"Model": "XGBoost (7-Day Lead Time)", **evaluate_predictions(te_7["Demand"].values, pred_7d)})

    res_df = pd.DataFrame(results)
    print("\n=== IMPROVED MODEL COMPARISON (HOLDOUT TEST SET) ===")
    print(res_df.to_string(index=False))

    residual_std = float(np.std(y_test - best_xgb_pred))
    kpi_summary = simulate_inventory_kpi(test_df, best_xgb_pred, residual_std)
    print("\n=== BUSINESS KPI IMPACT (INVENTORY SIMULATION) ===")
    for k, v in kpi_summary.items():
        print(f"{k}: {v}")

    root = get_project_root()
    os.makedirs(os.path.join(root, "models"), exist_ok=True)
    os.makedirs(os.path.join(root, "reports"), exist_ok=True)
    joblib.dump({"pipeline": best_xgb_pipe, "features": meta_1d["all_features"], "residual_std": residual_std}, os.path.join(root, "models", "improved_xgb.joblib"))
    res_df.to_csv(os.path.join(root, "reports", "improved_comparison.csv"), index=False)
    test_df_out = test_df.copy()
    test_df_out["Predicted_Demand"] = np.round(np.maximum(0, best_xgb_pred), 1)
    test_df_out.to_csv(os.path.join(root, "reports", "test_predictions.csv"), index=False)
    logger.info("Saved improved model and dashboard artifacts successfully.")


if __name__ == "__main__":
    run_improved_experiments()