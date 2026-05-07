"""
main.py  ──  Sales Forecasting System
========================================
Pipeline:
  1. Load & preprocess data
  2. Exploratory Data Analysis (EDA)
  3. ARIMA time-series model  → 30-day forecast
  4. Random Forest ML model   → 7-day forecast
  5. Evaluate both models
  6. Save models + forecast CSVs for Flask app
"""

import warnings
warnings.filterwarnings("ignore")

import os, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless – no display needed
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics  import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools   import adfuller

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE    = os.path.dirname(os.path.abspath(__file__))
DATA    = os.path.join(BASE, "data",    "sales_data.csv")
MODELS  = os.path.join(BASE, "models")
STATIC  = os.path.join(BASE, "app",    "static")

os.makedirs(MODELS, exist_ok=True)
os.makedirs(STATIC, exist_ok=True)

# ─── Palette ──────────────────────────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="muted")
BLUE   = "#2196F3"
ORANGE = "#FF5722"
GREEN  = "#4CAF50"
PURPLE = "#9C27B0"


# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD & PREPROCESS
# ══════════════════════════════════════════════════════════════════════════════

def load_and_preprocess(path: str) -> pd.DataFrame:
    """
    Load CSV, clean data, handle missing values and outliers,
    and return a well-indexed DataFrame.
    """
    print("\n📂  Loading data …")
    df = pd.read_csv(path)

    # ── 1a. Parse dates ───────────────────────────────────────────────────────
    df["Date"] = pd.to_datetime(df["Date"])
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"    Raw shape: {df.shape}")
    print(f"    Missing values:\n{df.isnull().sum()}\n")

    # ── 1b. Fill missing values with forward-fill then backward-fill ──────────
    df["Units_Sold"] = df["Units_Sold"].ffill().bfill()
    df["Revenue"]    = df["Revenue"].ffill().bfill()

    # ── 1c. Remove outliers with IQR method ───────────────────────────────────
    for col in ["Units_Sold", "Revenue"]:
        Q1, Q3 = df[col].quantile([0.25, 0.75])
        IQR     = Q3 - Q1
        lower   = Q1 - 3 * IQR
        upper   = Q3 + 3 * IQR
        before  = len(df)
        df       = df[(df[col] >= lower) & (df[col] <= upper)]
        print(f"    Outlier removal [{col}]: {before - len(df)} rows dropped")

    df.reset_index(drop=True, inplace=True)

    # ── 1d. Set Date as index ─────────────────────────────────────────────────
    df.set_index("Date", inplace=True)
    df.index.freq = pd.infer_freq(df.index)

    print(f"    Clean shape: {df.shape}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. EXPLORATORY DATA ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def run_eda(df: pd.DataFrame):
    """Generate and save EDA plots."""
    print("\n📊  Running EDA …")

    # ── Plot 1: Sales trend over time ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(df.index, df["Units_Sold"], color=BLUE, linewidth=0.8, alpha=0.8)
    ax.plot(df["Units_Sold"].resample("ME").mean(), color=ORANGE,
            linewidth=2.5, label="Monthly avg")
    ax.set_title("Daily Units Sold – Full History", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date"); ax.set_ylabel("Units Sold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{STATIC}/eda_trend.png", dpi=130)
    plt.close(fig)

    # ── Plot 2: Weekly seasonality ────────────────────────────────────────────
    df_eda = df.copy()
    df_eda["Weekday"] = df_eda.index.day_name()
    order   = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    weekly  = df_eda.groupby("Weekday")["Units_Sold"].mean().reindex(order)

    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(weekly.index, weekly.values,
                  color=[GREEN if d in ["Saturday","Sunday"] else BLUE for d in weekly.index])
    ax.set_title("Average Units Sold by Day of Week", fontsize=14, fontweight="bold")
    ax.set_xlabel("Weekday"); ax.set_ylabel("Avg Units Sold")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{STATIC}/eda_weekly.png", dpi=130)
    plt.close(fig)

    # ── Plot 3: Monthly seasonality ───────────────────────────────────────────
    df_eda["Month"] = df_eda.index.month
    monthly = df_eda.groupby("Month")["Units_Sold"].mean()
    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(month_names, monthly.values, marker="o", color=PURPLE, linewidth=2)
    ax.fill_between(month_names, monthly.values, alpha=0.15, color=PURPLE)
    ax.set_title("Average Units Sold by Month (Seasonality)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Month"); ax.set_ylabel("Avg Units Sold")
    fig.tight_layout()
    fig.savefig(f"{STATIC}/eda_monthly.png", dpi=130)
    plt.close(fig)

    # ── Plot 4: Revenue distribution ──────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(df["Units_Sold"], bins=50, color=BLUE, edgecolor="white")
    axes[0].set_title("Units Sold Distribution"); axes[0].set_xlabel("Units Sold")
    axes[1].hist(df["Revenue"], bins=50, color=GREEN, edgecolor="white")
    axes[1].set_title("Revenue Distribution"); axes[1].set_xlabel("Revenue (₹)")
    fig.tight_layout()
    fig.savefig(f"{STATIC}/eda_distributions.png", dpi=130)
    plt.close(fig)

    # ── Plot 5: Promotion & Holiday effect ────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, title in zip(axes, ["Promotion","Holiday"],
                               ["Promotion Effect", "Holiday Effect"]):
        grp = df.groupby(col)["Units_Sold"].mean()
        ax.bar(["No","Yes"], grp.values,
               color=[BLUE, ORANGE], edgecolor="white", width=0.5)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel("Avg Units Sold")
        for i, v in enumerate(grp.values):
            ax.text(i, v + 1, f"{v:.1f}", ha="center", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{STATIC}/eda_promo_holiday.png", dpi=130)
    plt.close(fig)

    print("    EDA plots saved ✅")


# ══════════════════════════════════════════════════════════════════════════════
# 3. ARIMA MODEL
# ══════════════════════════════════════════════════════════════════════════════

def check_stationarity(series: pd.Series) -> bool:
    """Augmented Dickey-Fuller test – returns True if series is stationary."""
    result = adfuller(series.dropna())
    print(f"    ADF statistic: {result[0]:.4f}  |  p-value: {result[1]:.4f}")
    return result[1] < 0.05

def train_arima(df: pd.DataFrame, horizon: int = 30):
    """
    Fit ARIMA(5,1,2) on daily Units_Sold.
    Returns:
        model_fit   – fitted ARIMA result
        test_pred   – in-sample test predictions (last 90 days)
        forecast    – out-of-sample forecast DataFrame
    """
    print("\n⏱️   Training ARIMA model …")
    series = df["Units_Sold"].copy()

    # Train / test split (last 90 days = test)
    train = series.iloc[:-90]
    test  = series.iloc[-90:]

    # Stationarity check
    print("    Stationarity check (ADF test):")
    stationary = check_stationarity(train)
    d = 0 if stationary else 1
    print(f"    → d = {d} (differencing order)")

    # Fit ARIMA(5, d, 2)
    #   p=5: use 5 lagged observations
    #   d  : differencing to make series stationary
    #   q=2: use 2 lagged forecast errors
    model     = ARIMA(train, order=(5, d, 2))
    model_fit = model.fit()

    print(f"    ARIMA AIC: {model_fit.aic:.2f}")

    # ── In-sample test prediction ─────────────────────────────────────────────
    test_pred = model_fit.forecast(steps=90)
    test_pred = pd.Series(test_pred.values, index=test.index)

    # ── Evaluate on test set ──────────────────────────────────────────────────
    evaluate("ARIMA", test.values, test_pred.values)

    # ── Plot: Actual vs ARIMA prediction ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(train[-120:].index, train[-120:].values, color=BLUE,  label="Train (last 120d)")
    ax.plot(test.index,         test.values,         color=GREEN, label="Actual (test)")
    ax.plot(test_pred.index,    test_pred.values,    color=ORANGE,
            linestyle="--", linewidth=2, label="ARIMA Predicted")
    ax.set_title("ARIMA – Actual vs Predicted (Test Set)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date"); ax.set_ylabel("Units Sold")
    ax.legend(); fig.tight_layout()
    fig.savefig(f"{STATIC}/arima_test.png", dpi=130)
    plt.close(fig)

    # ── Future forecast ───────────────────────────────────────────────────────
    # Re-fit on FULL data for best future forecast
    model_full = ARIMA(series, order=(5, d, 2)).fit()
    fc         = model_full.forecast(steps=horizon)
    last_date  = series.index[-1]
    future_idx = pd.date_range(start=last_date + pd.Timedelta(days=1),
                                periods=horizon, freq="D")
    forecast_df = pd.DataFrame({
        "Date":          future_idx,
        "Forecast_Units": fc.values.round(1),
    })

    # ── Plot: 30-day future forecast ──────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(series[-90:].index, series[-90:].values,
            color=BLUE, label="Historical (last 90d)")
    ax.plot(future_idx, fc.values, color=ORANGE, linewidth=2.5,
            marker="o", markersize=4, label="30-Day Forecast")
    ax.axvline(last_date, color="grey", linestyle=":", linewidth=1.5)
    ax.set_title("ARIMA – 30-Day Sales Forecast", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date"); ax.set_ylabel("Units Sold")
    ax.legend(); fig.tight_layout()
    fig.savefig(f"{STATIC}/arima_forecast.png", dpi=130)
    plt.close(fig)

    # ── Save model ────────────────────────────────────────────────────────────
    with open(f"{MODELS}/arima_model.pkl", "wb") as f:
        pickle.dump(model_full, f)

    # ── Save forecast CSV ─────────────────────────────────────────────────────
    forecast_df.to_csv(f"{MODELS}/arima_forecast.csv", index=False)
    print("    ARIMA model & forecast saved ✅")

    return model_full, test_pred, forecast_df


# ══════════════════════════════════════════════════════════════════════════════
# 4. RANDOM FOREST MODEL
# ══════════════════════════════════════════════════════════════════════════════

def make_lag_features(df: pd.DataFrame, lags: list) -> pd.DataFrame:
    """
    Create lag features and rolling statistics from Units_Sold.
    These features give the Random Forest temporal awareness.
    """
    feat = df[["Units_Sold","Promotion","Holiday"]].copy()

    # Lag features: sales from N days ago
    for lag in lags:
        feat[f"lag_{lag}"] = feat["Units_Sold"].shift(lag)

    # Rolling statistics
    feat["rolling_7_mean"]  = feat["Units_Sold"].shift(1).rolling(7).mean()
    feat["rolling_30_mean"] = feat["Units_Sold"].shift(1).rolling(30).mean()
    feat["rolling_7_std"]   = feat["Units_Sold"].shift(1).rolling(7).std()

    # Calendar features
    feat["dayofweek"]  = df.index.dayofweek
    feat["month"]      = df.index.month
    feat["dayofmonth"] = df.index.day
    feat["quarter"]    = df.index.quarter
    feat["year"]       = df.index.year

    feat.dropna(inplace=True)
    return feat


def train_random_forest(df: pd.DataFrame, horizon: int = 7):
    """
    Train Random Forest Regressor with lag features.
    Returns test predictions and 7-day forecast.
    """
    print("\n🌲  Training Random Forest …")

    lags    = [1, 2, 3, 7, 14, 21, 30]
    feat    = make_lag_features(df, lags)

    TARGET  = "Units_Sold"
    FEATURES = [c for c in feat.columns if c != TARGET]

    X = feat[FEATURES]
    y = feat[TARGET]

    # Train / test split (last 90 days)
    split = len(X) - 90
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    # Fit model
    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    # Evaluate
    evaluate("Random Forest", y_test.values, y_pred)

    # ── Plot: Actual vs RF prediction ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(y_test.index, y_test.values,  color=GREEN,  label="Actual")
    ax.plot(y_test.index, y_pred,         color=PURPLE,
            linestyle="--", linewidth=2, label="RF Predicted")
    ax.set_title("Random Forest – Actual vs Predicted (Test Set)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Date"); ax.set_ylabel("Units Sold")
    ax.legend(); fig.tight_layout()
    fig.savefig(f"{STATIC}/rf_test.png", dpi=130)
    plt.close(fig)

    # ── Feature importance ────────────────────────────────────────────────────
    imp    = pd.Series(rf.feature_importances_, index=FEATURES).nlargest(12)
    fig, ax = plt.subplots(figsize=(9, 5))
    imp[::-1].plot(kind="barh", color=PURPLE, ax=ax)
    ax.set_title("Random Forest – Top Feature Importances",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance"); fig.tight_layout()
    fig.savefig(f"{STATIC}/rf_importance.png", dpi=130)
    plt.close(fig)

    # ── 7-day recursive forecast ──────────────────────────────────────────────
    # We iteratively predict day+1 using updated lag values
    history   = feat[TARGET].copy()
    future_rows = []
    last_date = df.index[-1]

    for step in range(1, horizon + 1):
        future_date = last_date + pd.Timedelta(days=step)
        row = {}
        for lag in lags:
            row[f"lag_{lag}"] = history.iloc[-lag] if lag <= len(history) else 0
        available  = history.iloc[-30:]
        row["rolling_7_mean"]  = available.iloc[-7:].mean()
        row["rolling_30_mean"] = available.mean()
        row["rolling_7_std"]   = available.iloc[-7:].std()
        row["Promotion"]  = 0   # assume no promotion in forecast window
        row["Holiday"]    = 0
        row["dayofweek"]  = future_date.dayofweek
        row["month"]      = future_date.month
        row["dayofmonth"] = future_date.day
        row["quarter"]    = future_date.quarter
        row["year"]       = future_date.year

        X_row   = pd.DataFrame([row])[FEATURES]
        pred_val = rf.predict(X_row)[0]
        history  = pd.concat([history,
                               pd.Series([pred_val], index=[future_date])])
        future_rows.append({"Date": future_date, "Forecast_Units": round(pred_val, 1)})

    forecast_df = pd.DataFrame(future_rows)

    # ── Plot: 7-day forecast ──────────────────────────────────────────────────
    recent = df["Units_Sold"].iloc[-30:]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(recent.index, recent.values, color=BLUE, label="Historical (last 30d)")
    ax.plot(forecast_df["Date"], forecast_df["Forecast_Units"],
            color=GREEN, linewidth=2.5, marker="o", markersize=6,
            label="7-Day RF Forecast")
    ax.axvline(last_date, color="grey", linestyle=":", linewidth=1.5)
    ax.set_title("Random Forest – 7-Day Sales Forecast",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Date"); ax.set_ylabel("Units Sold")
    ax.legend(); fig.tight_layout()
    fig.savefig(f"{STATIC}/rf_forecast.png", dpi=130)
    plt.close(fig)

    # ── Save model & forecast ─────────────────────────────────────────────────
    with open(f"{MODELS}/rf_model.pkl", "wb") as f:
        pickle.dump(rf, f)
    forecast_df.to_csv(f"{MODELS}/rf_forecast.csv", index=False)
    print("    Random Forest model & forecast saved ✅")

    return rf, y_pred, forecast_df


# ══════════════════════════════════════════════════════════════════════════════
# 5. MODEL EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(model_name: str, actual: np.ndarray, predicted: np.ndarray):
    """Print MAE, MSE, RMSE for a given model."""
    mae  = mean_absolute_error(actual, predicted)
    mse  = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    print(f"\n    ── {model_name} Metrics ──────────────────────")
    print(f"    MAE  : {mae:.2f}")
    print(f"    MSE  : {mse:.2f}")
    print(f"    RMSE : {rmse:.2f}")

    # Save to text file for the web app to display
    metrics_path = f"{MODELS}/{model_name.replace(' ', '_').lower()}_metrics.txt"
    with open(metrics_path, "w") as f:
        f.write(f"MAE={mae:.2f}\nMSE={mse:.2f}\nRMSE={rmse:.2f}\n")
    return {"MAE": mae, "MSE": mse, "RMSE": rmse}


# ══════════════════════════════════════════════════════════════════════════════
# 6. MODEL COMPARISON PLOT
# ══════════════════════════════════════════════════════════════════════════════

def plot_comparison(df: pd.DataFrame, arima_pred, rf_pred):
    """Side-by-side comparison of ARIMA vs RF on test set."""
    series    = df["Units_Sold"]
    test_idx  = series.index[-90:]
    actual    = series.iloc[-90:].values

    # RF and ARIMA may have different lengths; align to actual
    rf_vals   = np.array(rf_pred)[:len(actual)]
    ar_vals   = np.array(arima_pred.values)[:len(actual)]

    fig, ax = plt.subplots(figsize=(15, 5))
    ax.plot(test_idx, actual,   color=BLUE,   linewidth=1.5, label="Actual")
    ax.plot(test_idx[:len(ar_vals)], ar_vals,  color=ORANGE,
            linestyle="--", linewidth=2, label="ARIMA")
    ax.plot(test_idx[:len(rf_vals)], rf_vals,  color=GREEN,
            linestyle="-.", linewidth=2, label="Random Forest")
    ax.set_title("Model Comparison – Actual vs ARIMA vs Random Forest",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Date"); ax.set_ylabel("Units Sold")
    ax.legend(); fig.tight_layout()
    fig.savefig(f"{STATIC}/model_comparison.png", dpi=130)
    plt.close(fig)
    print("\n    Comparison plot saved ✅")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("   SALES FORECASTING SYSTEM – Training Pipeline")
    print("=" * 60)

    # 1. Load & preprocess
    df = load_and_preprocess(DATA)

    # 2. EDA
    run_eda(df)

    # 3. ARIMA
    arima_fit, arima_test_pred, arima_forecast = train_arima(df, horizon=30)

    # 4. Random Forest
    rf_model, rf_test_pred, rf_forecast = train_random_forest(df, horizon=7)

    # 5. Comparison
    plot_comparison(df, arima_test_pred, rf_test_pred)

    print("\n" + "=" * 60)
    print("✅  Training complete! Launch the web app:")
    print("    cd app && python app.py")
    print("=" * 60)
