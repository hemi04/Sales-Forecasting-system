# 📈 Sales Forecasting System
### Using Machine Learning & Time Series Analysis

> **Final Year B.Tech / MCA Project** — End-to-end sales forecasting pipeline with ARIMA and Random Forest, served via a Flask web dashboard.

---

## 📌 Project Overview

This system:
- Generates / ingests **historical sales data** (3 000+ rows)
- Performs **data preprocessing** (missing values, outlier removal)
- Conducts **Exploratory Data Analysis** (trend, seasonality, distributions)
- Trains an **ARIMA(5,1,2)** model for 30-day forecasting
- Trains a **Random Forest Regressor** (lag features) for 7-day forecasting
- Evaluates both models with **MAE, MSE, RMSE**
- Displays results in a **Flask web dashboard** with interactive charts

---

## 🗂 Project Structure

```
sales_forecasting_system/
├── data/
│   ├── generate_dataset.py      # Synthetic data generator
│   └── sales_data.csv           # Generated dataset (3 013 rows)
├── models/
│   ├── arima_model.pkl          # Saved ARIMA model
│   ├── rf_model.pkl             # Saved Random Forest model
│   ├── arima_forecast.csv       # 30-day ARIMA forecast
│   ├── rf_forecast.csv          # 7-day RF forecast
│   └── *_metrics.txt            # Evaluation metrics
├── notebooks/
│   └── Sales_Forecasting_Analysis.ipynb
├── app/
│   ├── app.py                   # Flask backend
│   ├── static/                  # Matplotlib PNG plots
│   └── templates/
│       └── index.html           # Web dashboard
├── main.py                      # Training pipeline
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

```bash
# 1. Clone / extract the project
cd sales_forecasting_system

# 2. (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate the dataset
cd data
python generate_dataset.py
cd ..
```

---

## 🚀 Running the Project

### Option A — Command line (train + forecast + save plots)
```bash
python main.py
```

### Option B — Web Dashboard
```bash
# Either pre-train first (Option A), or use the "Train Models" button in the UI
cd app
python app.py
# Open http://127.0.0.1:5000
```

---

## 🧮 Models Used

### ARIMA (AutoRegressive Integrated Moving Average)

$$y_t = c + \phi_1 y_{t-1} + \dots + \phi_p y_{t-p} + \varepsilon_t + \theta_1\varepsilon_{t-1} + \dots + \theta_q\varepsilon_{t-q}$$

| Parameter | Value | Meaning |
|-----------|-------|---------|
| p | 5 | Autoregressive order |
| d | 1 | Differencing (makes series stationary) |
| q | 2 | Moving-average order |

### Random Forest Regressor

- **300 estimators**, max depth 12
- **Lag features**: 1, 2, 3, 7, 14, 21, 30 days
- **Rolling statistics**: 7-day & 30-day mean/std
- **Calendar features**: weekday, month, quarter, year

---

## 📊 Evaluation Metrics

| Metric | Formula | Meaning |
|--------|---------|---------|
| MAE  | mean(\|y − ŷ\|) | Average absolute error |
| MSE  | mean((y − ŷ)²) | Penalises large errors |
| RMSE | √MSE | Same unit as target |

---

## 🖼 Generated Plots

| Plot | Description |
|------|-------------|
| `eda_trend.png` | Daily sales + monthly average |
| `eda_weekly.png` | Sales by day of week |
| `eda_monthly.png` | Sales by month |
| `eda_promo_holiday.png` | Effect of promotions & holidays |
| `eda_distributions.png` | Units sold & revenue histograms |
| `arima_test.png` | ARIMA actual vs predicted |
| `arima_forecast.png` | ARIMA 30-day future forecast |
| `rf_test.png` | RF actual vs predicted |
| `rf_forecast.png` | RF 7-day future forecast |
| `rf_importance.png` | Top feature importances |
| `model_comparison.png` | ARIMA vs RF on test set |

---

## 🛠 Technologies

| Category | Libraries |
|----------|-----------|
| Data     | `pandas`, `numpy` |
| Visualisation | `matplotlib`, `seaborn` |
| ML       | `scikit-learn` (Random Forest) |
| Time Series | `statsmodels` (ARIMA) |
| Web App  | `Flask` |
| Charts   | `Chart.js` (frontend) |

---

## 👨‍🎓 Academic Context

- **Project Title**: Sales Forecasting System using Machine Learning and Time Series Analysis  
- **Models**: ARIMA · Random Forest Regressor  
- **Evaluation**: MAE · MSE · RMSE  
- **Dataset**: Synthetic, 3 013 rows, realistic trend + seasonality  

---

*Built with ❤️ using Python · Flask · Statsmodels · Scikit-Learn*
