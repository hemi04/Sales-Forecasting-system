"""
app/app.py  ──  Flask Web Application
======================================
Routes:
  /          → Home / dashboard
  /run       → Trigger model training (POST)
  /api/forecasts → JSON data for charts
"""

import os, sys, json, subprocess
import pandas as pd
from flask import Flask, render_template, jsonify, request

# ── Allow imports from parent directory ──────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app    = Flask(__name__, template_folder="templates", static_folder="static")
BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(BASE, "models")


# ── Helpers ───────────────────────────────────────────────────────────────────

def read_metrics(filename: str) -> dict:
    path = os.path.join(MODELS, filename)
    if not os.path.exists(path):
        return {}
    metrics = {}
    with open(path) as f:
        for line in f:
            k, v = line.strip().split("=")
            metrics[k] = float(v)
    return metrics


def load_forecast(filename: str) -> list[dict]:
    path = os.path.join(MODELS, filename)
    if not os.path.exists(path):
        return []
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%b %d")
    return df.to_dict(orient="records")


def models_exist() -> bool:
    return os.path.exists(os.path.join(MODELS, "arima_forecast.csv")) and \
           os.path.exists(os.path.join(MODELS, "rf_forecast.csv"))


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    trained = models_exist()
    return render_template("index.html", trained=trained)


@app.route("/api/forecasts")
def api_forecasts():
    arima_fc  = load_forecast("arima_forecast.csv")
    rf_fc     = load_forecast("rf_forecast.csv")
    arima_m   = read_metrics("arima_metrics.txt")
    rf_m      = read_metrics("random_forest_metrics.txt")

    return jsonify({
        "arima_forecast":   arima_fc,
        "rf_forecast":      rf_fc,
        "arima_metrics":    arima_m,
        "rf_metrics":       rf_m,
        "trained":          models_exist(),
    })


@app.route("/run", methods=["POST"])
def run_training():
    """Kick off the training pipeline."""
    try:
        main_script = os.path.join(BASE, "main.py")
        result = subprocess.run(
            [sys.executable, main_script],
            capture_output=True, text=True, timeout=600
        )
        if result.returncode == 0:
            return jsonify({"status": "ok", "message": "Training complete ✅"})
        else:
            return jsonify({"status": "error", "message": result.stderr[-800:]})
    except subprocess.TimeoutExpired:
        return jsonify({"status": "error", "message": "Training timed out (>10 min)"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})


if __name__ == "__main__":
    print("🚀  Flask app running at http://127.0.0.1:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
