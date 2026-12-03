"""Optional Streamlit dashboard. Run after the main pipeline."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_energy_model.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"
HISTORY_PATH = ROOT / "outputs" / "hourly_cleaned_data.csv"
FORECAST_PATH = ROOT / "outputs" / "next_24_hours_forecast.csv"
METRICS_PATH = ROOT / "outputs" / "metrics.csv"

st.set_page_config(page_title="Smart Energy Forecast", layout="wide")
st.title("Smart Energy Consumption Forecasting")
st.caption("Educational forecasting dashboard based on historical household readings.")

if not all(p.exists() for p in [MODEL_PATH, META_PATH, HISTORY_PATH, FORECAST_PATH, METRICS_PATH]):
    st.warning("Run `python run_project.py` first to train the model and create dashboard files.")
    st.stop()

meta = json.loads(META_PATH.read_text())
if meta.get("demo_mode"):
    st.error("The saved model was trained in DEMO mode using synthetic data. Run the real dataset pipeline before using or submitting results.")

history = pd.read_csv(HISTORY_PATH, parse_dates=["datetime"], index_col="datetime")
forecast = pd.read_csv(FORECAST_PATH, parse_dates=["datetime"], index_col="datetime")
metrics = pd.read_csv(METRICS_PATH)

c1, c2, c3 = st.columns(3)
c1.metric("Selected model", meta["model_name"])
c2.metric("Historical hourly records", f"{len(history):,}")
c3.metric("Average demand", f"{history['power_kw'].mean():.3f} kW")

st.subheader("Historical hourly demand")
st.line_chart(history["power_kw"])

st.subheader("Model comparison")
st.dataframe(metrics, use_container_width=True)

st.subheader("Next 24 hours forecast")
st.line_chart(forecast["predicted_power_kw"])
peak_time = forecast["predicted_power_kw"].idxmax()
peak_value = forecast["predicted_power_kw"].max()
st.info(f"Predicted peak: {peak_value:.3f} kW at {peak_time}")

st.subheader("Forecast data")
st.dataframe(forecast, use_container_width=True)
