"""
Smart Energy Consumption Forecasting
Run: python run_project.py
Demo only: python run_project.py --demo
"""
from pathlib import Path
import argparse, json, zipfile, urllib.request, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
MODEL_DIR = ROOT / "models"
RAW_NAME = "household_power_consumption.txt"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"

for folder in (DATA_DIR, OUT_DIR, FIG_DIR, MODEL_DIR):
    folder.mkdir(parents=True, exist_ok=True)

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid")


def make_demo_data():
    """Create synthetic hourly readings for a software smoke test only."""
    rng = np.random.default_rng(42)
    idx = pd.date_range("2023-01-01", periods=24 * 500, freq="h")
    hour = idx.hour.to_numpy()
    weekly = idx.dayofweek.to_numpy()
    daily_shape = 0.45 + 0.28 * np.sin((hour - 7) * np.pi / 12) ** 2
    evening_peak = 0.7 * np.exp(-((hour - 19) / 3.0) ** 2)
    weekend = np.where(weekly >= 5, 0.12, 0.0)
    noise = rng.normal(0, 0.08, len(idx))
    values = np.clip(0.65 + daily_shape + evening_peak + weekend + noise, 0.15, None)
    return pd.Series(values, index=idx, name="Global_active_power")


def download_dataset():
    target = DATA_DIR / RAW_NAME
    if target.exists():
        print(f"Using local dataset: {target}")
        return target

    archive = DATA_DIR / "uci_household_power.zip"
    print("Downloading the UCI dataset (about 20 MB compressed)...")
    try:
        urllib.request.urlretrieve(UCI_ZIP_URL, archive)
        with zipfile.ZipFile(archive, "r") as zf:
            member = next((n for n in zf.namelist() if n.endswith(RAW_NAME)), None)
            if member is None:
                raise FileNotFoundError(f"{RAW_NAME} was not found in the downloaded archive.")
            with zf.open(member) as src, target.open("wb") as dst:
                dst.write(src.read())
        archive.unlink(missing_ok=True)
        return target
    except Exception as exc:
        archive.unlink(missing_ok=True)
        raise RuntimeError(
            "Automatic download failed. Download the archive from "
            "https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption "
            f"and place {RAW_NAME} inside the data folder. Original error: {exc}"
        )


def load_real_data():
    path = download_dataset()
    print("Reading minute-level data. This may take a little while...")
    df = pd.read_csv(path, sep=";", na_values=["?"], low_memory=False)
    df["datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        dayfirst=True, errors="coerce"
    )
    df["Global_active_power"] = pd.to_numeric(df["Global_active_power"], errors="coerce")
    df = df.dropna(subset=["datetime"]).sort_values("datetime")
    df = df.drop_duplicates(subset=["datetime"]).set_index("datetime")
    # Hourly mean power in kW. Interpolation fills short gaps after resampling.
    hourly = df["Global_active_power"].resample("h").mean()
    hourly = hourly.interpolate(method="time", limit=6).dropna()
    hourly.name = "power_kw"
    return hourly


def create_features(series):
    """At timestamp t, predict power at t+1 using information available by t."""
    frame = pd.DataFrame({"target": series.shift(-1)}, index=series.index)
    dt = frame.index
    frame["hour"] = dt.hour
    frame["day"] = dt.day
    frame["day_of_week"] = dt.dayofweek
    frame["month"] = dt.month
    frame["year"] = dt.year
    frame["week_number"] = dt.isocalendar().week.astype(int).to_numpy()
    frame["is_weekend"] = (dt.dayofweek >= 5).astype(int)
    frame["lag_1"] = series
    frame["lag_24"] = series.shift(24)
    frame["lag_168"] = series.shift(168)
    frame["rolling_mean_24"] = series.rolling(24).mean()
    frame["rolling_mean_168"] = series.rolling(168).mean()
    frame["rolling_std_24"] = series.rolling(24).std()
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    return frame


def save_eda(series):
    # Overall time series
    fig, ax = plt.subplots(figsize=(14, 4))
    series.plot(ax=ax, linewidth=0.6)
    ax.set(title="Hourly Average Electricity Demand Over Time",
           xlabel="Date", ylabel="Average active power (kW)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "01_hourly_consumption.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(series.to_numpy(), bins=50, edgecolor="black", alpha=0.75)
    ax.set(title="Distribution of Hourly Electricity Demand", xlabel="Average active power (kW)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "02_consumption_distribution.png", dpi=150); plt.close(fig)

    by_hour = series.groupby(series.index.hour).mean()
    fig, ax = plt.subplots(figsize=(10, 4))
    by_hour.plot(kind="bar", ax=ax)
    ax.set(title="Average Demand by Hour of Day", xlabel="Hour", ylabel="Average active power (kW)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "03_hourly_pattern.png", dpi=150); plt.close(fig)

    by_day = series.groupby(series.index.dayofweek).mean()
    fig, ax = plt.subplots(figsize=(9, 4))
    by_day.plot(kind="bar", ax=ax)
    ax.set(title="Average Demand by Day of Week", xlabel="Day (0=Monday)", ylabel="Average active power (kW)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "04_weekday_pattern.png", dpi=150); plt.close(fig)

    by_month = series.groupby(series.index.month).mean()
    fig, ax = plt.subplots(figsize=(9, 4))
    by_month.plot(kind="bar", ax=ax)
    ax.set(title="Average Demand by Month", xlabel="Month", ylabel="Average active power (kW)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "05_monthly_pattern.png", dpi=150); plt.close(fig)

    pivot = pd.DataFrame({"power": series, "hour": series.index.hour,
                          "day": series.index.dayofweek}).pivot_table(
        index="day", columns="hour", values="power", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(13, 4))
    sns.heatmap(pivot, cmap="YlOrRd", ax=ax)
    ax.set(title="Average Electricity Demand: Day of Week vs Hour",
           xlabel="Hour of day", ylabel="Day (0=Monday)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "06_day_hour_heatmap.png", dpi=150); plt.close(fig)


def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    mask = np.abs(y_true) > 0.1
    mape = (np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
            if mask.any() else np.nan)
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2, "MAPE_percent": mape}


def recursive_forecast(model, history, feature_columns, steps=24):
    hist = history.copy()
    rows = []
    for _ in range(steps):
        t = hist.index[-1]
        next_t = t + pd.Timedelta(hours=1)
        vals = {
            "hour": t.hour, "day": t.day, "day_of_week": t.dayofweek,
            "month": t.month, "year": t.year, "week_number": int(t.isocalendar().week),
            "is_weekend": int(t.dayofweek >= 5),
            "lag_1": hist.iloc[-1], "lag_24": hist.iloc[-24],
            "lag_168": hist.iloc[-168],
            "rolling_mean_24": hist.iloc[-24:].mean(),
            "rolling_mean_168": hist.iloc[-168:].mean(),
            "rolling_std_24": hist.iloc[-24:].std()
        }
        X_next = pd.DataFrame([vals], columns=feature_columns)
        pred = float(model.predict(X_next)[0])
        pred = max(0.0, pred)
        rows.append({"datetime": next_t, "predicted_power_kw": pred})
        hist.loc[next_t] = pred
    return pd.DataFrame(rows).set_index("datetime")


def write_report(series, metrics, best_name, forecast, demo):
    peak_time = forecast["predicted_power_kw"].idxmax()
    peak_value = forecast["predicted_power_kw"].max()
    top_hour = int(series.groupby(series.index.hour).mean().idxmax())
    high_month = int(series.groupby(series.index.month).mean().idxmax())
    report = f"""# Project Report: Smart Energy Consumption Forecasting Using Machine Learning

## 1. Introduction
Electricity demand changes with household routines and time. Forecasting demand can support energy planning and reduce avoidable consumption. This project uses historical household electricity readings and regression algorithms to predict the next hour's average active power.

## 2. Objectives
- Prepare and explore historical electricity readings.
- Identify hourly, weekly and monthly patterns.
- Build regression models using past demand and calendar features.
- Compare models using regression metrics.
- Forecast the next 24 hours and identify the predicted peak period.

## 3. Dataset
Source: UCI Machine Learning Repository, Individual Household Electric Power Consumption.
The dataset contains minute-level measurements from one household in Sceaux, France, between December 2006 and November 2010. The modelling target is hourly mean Global Active Power in kilowatts (kW).
{"**IMPORTANT: this report was generated in DEMO mode using synthetic data. Replace it with a real-data run before submission.**" if demo else "The results below were generated from the downloaded or locally supplied UCI dataset."}

## 4. Preprocessing
- Combined date and time into a datetime index.
- Converted power readings to numeric values; invalid markers were treated as missing.
- Sorted records chronologically and removed duplicate timestamps.
- Resampled minute readings to hourly mean active power.
- Interpolated short missing gaps and removed remaining incomplete rows.
- Retained legitimate high-demand readings rather than deleting peaks automatically.

## 5. Exploratory Data Analysis
Charts are saved in `outputs/figures/`. They show the time series, demand distribution, hourly and weekday patterns, monthly averages and a day-hour heatmap.
- Highest average hour of day in this dataset: **{top_hour}:00**.
- Month with highest average demand: **{high_month}**.

## 6. Feature Engineering
Calendar features: hour, day, weekday, month, year, week number and weekend flag.
Historical features: previous hour, previous 24 hours, previous 168 hours, 24-hour rolling mean, 168-hour rolling mean and 24-hour rolling standard deviation.
All lag and rolling features use current or earlier observations. The target is the following hour.

## 7. Algorithms
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

## 8. Evaluation
The final 20% of observations were used as a chronological test set. No random shuffling was used.
{metrics.to_markdown(index=False)}

The selected model was **{best_name}**, based on the lowest test RMSE. MAE and RMSE are measured in kW. R² describes the proportion of test-set variance explained by the model. MAPE is calculated only where actual demand is above 0.1 kW.

## 9. Future Forecast
The model generated a recursive 24-hour forecast. The predicted peak in this forecast window is **{peak_value:.3f} kW** at **{peak_time}**. Forecasts farther into the future can accumulate error because earlier predictions become later inputs.

## 10. Recommendations
- Review the hourly and day-hour plots to identify recurring high-demand periods.
- Schedule flexible high-energy activities outside peak periods when practical.
- Turn off unused equipment and use efficient appliances.
- Electricity providers can use aggregated forecasts to plan generation and grid capacity; this single-household model should not be treated as a grid-wide forecast.

## 11. Limitations
- The source covers one household in France and ends in 2010.
- No weather, occupancy or appliance-calendar variables are included.
- Unusual events and changes in household behaviour may not be predicted.
- Recursive forecasts become less certain farther into the future.

## 12. Future Improvements
Use recent multi-household smart-meter data, add weather information, compare with SARIMA/Prophet/LSTM, estimate prediction intervals and deploy a dashboard for live data.

## 13. Dataset Reference
Hebrail, G. & Berard, A. (2006). *Individual Household Electric Power Consumption* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C58K54
"""
    (OUT_DIR / "project_report.md").write_text(report, encoding="utf-8")


def run(demo=False):
    print("\nSMART ENERGY CONSUMPTION FORECASTING\n")
    series = make_demo_data() if demo else load_real_data()
    series = series[~series.index.duplicated(keep="first")].sort_index()
    if len(series) < 24 * 14:
        raise ValueError("Not enough hourly observations. At least two weeks are required.")

    print(f"Hourly records: {len(series):,}")
    print(f"Date range: {series.index.min()} to {series.index.max()}")
    print(f"Missing values after cleaning: {series.isna().sum()}")
    print(f"Mean / min / max kW: {series.mean():.3f} / {series.min():.3f} / {series.max():.3f}")

    series.to_frame("power_kw").to_csv(OUT_DIR / "hourly_cleaned_data.csv")
    save_eda(series)

    data = create_features(series)
    X = data.drop(columns="target")
    y = data["target"]
    split = int(len(data) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    if len(X_train) < 100 or len(X_test) < 20:
        raise ValueError("Not enough rows after feature creation for a reliable split.")

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, min_samples_leaf=4, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=120, max_depth=18, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42
        )
    }

    rows, fitted, predictions = [], {}, {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        fitted[name] = model
        predictions[name] = pred
        rows.append({"Model": name, **evaluate(y_test.to_numpy(), pred)})

    metrics = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    metrics.to_csv(OUT_DIR / "metrics.csv", index=False)
    best_name = metrics.iloc[0]["Model"]
    best_model = fitted[best_name]
    best_pred = predictions[best_name]

    pred_df = pd.DataFrame({
        "actual_power_kw": y_test,
        "predicted_power_kw": best_pred
    }, index=y_test.index)
    pred_df.to_csv(OUT_DIR / "predictions.csv")

    fig, ax = plt.subplots(figsize=(14, 5))
    pred_df.iloc[:min(24 * 7, len(pred_df))].plot(ax=ax)
    ax.set(title=f"Actual vs Predicted Electricity Demand — {best_name}",
           xlabel="Time", ylabel="Average active power (kW)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "07_actual_vs_predicted.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    metrics.set_index("Model")["RMSE"].plot(kind="bar", ax=ax)
    ax.set(title="Model Comparison by RMSE (lower is better)", xlabel="Model", ylabel="RMSE (kW)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "08_model_comparison.png", dpi=150); plt.close(fig)

    joblib.dump(best_model, MODEL_DIR / "best_energy_model.joblib")
    metadata = {
        "model_name": best_name,
        "target": "next_hour_mean_global_active_power_kw",
        "target_unit": "kW",
        "feature_columns": list(X.columns),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "demo_mode": bool(demo)
    }
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))

    # Forecast from full history with the best model.
    forecast = recursive_forecast(best_model, series, list(X.columns), steps=24)
    forecast.to_csv(OUT_DIR / "next_24_hours_forecast.csv")
    fig, ax = plt.subplots(figsize=(12, 4))
    forecast["predicted_power_kw"].plot(marker="o", ax=ax)
    ax.set(title="Next 24 Hours Forecast", xlabel="Forecast time", ylabel="Predicted average active power (kW)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "09_next_24_hours_forecast.png", dpi=150); plt.close(fig)

    write_report(series, metrics, best_name, forecast, demo)
    print("\nMODEL COMPARISON")
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nBest model: {best_name}")
    print("Saved model: models/best_energy_model.joblib")
    print("Report: outputs/project_report.md")
    print("Charts: outputs/figures/")
    if demo:
        print("\nDEMO MODE: these results are synthetic. Run without --demo for the UCI dataset.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Use synthetic data for a quick software test only")
    args = parser.parse_args()
    run(demo=args.demo)
