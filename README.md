# Smart Energy Consumption Forecasting Using Machine Learning

A complete, beginner-friendly time-series regression project using the UCI Individual Household Electric Power Consumption dataset.

## What this project does

- Downloads the public UCI dataset (or reads a local copy).
- Cleans missing and invalid readings.
- Resamples minute readings to hourly average active power (kW).
- Explores hourly, daily, weekly and monthly consumption patterns.
- Creates calendar, lag and rolling-average features without using future values.
- Trains Linear Regression, Decision Tree, Random Forest and Gradient Boosting regressors.
- Evaluates models using chronological train/test splitting.
- Saves the best model, metrics, charts and a report.
- Forecasts the next hour and the next 24 hours.
- Includes an optional Streamlit dashboard.

## Dataset

**Individual Household Electric Power Consumption**, UCI Machine Learning Repository.

Official page: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

Citation: Hebrail, G. & Berard, A. (2006). *Individual Household Electric Power Consumption* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C58K54

The dataset contains 2,075,259 one-minute records from one household in Sceaux, France, from December 2006 to November 2010. It contains missing readings. The target used here is hourly mean `Global_active_power`, measured in kW. This is a household-level demonstration, not a city-wide demand model.

## 1. Setup

Use Python 3.10 or newer.

Windows:
```bash
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 2. Run the complete project

```bash
python run_project.py
```

The script downloads and extracts the UCI data into `data/` if it is not already present. The original text file is large; allow time and disk space for the download and processing.

If automatic download is blocked:
1. Open the official UCI dataset page above.
2. Download the dataset archive.
3. Extract `household_power_consumption.txt` into the project's `data/` folder.
4. Run `python run_project.py` again.

For a quick software test without downloading the real dataset:
```bash
python run_project.py --demo
```
**Important:** Demo mode creates clearly labelled synthetic sample data. Do not use demo metrics as real research results or submit them as results from the UCI dataset.

## 3. Run the notebook

```bash
jupyter notebook Smart_Energy_Forecasting.ipynb
```
Run the cells from top to bottom. The notebook calls the same reproducible pipeline as the Python script.

## 4. Optional dashboard

After a successful real-data run:
```bash
streamlit run dashboard.py
```

## Output files

After the pipeline completes:
- `outputs/metrics.csv` — model comparison table.
- `outputs/predictions.csv` — actual and predicted test-period values.
- `outputs/next_24_hours_forecast.csv` — future hourly forecasts.
- `outputs/project_report.md` — report with actual run metrics.
- `outputs/figures/` — EDA and prediction charts.
- `models/best_energy_model.joblib` — fitted best model.
- `models/model_metadata.json` — feature names, target and selected model.

## Methodology notes

- The data is sorted chronologically before resampling and modelling.
- Missing target readings are time-interpolated, then remaining gaps are dropped.
- Extreme values are inspected with plots and summary statistics; the pipeline does not blindly delete legitimate peaks.
- The final 20% of the time series is held out as test data. No random split is used.
- Lag and rolling features use only current or earlier observations.
- The target is the next hour's hourly mean active power.
- The 24-hour forecast is recursive: each prediction is fed into the next forecast step. Uncertainty generally increases farther into the future.
- `Voltage`, current and sub-meter measurements are not used as future predictors because those values would not necessarily be known at forecast time. This avoids an unrealistic evaluation.
- MAPE is reported only for observations with actual demand above a small threshold, because percentage error is unstable near zero.

## GitHub upload

Create a new GitHub repository, then from this folder run:
```bash
git init
git add .
git commit -m "Complete smart energy forecasting project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```
Do not upload the large raw dataset unless you have checked the repository size and dataset redistribution terms. Link to the official UCI source instead.

## Limitations and future work

- Historical data is from one household in France and ends in 2010.
- Weather, occupancy and appliance schedules are not included.
- The model learns historical patterns; it cannot anticipate unusual events or sudden lifestyle changes.
- Future improvements could include current local smart-meter data, weather features, SARIMA/Prophet/LSTM models, prediction intervals and a larger multi-household dataset.
