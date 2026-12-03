# Project Report: Smart Energy Consumption Forecasting Using Machine Learning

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
The results below were generated from the downloaded or locally supplied UCI dataset.

## 4. Preprocessing
- Combined date and time into a datetime index.
- Converted power readings to numeric values; invalid markers were treated as missing.
- Sorted records chronologically and removed duplicate timestamps.
- Resampled minute readings to hourly mean active power.
- Interpolated short missing gaps and removed remaining incomplete rows.
- Retained legitimate high-demand readings rather than deleting peaks automatically.

## 5. Exploratory Data Analysis
Charts are saved in `outputs/figures/`. They show the time series, demand distribution, hourly and weekday patterns, monthly averages and a day-hour heatmap.
- Highest average hour of day in this dataset: **20:00**.
- Month with highest average demand: **12**.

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
| Model             |      MAE |      MSE |     RMSE |       R2 |   MAPE_percent |
|:------------------|---------:|---------:|---------:|---------:|---------------:|
| Random Forest     | 0.338347 | 0.237106 | 0.486935 | 0.566215 |        45.1323 |
| Gradient Boosting | 0.349656 | 0.242554 | 0.492497 | 0.556249 |        46.8813 |
| Linear Regression | 0.391641 | 0.295364 | 0.543474 | 0.459632 |        53.3733 |
| Decision Tree     | 0.368047 | 0.295758 | 0.543836 | 0.458911 |        46.6159 |

The selected model was **Random Forest**, based on the lowest test RMSE. MAE and RMSE are measured in kW. R² describes the proportion of test-set variance explained by the model. MAPE is calculated only where actual demand is above 0.1 kW.

## 9. Future Forecast
The model generated a recursive 24-hour forecast. The predicted peak in this forecast window is **2.608 kW** at **2010-11-27 21:00:00**. Forecasts farther into the future can accumulate error because earlier predictions become later inputs.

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
