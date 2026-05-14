# Probabilistic Forecasting of Weather Informed PV Generation using Quantile Regression

**Author:** Moushan Rajiul Beg
**Background:** B.Sc. in Electrical and Electronic Engineering (EEE) | Master's Aspirant

---

## About the Project

This project implements probabilistic forecasting of solar photovoltaic (PV) power generation
using Linear Quantile Regression. Unlike conventional single-value (point) forecasting models,
this approach generates prediction intervals — capturing the uncertainty inherent in solar
generation due to weather variability and other noise factors in real-world time series data.

The model predicts three quantiles simultaneously:
  - Q0.1  →  Lower bound (10th percentile)
  - Q0.5  →  Median forecast (best estimate)
  - Q0.9  →  Upper bound (90th percentile)

Together, Q0.1 and Q0.9 form an 80% prediction interval, giving a probabilistic range
rather than a single deterministic output.

---

## Motivation

In real-world energy systems, solar PV output is highly variable due to cloud cover,
temperature fluctuations, and atmospheric conditions. A single predicted value fails to
communicate this uncertainty. Probabilistic forecasting addresses this by quantifying
how wide or narrow the uncertainty band is at each point in time — which is critical
for grid planning, energy storage scheduling, and reliability analysis.

This project was built as a hands-on learning exercise to understand the difference
between point forecasting and probabilistic forecasting, and to get practical experience
with quantile regression on real energy data.

---

## Dataset

Source: Kaggle — Solar Power Generation Data
  - Plant_1_Weather_Sensor_Data.csv
    Columns: DATE_TIME, PLANT_ID, SOURCE_KEY, AMBIENT_TEMPERATURE,
             MODULE_TEMPERATURE, IRRADIATION
    Resolution: 15-minute intervals | Duration: May 15 to June 17, 2020

  - Plant_1_Generation_Data.csv
    Columns: DATE_TIME, PLANT_ID, SOURCE_KEY, DC_POWER, AC_POWER,
             DAILY_YIELD, TOTAL_YIELD
    Resolution: 15-minute intervals | 22 inverters per timestamp

The two files are merged on DATE_TIME. AC power from all 22 inverters is aggregated
(summed) per timestamp to get total plant output, then normalized to a 0-1 scale.

---

## Features Used

  - hour            : Hour of day (continuous, e.g. 13.75 = 13:45)
  - IRRADIATION     : Solar irradiance at the sensor
  - AMBIENT_TEMPERATURE : Ambient air temperature

---

## Method

  Model     : Linear Quantile Regression (sklearn.linear_model.QuantileRegressor)
  Quantiles : [0.1, 0.5, 0.9]
  Split     : 80% training, 20% test (random, stratified by random_state=42)
  Loss fn   : Pinball Loss (asymmetric loss function — core of quantile regression)

The pinball loss penalizes under-prediction and over-prediction asymmetrically depending
on the quantile. For Q0.9, under-prediction is penalized heavily; for Q0.1, the opposite.
This asymmetry is what drives each model to learn a different quantile of the distribution.

---

## Evaluation Metrics

  Pinball Loss  : Measures accuracy of each quantile model. Lower is better.
  Coverage      : Percentage of actual values falling inside the 80% prediction interval.
                  Target is ~80%. Values close to 80% indicate a well-calibrated model.

Results on Plant 1 dataset:
  Pinball loss q=0.1 : 0.0026
  Pinball loss q=0.5 : 0.0057
  Pinball loss q=0.9 : 0.0026
  Coverage           : 84.5%

---

## Libraries Used

  numpy        : Numerical operations
  pandas       : Data loading and manipulation
  matplotlib   : Visualization
  scikit-learn : QuantileRegressor, train_test_split

---

## References

  - Kaggle Dataset : https://www.kaggle.com/datasets/anikannal/solar-power-generation-data
  - scikit-learn User Guide : https://scikit-learn.org/stable/user_guide.html
  - sklearn QuantileRegressor : https://scikit-learn.org/stable/modules/linear_model.html#quantile-regression

---

## How to Run

  1. Download both CSV files from Kaggle and update the file paths in the script.
  2. Install dependencies: pip install numpy pandas matplotlib scikit-learn
  3. Run: python Probabilistic_Forecasting.py

