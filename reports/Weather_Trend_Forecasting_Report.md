# Global Weather Trend Forecasting & Environmental Analytics — Technical Report

> **PM Accelerator Mission (Product Manager Accelerator (PM Accelerator))**  
> The Product Manager Accelerator Program is designed to support PM professionals through every stage of their career. From students looking for entry-level jobs to Directors looking to take on a leadership role, our program has helped over hundreds of students fulfill their career aspirations. By making industry-leading tools and education available to individuals from all backgrounds, we level the playing field for future product leaders.  
> Website: [https://www.pmaccelerator.io/](https://www.pmaccelerator.io/) | LinkedIn: [https://www.linkedin.com/school/pmaccelerator/](https://www.linkedin.com/school/pmaccelerator/)

---

## 1. Abstract
This project builds a reproducible, leak-free data engineering, exploratory analytics, anomaly detection, and time-series forecasting pipeline on the World/Global Weather Repository (`43,884` city-level observations across `210` countries and `248` locations, spanning `2024-05-16` to `2024-12-29`). Using strict chronological splits and rolling-origin cross-validation over `last_updated`, **11 models and ensembles** are benchmarked on Global Mean Temperature (°C) and Global Mean Precipitation (mm), paired with empirical conformal residual prediction bands and explainable anomaly categorization.

## 2. Problem Statement
Meteorological observations exhibit strong seasonality, spatial heterogeneity, zero-inflated precipitation, and occasional sensor corruption (such as extreme negative sentinel codes or physically impossible wind spikes). Forecasting daily global trends requires disciplined preprocessing that cleans genuine sensor errors without discarding legitimate severe weather, strictly causal feature engineering, honest baseline comparisons, and calibrated uncertainty bounds.

## 3. Project Objectives
1. Implement a modular, reproducible preprocessing pipeline that preserves the raw CSV untouched and audits all cleaning actions.
2. Conduct thorough Exploratory Data Analysis (EDA) across temperature, precipitation, humidity, wind, and air quality.
3. Build strictly causal lagged/rolling/cyclical time-series features from `last_updated` and evaluate baselines, statistical models, ML regressors, and ensembles.
4. Quantify forecast uncertainty using empirical rolling-origin conformal residual bands instead of unverified Gaussian multipliers.
5. Provide explainable anomaly detection, model interpretability, automated `pytest` verification (including leakage tests), and an interactive Streamlit dashboard.

## 4. Dataset Description
- **Observations**: `43,884` rows × `41` raw columns (`43,884` rows after validation/deduplication).
- **Spatial Coverage**: `210` countries, `248` cities across 6 inhabited continents.
- **Date Range**: `2024-05-16` to `2024-12-29` (`225` observed full-coverage days; `2` partial-coverage snapshot days filtered; `2` missing/filtered calendar days interpolated).
- **Key Variables**: Temperature (`temperature_celsius`), Precipitation (`precip_mm`), Relative Humidity (`humidity`), Wind/Gust (`wind_kph`, `gust_kph`), Pressure (`pressure_mb`), Cloud Cover (`cloud`), UV Index (`uv_index`), and 8 Air Quality metrics (`PM2.5`, `PM10`, `CO`, `O3`, `NO2`, `SO2`, EPA/DEFRA indices).

## 5. Data Collection and Source
- **Source**: *World Weather Repository (Daily Updating)* curated by Nidula Elgiriyewithana on Kaggle (`nelgiriyewithana/global-weather-repository`), reproducible via `download_data.py` / `src/data_loader.py`.

## 6. Data Preprocessing
- **Missing Values & Text Hygiene**: Initial missing values = `0`; remaining after chronological per-city forward-fill + median fallback = `0`.
- **Duplicate Removal**: `0` exact `(country, location_name, last_updated_dt)` duplicates removed.
- **Sentinel & Sensor Error Isolation**: Replaced negative pollutant sentinels (`{'air_quality_Carbon_Monoxide': 1, 'air_quality_Sulphur_dioxide': 1}`) and physically impossible sensor errors (`{'wind_kph': 1, 'gust_kph': 1}`, e.g., raw wind max `2963.2 kph` -> `272.2 kph`; raw CO min `-9999.0` -> `81.0`).
- **Legitimate Extremes Preserved**: Statistical 3×IQR extreme flags (`{'temperature_celsius': 50, 'wind_kph': 38, 'precip_mm': 7250, 'pressure_mb': 130, 'humidity': 0, 'air_quality_PM2.5': 1582}`) are audited in `is_iqr_extreme` **without deleting or capping genuine storms or pollution events**.
- **Daily Time-Series Aggregation**: Missing raw calendar dates `['2024-07-22']` and partial snapshot days `['2024-07-21', '2024-12-29']` (<50% median station count) are explicitly flagged via `is_interpolated_day` and interpolated chronologically.

## 7. Exploratory Data Analysis
- **Summary**: Mean Temp = `23.69°C` (Median `25.8°C`), Mean Precip = `0.148 mm` (`66.07%` dry observations), Mean Humidity = `62.82%`, Mean Wind = `13.35 kph`.
- Global temperature is left-skewed (mean 23.69°C vs. median 25.80°C), reflecting dense tropical/northern-summer stations alongside colder high-latitude winter points.
- Precipitation is strongly zero-inflated: 66.1% of observations record 0.0 mm rainfall, while rainy events (33.9%) are right-skewed.
- Relative humidity correlates negatively with temperature (r = -0.399) and positively with precipitation (r = 0.186).
- UV index shows the strongest positive linear association with temperature (r = 0.564) due to solar irradiance.
- Monthly global mean temperature peaks around July (26.80°C) and declines through December because Northern Hemisphere landmass stations dominate global coverage.

![Temperature Overview](figures/eda_temperature_overview.png)
![Precipitation Overview](figures/eda_precipitation_overview.png)
![Humidity & Wind](figures/eda_humidity_and_wind.png)
![Correlation Heatmap](figures/eda_correlation_heatmap.png)
![Conditions & Monthly](figures/eda_conditions_and_monthly.png)
![Outliers & Relationships](figures/eda_outlier_and_relationships.png)

### Domain Insights (Climate, Air Quality, Spatial & Geographical)
- **Hemisphere Seasonal Inversion**: Global additive trend shifted from `24.97°C` (May 2024) to `17.24°C` (Dec 2024) due to Northern Hemisphere dominance.

           climate_zone  mean_temp  std_temp  mean_precip  mean_humidity  observations
Polar / Subpolar (>55°)      13.52      8.48         0.10          69.78          1817
Subtropical (23.5°-35°)      26.52      9.41         0.06          46.61          6536
    Temperate (35°-55°)      19.57     10.36         0.10          57.83         13767
      Tropical (<23.5°)      26.30      4.79         0.21          70.27         21764

    continent  mean_temp_c  mean_precip_mm  mean_humidity  mean_wind_kph  mean_pm25  countries  observations
       Africa        27.36            0.13          54.01          14.26      19.82         53         11492
         Asia        26.12            0.17          54.38          12.74      36.75         52         10994
      Oceania        23.78            0.25          84.13          15.77       5.99         14          2930
North America        23.57            0.16          84.26          12.91      12.21         24          4474
South America        19.58            0.13          78.69           8.15      34.85         16          3363
       Europe        18.56            0.11          61.17          14.16      13.97         52         10631

![Climate Decomposition](figures/climate_decomposition.png)
![Hemisphere Trends](figures/climate_hemisphere_trends.png)
![Environmental Impact](figures/environmental_impact.png)
![Spatial Global Map](figures/spatial_global_map.png)
![Geographical Patterns](figures/geographical_patterns.png)

## 8. Feature Engineering
- **Strictly Causal Lagged & Rolling Features**: Lags `t-1, t-2, t-3, t-7, t-14`; rolling means/stds (`3, 7, 14` days) and 7-day EMA computed exclusively on `target.shift(1)` so zero future data enters any feature row.
- **Momentum & Exogenous Lags**: 1-day difference (`diff1`), 7-day momentum (`lag1 - lag7`), and `t-1` atmospheric covariates (`humidity`, `pressure_mb`, `cloud`, `wind_kph` / `temperature_celsius`).
- **Cyclical Calendar Encoding**: Sine/cosine projections of `day_of_year` and `day_of_week`.

## 9. Machine Learning Methodology
- **Strict 3-Way Chronological Split**: Pre-test window (first 80% of dates) split into Train (75%) and Validation (25%) for ensemble weight selection; final Holdout Test (last 20% of dates) evaluated once without tuning.
- **Rolling-Origin Cross-Validation**: 4-fold expanding-window `TimeSeriesSplit` strictly inside the pre-test window (`CV_Mean_RMSE` ± `CV_Std_RMSE`).
- **Residual Target Formulation for Trees**: Temperature tree models predict 1-step change (`y_t - y_{t-1}`) and add `y_{t-1}` back, preventing tree leaf bounds from failing to extrapolate down seasonal cooling trends.

## 10. Forecasting Models
- **Baselines**: Naive Persistence (`t-1`), 7-Day Moving Average, Ridge Regression (with `StandardScaler`).
- **Statistical Time-Series**: Holt-Winters Additive Exponential Smoothing (`period=7`), SARIMAX `(1,1,1)(1,0,1,7)` (parameters fit on train, state filtered sequentially).
- **Tree & Gradient Boosting ML**: Random Forest, HistGradientBoosting, XGBoost, LightGBM.
- **Ensembles**: Inverse-RMSE Weighted Hybrid Top-3 and Stacking Ridge Meta-Learner (weights learned strictly on Validation).

## 11. Model Evaluation
Metrics reported transparently including negative R² where models underperform the test mean:
- **MAE / RMSE**: Scale-aware error in °C or mm (RMSE penalizes large misses more heavily).
- **MAPE / sMAPE**: MAPE is reported for temperature (always > 0.5°C globally); bounded **sMAPE** is automatically used for precipitation because values near 0 mm make classical MAPE mathematically unstable.
- **R² & Directional Accuracy**: Variance explained relative to test mean and fraction of correct day-over-day sign moves.

### Temperature Forecasting Leaderboard
                      Target                       Model    MAE   RMSE  Val_RMSE  CV_Mean_RMSE  CV_Std_RMSE  Pct_Error_% Pct_Metric_Type     R2  Directional_Acc_%
Global Mean Temperature (°C)    SARIMAX (1,1,1)(1,0,1,7) 0.2275 0.2897    0.2634           NaN          NaN         1.26            MAPE 0.7816              57.14
Global Mean Temperature (°C)                     XGBoost 0.2166 0.2950    0.2497        0.3709       0.0928         1.20            MAPE 0.7735              57.14
Global Mean Temperature (°C)               Random Forest 0.2206 0.2952    0.2459        0.3385       0.1110         1.22            MAPE 0.7732              59.52
Global Mean Temperature (°C)     Naive Persistence (t-1) 0.2260 0.2953       NaN        0.2813       0.0555         1.25            MAPE 0.7731               0.00
Global Mean Temperature (°C)   Holt-Winters ExpSmoothing 0.2253 0.2972    0.2549           NaN          NaN         1.24            MAPE 0.7701              57.14
Global Mean Temperature (°C)     Ensemble (Hybrid Top-3) 0.2240 0.3016    0.2403           NaN          NaN         1.24            MAPE 0.7632              59.52
Global Mean Temperature (°C)                    LightGBM 0.2320 0.3019    0.2686        0.3399       0.0953         1.28            MAPE 0.7628              59.52
Global Mean Temperature (°C)        HistGradientBoosting 0.2362 0.3096    0.3419        0.3677       0.0989         1.30            MAPE 0.7505              54.76
Global Mean Temperature (°C)   Ensemble (Stacking Ridge) 0.2466 0.3197       NaN           NaN          NaN         1.36            MAPE 0.7340              54.76
Global Mean Temperature (°C) Ridge Regression (Baseline) 0.2530 0.3315    0.2449        0.6257       0.5453         1.40            MAPE 0.7140              61.90
Global Mean Temperature (°C)      Moving Average (7-Day) 0.3110 0.3879       NaN           NaN          NaN         1.74            MAPE 0.6084              61.90

### Precipitation Forecasting Leaderboard
                        Target                       Model    MAE   RMSE  Val_RMSE  CV_Mean_RMSE  CV_Std_RMSE  Pct_Error_% Pct_Metric_Type      R2  Directional_Acc_%
Global Mean Precipitation (mm) Ridge Regression (Baseline) 0.0272 0.0377    0.0651        0.0608       0.0047        22.49           sMAPE  0.0988              73.81
Global Mean Precipitation (mm)    SARIMAX (1,1,1)(1,0,1,7) 0.0303 0.0403    0.0634           NaN          NaN        24.96           sMAPE -0.0310              66.67
Global Mean Precipitation (mm)   Ensemble (Stacking Ridge) 0.0324 0.0416       NaN           NaN          NaN        26.62           sMAPE -0.0998              64.29
Global Mean Precipitation (mm)      Moving Average (7-Day) 0.0306 0.0421       NaN           NaN          NaN        25.02           sMAPE -0.1246              64.29
Global Mean Precipitation (mm)   Holt-Winters ExpSmoothing 0.0334 0.0438    0.0624           NaN          NaN        27.20           sMAPE -0.2175              71.43
Global Mean Precipitation (mm)               Random Forest 0.0384 0.0455    0.0659        0.0554       0.0093        30.01           sMAPE -0.3160              54.76
Global Mean Precipitation (mm)     Ensemble (Hybrid Top-3) 0.0381 0.0471    0.0601           NaN          NaN        29.99           sMAPE -0.4078              52.38
Global Mean Precipitation (mm)                    LightGBM 0.0381 0.0492    0.0645        0.0536       0.0088        29.51           sMAPE -0.5336              54.76
Global Mean Precipitation (mm)        HistGradientBoosting 0.0409 0.0523    0.0621        0.0523       0.0079        31.15           sMAPE -0.7376              54.76
Global Mean Precipitation (mm)     Naive Persistence (t-1) 0.0383 0.0525       NaN        0.0670       0.0142        29.97           sMAPE -0.7472               0.00
Global Mean Precipitation (mm)                     XGBoost 0.0471 0.0573    0.0626        0.0582       0.0068        35.07           sMAPE -1.0822              52.38

![Model RMSE Comparison](figures/model_rmse_comparison.png)

## 12. Ensemble Learning Analysis
- **Temperature**: No — the single model **SARIMAX (1,1,1)(1,0,1,7)** (`0.2897°C`) outperformed the best ensemble (`0.3016°C`). Ensembling is therefore reported transparently as a variance-reduction benchmark rather than forced as the winner. (Validation weights: `{'Ridge Regression (Baseline)': 0.339, 'Random Forest': 0.336, 'XGBoost': 0.326}`)
- **Precipitation**: No — the single model **Ridge Regression (Baseline)** (`0.0377 mm`) outperformed the best ensemble (`0.0416 mm`). Global mean daily rainfall is noisy and near-stationary, favoring simple regularized linear/state-space models. (Validation weights: `{'HistGradientBoosting': 0.336, 'Holt-Winters ExpSmoothing': 0.333, 'XGBoost': 0.331}`)

## 13. Anomaly Detection
- **Multivariate Isolation Forest** (`contamination=0.02`): Flagged `881` observations (`2.01%`). Category breakdown: `{'Genuine Extreme Weather Event': 613, 'Severe Air Quality Episode': 265, 'Sensor Error / Invalid Reading': 3}`.
- **Temporal 14-Day Rolling Z-Score** (`|Z| > 2.0`): Flagged `2` global temperature anomaly days and `8` precipitation anomaly days.
- **Distinction**: Sensor glitches (e.g., impossible wind >410 kph or negative CO `-9999`) are separated from genuine severe pollution episodes and real extreme weather events.

            country  location_name     last_updated  temperature_celsius  eval_wind_kph  eval_pm25  anomaly_score               anomaly_category                 primary_driver
           Kiribati         Tarawa 2024-07-17 00:45                 28.6           19.1      0.500       0.200394 Sensor Error / Invalid Reading     Extreme UV Index (Z=-1.03)
Antigua and Barbuda   Saint John's 2024-06-11 10:00                 30.3           16.9      2.300       0.200394 Sensor Error / Invalid Reading     Extreme UV Index (Z=-1.03)
            Burundi      Bujumbura 2024-06-23 15:45                 22.5         2963.2      5.300       0.200394 Sensor Error / Invalid Reading    High Wind Speed (Z=+178.84)
            Vietnam          Hanoi 2024-09-07 19:00                 26.2           56.2      9.435       0.150394  Genuine Extreme Weather Event Heavy Precipitation (Z=+43.14)
              Chile       Santiago 2024-06-13 10:00                 11.2            9.0    338.500       0.148767     Severe Air Quality Episode         Severe PM2.5 (Z=+6.90)
         Bangladesh          Dhaka 2024-05-27 20:30                 25.3           52.6     19.300       0.142658  Genuine Extreme Weather Event Heavy Precipitation (Z=+14.02)
              Japan          Tokyo 2024-11-02 18:15                 18.1           37.1     99.160       0.133580  Genuine Extreme Weather Event Heavy Precipitation (Z=+18.43)
        New Zealand     Wellington 2024-09-01 00:00                 16.3           54.0      2.500       0.128570  Genuine Extreme Weather Event  Heavy Precipitation (Z=+9.58)
              Japan          Tokyo 2024-05-28 23:30                 22.8           56.9      2.500       0.116540  Genuine Extreme Weather Event  Heavy Precipitation (Z=+4.73)
          Guatemala Guatemala City 2024-06-16 07:45                 16.9           11.2    183.900       0.115852     Severe Air Quality Episode  Heavy Precipitation (Z=+9.31)

![Anomaly Detection](figures/anomaly_detection.png)

## 14. Model Interpretability
- Evaluated via chronological holdout **Permutation Importance** (RMSE increase when shuffling each feature) alongside native model weights—kept on separate scales without misleading cross-model averaging.

### Best Temperature ML Forecaster Permutation Importance
                        feature  Permutation_RMSE_Increase  Permutation_RMSE_Std  Standardized_Ridge_Coef
      temperature_celsius_diff1                    0.02491               0.01639                  0.09690
                        dow_sin                    0.00822               0.00366                  0.03204
       temperature_celsius_lag7                    0.00792               0.01225                  0.25264
temperature_celsius_roll14_mean                    0.00722               0.00710                  0.29107
  temperature_celsius_momentum7                    0.00331               0.01916                  0.19383
               pressure_mb_lag1                    0.00050               0.00022                  0.00133
                  humidity_lag1                    0.00023               0.00028                 -0.00465
 temperature_celsius_roll14_std                    0.00021               0.00030                  0.00331

### Best Precipitation ML Forecaster Permutation Importance
                 feature  Permutation_RMSE_Increase  Permutation_RMSE_Std  Native_Weight
        pressure_mb_lag1                    0.00140               0.00181            0.0
    precip_mm_roll14_std                    0.00062               0.00040            0.0
     precip_mm_roll7_std                    0.00045               0.00024            0.0
              cloud_lag1                    0.00022               0.00063            0.0
                 dow_cos                    0.00008               0.00009            0.0
                 doy_cos                    0.00000               0.00000            0.0
   precip_mm_roll14_mean                    0.00000               0.00000            0.0
temperature_celsius_lag1                    0.00000               0.00000            0.0

### Physical Cross-Sectional Temperature Drivers (Chronological Split)
          feature  Permutation_RMSE_Impact_C  Permutation_Std_C  RF_Impurity_Share  Standardized_Ridge_Coef_C
         latitude                     5.7047             0.0750             0.2239                    -0.9556
         uv_index                     2.5356             0.0845             0.4773                     2.7784
      pressure_mb                     2.3026             0.0486             0.1520                    -3.5438
        longitude                     0.5301             0.0255             0.0295                     0.4212
         humidity                     0.3112             0.0126             0.0368                    -1.4666
         wind_kph                     0.1592             0.0077             0.0113                    -0.1899
        precip_mm                     0.0203             0.0055             0.0100                     0.0668
air_quality_Ozone                     0.0186             0.0060             0.0091                    -0.0176
air_quality_PM2.5                     0.0116             0.0049             0.0098                    -0.3162
    visibility_km                     0.0109             0.0015             0.0019                     0.3659

![Forecast Interpretability](figures/forecast_interpretability.png)
![Physical Feature Importance](figures/feature_importance.png)

## 15. Forecast Results & Uncertainty Quantification
- **Uncertainty Methodology**: Rather than assuming Gaussian `1.96 * RMSE * sqrt(h)` intervals, we compute **empirical rolling-origin conformal residual bands (nominal 80%)** from multi-step recursive errors on the pre-test window, enforced monotonically non-decreasing with horizon `h`.
- **Temperature Calibration**: `20` pre-test origins, empirical calibration coverage = `80.4%`.
- **Precipitation Calibration**: `20` pre-test origins, empirical calibration coverage = `87.1%`.
- **Distinction**: These are finite-sample **empirical prediction bands** around recursive forecasts, not parametric confidence intervals for mean parameters.

![Forecasting Models and 14-Day Horizon](figures/forecasting_models_and_future.png)

## 16. Limitations
- **Short Historical Span (~7.5 months / 228 calendar days)**: Because the dataset covers May–December 2024 rather than multiple full years, annual seasonality (year-over-year cycles) cannot be learned empirically by models.
- **Global Aggregation Smoothing**: Averaging 248 cities cancels localized storm signals, making global daily precipitation noisy (`R²` near 0) and explaining why simple baselines perform competitively.
- **Recursive Drift**: Multi-step recursive predictions rely only on target lags and calendar encodings because future exogenous weather covariates are unknown at forecast time.

## 17. Future Improvements
1. Ingest multi-year historical archives (3–5+ years) so annual Fourier/SARIMAX seasonality can be validated across full seasonal cycles.
2. Train hierarchical/spatial graph or panel models grouped by Koppen climate zone rather than a single global mean.
3. Incorporate Numerical Weather Prediction (NWP) forecast covariates and probabilistic quantile regression (e.g., LightGBM quantile loss).

## 18. Conclusion
This assessment demonstrates an end-to-end, reproducible weather analytics and forecasting system grounded in statistical discipline: raw data preservation, physical vs. statistical outlier separation, strictly causal features, chronological validation, honest model reporting (including where simple models beat ensembles), empirical conformal prediction bands, and automated unit/leakage tests.
