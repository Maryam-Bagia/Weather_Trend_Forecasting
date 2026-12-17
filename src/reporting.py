"""Technical report generation (Markdown and self-contained HTML) with PM Accelerator mission."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import FIGURES_DIR, PM_ACCELERATOR_INFO, REPORTS_DIR, ensure_directories


def _img_to_base64(path: Path) -> str:
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def generate_reports(
    audit: dict[str, Any],
    eda_res: dict[str, Any],
    anomaly_res: dict[str, Any],
    climate_res: dict[str, Any],
    env_res: dict[str, Any],
    feat_res: dict[str, Any],
    spatial_res: dict[str, Any],
    forecast_res: dict[str, Any],
    interp_res: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Create comprehensive 18-section Markdown and self-contained HTML technical reports."""
    ensure_directories()

    temp_res = forecast_res["temperature"]
    precip_res = forecast_res["precipitation"]
    temp_metrics = temp_res["metrics_df"]
    precip_metrics = precip_res["metrics_df"]
    best_temp = temp_metrics.iloc[0]
    best_precip = precip_metrics.iloc[0]

    temp_ens_note = (
        f"Yes — best ensemble RMSE ({temp_res['best_ensemble_rmse']:.4f}°C) outperformed the best single model ({temp_res['best_single_model']}, {temp_res['best_single_rmse']:.4f}°C)."
        if temp_res["ensemble_beat_best_single"]
        else f"No — the single model **{temp_res['best_single_model']}** (`{temp_res['best_single_rmse']:.4f}°C`) outperformed the best ensemble (`{temp_res['best_ensemble_rmse']:.4f}°C`). Ensembling is therefore reported transparently as a variance-reduction benchmark rather than forced as the winner."
    )
    precip_ens_note = (
        f"Yes — best ensemble RMSE ({precip_res['best_ensemble_rmse']:.4f} mm) outperformed the best single model ({precip_res['best_single_model']}, {precip_res['best_single_rmse']:.4f} mm)."
        if precip_res["ensemble_beat_best_single"]
        else f"No — the single model **{precip_res['best_single_model']}** (`{precip_res['best_single_rmse']:.4f} mm`) outperformed the best ensemble (`{precip_res['best_ensemble_rmse']:.4f} mm`). Global mean daily rainfall is noisy and near-stationary, favoring simple regularized linear/state-space models."
    )

    continent_tbl = spatial_res["continent_summary"]
    climate_tbl = climate_res["climate_zone_summary"]
    imp_tbl = feat_res["importance_table"].head(10)
    top_anoms = anomaly_res["top_anomalies"].head(10)[
        [
            c
            for c in [
                "country",
                "location_name",
                "last_updated",
                "temperature_celsius",
                "eval_wind_kph",
                "eval_pm25",
                "anomaly_score",
                "anomaly_category",
                "primary_driver",
            ]
            if c in anomaly_res["top_anomalies"].columns
        ]
    ]

    temp_perm_tbl = interp_res["temperature"]["table"].head(8) if interp_res else pd.DataFrame()
    precip_perm_tbl = interp_res["precipitation"]["table"].head(8) if interp_res else pd.DataFrame()

    temp_unc = temp_res["uncertainty_meta"]
    precip_unc = precip_res["uncertainty_meta"]

    eda_obs_md = "\n".join(f"- {obs}" for obs in eda_res.get("observations", []))
    eda_obs_html = "".join(f"<li>{obs}</li>" for obs in eda_res.get("observations", []))

    md_lines = [
        "# Global Weather Trend Forecasting & Environmental Analytics — Technical Report",
        "",
        f"> **PM Accelerator Mission ({PM_ACCELERATOR_INFO['name']})**  ",
        f"> {PM_ACCELERATOR_INFO['mission']}  ",
        f"> Website: [{PM_ACCELERATOR_INFO['website']}]({PM_ACCELERATOR_INFO['website']}) | LinkedIn: [{PM_ACCELERATOR_INFO['linkedin']}]({PM_ACCELERATOR_INFO['linkedin']})",
        "",
        "---",
        "",
        "## 1. Abstract",
        f"This project builds a reproducible, leak-free data engineering, exploratory analytics, anomaly detection, and time-series forecasting pipeline on the World/Global Weather Repository (`{audit['initial_rows']:,}` city-level observations across `{audit['unique_countries']}` countries and `{audit['unique_locations']}` locations, spanning `{audit['date_start']}` to `{audit['date_end']}`). Using strict chronological splits and rolling-origin cross-validation over `last_updated`, **11 models and ensembles** are benchmarked on Global Mean Temperature (°C) and Global Mean Precipitation (mm), paired with empirical conformal residual prediction bands and explainable anomaly categorization.",
        "",
        "## 2. Problem Statement",
        "Meteorological observations exhibit strong seasonality, spatial heterogeneity, zero-inflated precipitation, and occasional sensor corruption (such as extreme negative sentinel codes or physically impossible wind spikes). Forecasting daily global trends requires disciplined preprocessing that cleans genuine sensor errors without discarding legitimate severe weather, strictly causal feature engineering, honest baseline comparisons, and calibrated uncertainty bounds.",
        "",
        "## 3. Project Objectives",
        "1. Implement a modular, reproducible preprocessing pipeline that preserves the raw CSV untouched and audits all cleaning actions.",
        "2. Conduct thorough Exploratory Data Analysis (EDA) across temperature, precipitation, humidity, wind, and air quality.",
        "3. Build strictly causal lagged/rolling/cyclical time-series features from `last_updated` and evaluate baselines, statistical models, ML regressors, and ensembles.",
        "4. Quantify forecast uncertainty using empirical rolling-origin conformal residual bands instead of unverified Gaussian multipliers.",
        "5. Provide explainable anomaly detection, model interpretability, automated `pytest` verification (including leakage tests), and an interactive Streamlit dashboard.",
        "",
        "## 4. Dataset Description",
        f"- **Observations**: `{audit['initial_rows']:,}` rows × `{audit['initial_cols']}` raw columns (`{audit['final_rows']:,}` rows after validation/deduplication).",
        f"- **Spatial Coverage**: `{audit['unique_countries']}` countries, `{audit['unique_locations']}` cities across 6 inhabited continents.",
        f"- **Date Range**: `{audit['date_start']}` to `{audit['date_end']}` (`{audit['unique_dates_observed']}` observed full-coverage days; `{audit['partial_days_filtered']}` partial-coverage snapshot days filtered; `{audit['missing_calendar_days_interpolated']}` missing/filtered calendar days interpolated).",
        "- **Key Variables**: Temperature (`temperature_celsius`), Precipitation (`precip_mm`), Relative Humidity (`humidity`), Wind/Gust (`wind_kph`, `gust_kph`), Pressure (`pressure_mb`), Cloud Cover (`cloud`), UV Index (`uv_index`), and 8 Air Quality metrics (`PM2.5`, `PM10`, `CO`, `O3`, `NO2`, `SO2`, EPA/DEFRA indices).",
        "",
        "## 5. Data Collection and Source",
        "- **Source**: *World Weather Repository (Daily Updating)* curated by Nidula Elgiriyewithana on Kaggle (`nelgiriyewithana/global-weather-repository`), reproducible via `download_data.py` / `src/data_loader.py`.",
        "",
        "## 6. Data Preprocessing",
        f"- **Missing Values & Text Hygiene**: Initial missing values = `{audit['initial_missing_values']}`; remaining after chronological per-city forward-fill + median fallback = `{audit['remaining_missing_values']}`.",
        f"- **Duplicate Removal**: `{audit['duplicates_removed']}` exact `(country, location_name, last_updated_dt)` duplicates removed.",
        f"- **Sentinel & Sensor Error Isolation**: Replaced negative pollutant sentinels (`{audit['sentinels_replaced']}`) and physically impossible sensor errors (`{audit['sensor_errors_corrected']}`, e.g., raw wind max `{audit['raw_wind_max_kph']:.1f} kph` -> `{audit['clean_wind_max_kph']:.1f} kph`; raw CO min `{audit['raw_co_min']:.1f}` -> `{audit['clean_co_min']:.1f}`).",
        f"- **Legitimate Extremes Preserved**: Statistical 3×IQR extreme flags (`{audit['statistical_iqr_outliers']}`) are audited in `is_iqr_extreme` **without deleting or capping genuine storms or pollution events**.",
        f"- **Daily Time-Series Aggregation**: Missing raw calendar dates `{audit['missing_calendar_dates_raw']}` and partial snapshot days `{audit['partial_days_filtered_dates']}` (<50% median station count) are explicitly flagged via `is_interpolated_day` and interpolated chronologically.",
        "",
        "## 7. Exploratory Data Analysis",
        f"- **Summary**: Mean Temp = `{eda_res['mean_temp_c']}°C` (Median `{eda_res['median_temp_c']}°C`), Mean Precip = `{eda_res['mean_precip_mm']} mm` (`{eda_res['dry_observation_pct']}%` dry observations), Mean Humidity = `{eda_res['mean_humidity_pct']}%`, Mean Wind = `{eda_res['mean_wind_kph']} kph`.",
        eda_obs_md,
        "",
        "![Temperature Overview](figures/eda_temperature_overview.png)",
        "![Precipitation Overview](figures/eda_precipitation_overview.png)",
        "![Humidity & Wind](figures/eda_humidity_and_wind.png)",
        "![Correlation Heatmap](figures/eda_correlation_heatmap.png)",
        "![Conditions & Monthly](figures/eda_conditions_and_monthly.png)",
        "![Outliers & Relationships](figures/eda_outlier_and_relationships.png)",
        "",
        "### Domain Insights (Climate, Air Quality, Spatial & Geographical)",
        f"- **Hemisphere Seasonal Inversion**: Global additive trend shifted from `{climate_res['trend_start_c']}°C` (May 2024) to `{climate_res['trend_end_c']}°C` (Dec 2024) due to Northern Hemisphere dominance.",
        "",
        climate_tbl.to_string(index=False),
        "",
        continent_tbl.to_string(index=False),
        "",
        "![Climate Decomposition](figures/climate_decomposition.png)",
        "![Hemisphere Trends](figures/climate_hemisphere_trends.png)",
        "![Environmental Impact](figures/environmental_impact.png)",
        "![Spatial Global Map](figures/spatial_global_map.png)",
        "![Geographical Patterns](figures/geographical_patterns.png)",
        "",
        "## 8. Feature Engineering",
        "- **Strictly Causal Lagged & Rolling Features**: Lags `t-1, t-2, t-3, t-7, t-14`; rolling means/stds (`3, 7, 14` days) and 7-day EMA computed exclusively on `target.shift(1)` so zero future data enters any feature row.",
        "- **Momentum & Exogenous Lags**: 1-day difference (`diff1`), 7-day momentum (`lag1 - lag7`), and `t-1` atmospheric covariates (`humidity`, `pressure_mb`, `cloud`, `wind_kph` / `temperature_celsius`).",
        "- **Cyclical Calendar Encoding**: Sine/cosine projections of `day_of_year` and `day_of_week`.",
        "",
        "## 9. Machine Learning Methodology",
        "- **Strict 3-Way Chronological Split**: Pre-test window (first 80% of dates) split into Train (75%) and Validation (25%) for ensemble weight selection; final Holdout Test (last 20% of dates) evaluated once without tuning.",
        "- **Rolling-Origin Cross-Validation**: 4-fold expanding-window `TimeSeriesSplit` strictly inside the pre-test window (`CV_Mean_RMSE` ± `CV_Std_RMSE`).",
        "- **Residual Target Formulation for Trees**: Temperature tree models predict 1-step change (`y_t - y_{t-1}`) and add `y_{t-1}` back, preventing tree leaf bounds from failing to extrapolate down seasonal cooling trends.",
        "",
        "## 10. Forecasting Models",
        "- **Baselines**: Naive Persistence (`t-1`), 7-Day Moving Average, Ridge Regression (with `StandardScaler`).",
        "- **Statistical Time-Series**: Holt-Winters Additive Exponential Smoothing (`period=7`), SARIMAX `(1,1,1)(1,0,1,7)` (parameters fit on train, state filtered sequentially).",
        "- **Tree & Gradient Boosting ML**: Random Forest, HistGradientBoosting, XGBoost, LightGBM.",
        "- **Ensembles**: Inverse-RMSE Weighted Hybrid Top-3 and Stacking Ridge Meta-Learner (weights learned strictly on Validation).",
        "",
        "## 11. Model Evaluation",
        "Metrics reported transparently including negative R² where models underperform the test mean:",
        "- **MAE / RMSE**: Scale-aware error in °C or mm (RMSE penalizes large misses more heavily).",
        "- **MAPE / sMAPE**: MAPE is reported for temperature (always > 0.5°C globally); bounded **sMAPE** is automatically used for precipitation because values near 0 mm make classical MAPE mathematically unstable.",
        "- **R² & Directional Accuracy**: Variance explained relative to test mean and fraction of correct day-over-day sign moves.",
        "",
        "### Temperature Forecasting Leaderboard",
        temp_metrics.to_string(index=False),
        "",
        "### Precipitation Forecasting Leaderboard",
        precip_metrics.to_string(index=False),
        "",
        "![Model RMSE Comparison](figures/model_rmse_comparison.png)",
        "",
        "## 12. Ensemble Learning Analysis",
        f"- **Temperature**: {temp_ens_note} (Validation weights: `{temp_res['ensemble_weights']}`)",
        f"- **Precipitation**: {precip_ens_note} (Validation weights: `{precip_res['ensemble_weights']}`)",
        "",
        "## 13. Anomaly Detection",
        f"- **Multivariate Isolation Forest** (`contamination={anomaly_res['contamination']}`): Flagged `{anomaly_res['total_anomalies']}` observations (`{anomaly_res['anomaly_pct']}%`). Category breakdown: `{anomaly_res['category_breakdown']}`.",
        f"- **Temporal 14-Day Rolling Z-Score** (`|Z| > 2.0`): Flagged `{anomaly_res['daily_temp_anomaly_days']}` global temperature anomaly days and `{anomaly_res['daily_precip_anomaly_days']}` precipitation anomaly days.",
        "- **Distinction**: Sensor glitches (e.g., impossible wind >410 kph or negative CO `-9999`) are separated from genuine severe pollution episodes and real extreme weather events.",
        "",
        top_anoms.to_string(index=False),
        "",
        "![Anomaly Detection](figures/anomaly_detection.png)",
        "",
        "## 14. Model Interpretability",
        "- Evaluated via chronological holdout **Permutation Importance** (RMSE increase when shuffling each feature) alongside native model weights—kept on separate scales without misleading cross-model averaging.",
        "",
        "### Best Temperature ML Forecaster Permutation Importance",
        temp_perm_tbl.to_string(index=False) if not temp_perm_tbl.empty else "Not generated.",
        "",
        "### Best Precipitation ML Forecaster Permutation Importance",
        precip_perm_tbl.to_string(index=False) if not precip_perm_tbl.empty else "Not generated.",
        "",
        "### Physical Cross-Sectional Temperature Drivers (Chronological Split)",
        imp_tbl.to_string(index=False),
        "",
        "![Forecast Interpretability](figures/forecast_interpretability.png)",
        "![Physical Feature Importance](figures/feature_importance.png)",
        "",
        "## 15. Forecast Results & Uncertainty Quantification",
        "- **Uncertainty Methodology**: Rather than assuming Gaussian `1.96 * RMSE * sqrt(h)` intervals, we compute **empirical rolling-origin conformal residual bands (nominal 80%)** from multi-step recursive errors on the pre-test window, enforced monotonically non-decreasing with horizon `h`.",
        f"- **Temperature Calibration**: `{temp_unc['calibration_origins']}` pre-test origins, empirical calibration coverage = `{temp_unc['calibration_empirical_coverage_%']}%`.",
        f"- **Precipitation Calibration**: `{precip_unc['calibration_origins']}` pre-test origins, empirical calibration coverage = `{precip_unc['calibration_empirical_coverage_%']}%`.",
        "- **Distinction**: These are finite-sample **empirical prediction bands** around recursive forecasts, not parametric confidence intervals for mean parameters.",
        "",
        "![Forecasting Models and 14-Day Horizon](figures/forecasting_models_and_future.png)",
        "",
        "## 16. Limitations",
        "- **Short Historical Span (~7.5 months / 228 calendar days)**: Because the dataset covers May–December 2024 rather than multiple full years, annual seasonality (year-over-year cycles) cannot be learned empirically by models.",
        "- **Global Aggregation Smoothing**: Averaging 248 cities cancels localized storm signals, making global daily precipitation noisy (`R²` near 0) and explaining why simple baselines perform competitively.",
        "- **Recursive Drift**: Multi-step recursive predictions rely only on target lags and calendar encodings because future exogenous weather covariates are unknown at forecast time.",
        "",
        "## 17. Future Improvements",
        "1. Ingest multi-year historical archives (3–5+ years) so annual Fourier/SARIMAX seasonality can be validated across full seasonal cycles.",
        "2. Train hierarchical/spatial graph or panel models grouped by Koppen climate zone rather than a single global mean.",
        "3. Incorporate Numerical Weather Prediction (NWP) forecast covariates and probabilistic quantile regression (e.g., LightGBM quantile loss).",
        "",
        "## 18. Conclusion",
        "This assessment demonstrates an end-to-end, reproducible weather analytics and forecasting system grounded in statistical discipline: raw data preservation, physical vs. statistical outlier separation, strictly causal features, chronological validation, honest model reporting (including where simple models beat ensembles), empirical conformal prediction bands, and automated unit/leakage tests.",
        "",
    ]

    md_path = REPORTS_DIR / "Weather_Trend_Forecasting_Report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # Self-contained HTML presentation report
    figures = {
        "temp": _img_to_base64(FIGURES_DIR / "eda_temperature_overview.png"),
        "precip": _img_to_base64(FIGURES_DIR / "eda_precipitation_overview.png"),
        "hum_wind": _img_to_base64(FIGURES_DIR / "eda_humidity_and_wind.png"),
        "corr": _img_to_base64(FIGURES_DIR / "eda_correlation_heatmap.png"),
        "cond": _img_to_base64(FIGURES_DIR / "eda_conditions_and_monthly.png"),
        "outlier_rel": _img_to_base64(FIGURES_DIR / "eda_outlier_and_relationships.png"),
        "anom": _img_to_base64(FIGURES_DIR / "anomaly_detection.png"),
        "forecast": _img_to_base64(FIGURES_DIR / "forecasting_models_and_future.png"),
        "rmse": _img_to_base64(FIGURES_DIR / "model_rmse_comparison.png"),
        "f_interp": _img_to_base64(FIGURES_DIR / "forecast_interpretability.png"),
        "decomp": _img_to_base64(FIGURES_DIR / "climate_decomposition.png"),
        "hemi": _img_to_base64(FIGURES_DIR / "climate_hemisphere_trends.png"),
        "env": _img_to_base64(FIGURES_DIR / "environmental_impact.png"),
        "imp": _img_to_base64(FIGURES_DIR / "feature_importance.png"),
        "spatial": _img_to_base64(FIGURES_DIR / "spatial_global_map.png"),
        "geo": _img_to_base64(FIGURES_DIR / "geographical_patterns.png"),
    }

    def img_tag(key: str, caption: str) -> str:
        b64 = figures.get(key, "")
        if not b64:
            return ""
        return f'<figure><img src="data:image/png;base64,{b64}" alt="{caption}"/><figcaption>{caption}</figcaption></figure>'

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Weather Trend Forecasting — Technical Report</title>
<style>
  body {{ font-family: 'Segoe UI', Roboto, Arial, sans-serif; margin: 0; background: #f8fafc; color: #1e293b; line-height: 1.6; }}
  header {{ background: #0f172a; color: #fff; padding: 32px 24px; border-bottom: 4px solid #2563eb; }}
  .container {{ max-width: 1180px; margin: 0 auto; padding: 24px; }}
  .mission-box {{ background: #1e293b; border-left: 4px solid #38bdf8; padding: 14px 18px; border-radius: 6px; margin-top: 16px; }}
  .mission-box a {{ color: #93c5fd; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin: 20px 0 30px; }}
  .kpi {{ background: #fff; padding: 16px; border-radius: 8px; border: 1px solid #e2e8f0; border-top: 3px solid #2563eb; }}
  .kpi h3 {{ margin: 0; font-size: 12px; text-transform: uppercase; color: #64748b; }}
  .kpi p {{ margin: 6px 0 0; font-size: 22px; font-weight: 700; color: #0f172a; }}
  section {{ background: #fff; padding: 24px 28px; border-radius: 10px; margin-bottom: 22px; border: 1px solid #e2e8f0; }}
  h2 {{ color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 8px; margin-top: 0; }}
  figure {{ margin: 18px 0; text-align: center; }}
  figure img {{ max-width: 100%; border-radius: 6px; border: 1px solid #e2e8f0; }}
  figcaption {{ font-size: 13px; color: #475569; margin-top: 6px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 13px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 7px 10px; text-align: left; }}
  th {{ background: #f1f5f9; color: #0f172a; }}
  tr:nth-child(even) {{ background: #f8fafc; }}
</style>
</head>
<body>
<header>
  <div class="container">
    <h1 style="margin:0;">Global Weather Trend Forecasting & Environmental Analytics</h1>
    <p style="margin:6px 0 0; opacity:0.9;">Technical Assessment Report ({audit['date_start']} to {audit['date_end']})</p>
    <div class="mission-box">
      <strong>PM Accelerator Mission ({PM_ACCELERATOR_INFO['name']}):</strong><br/>
      {PM_ACCELERATOR_INFO['mission']}<br/>
      <small><a href="{PM_ACCELERATOR_INFO['website']}" target="_blank">Official Website</a> | <a href="{PM_ACCELERATOR_INFO['linkedin']}" target="_blank">LinkedIn</a></small>
    </div>
  </div>
</header>

<div class="container">
  <div class="kpi-grid">
    <div class="kpi"><h3>Clean Observations</h3><p>{audit['final_rows']:,}</p></div>
    <div class="kpi"><h3>Countries / Cities</h3><p>{audit['unique_countries']} / {audit['unique_locations']}</p></div>
    <div class="kpi"><h3>Best Temp Test RMSE</h3><p>{best_temp['RMSE']:.4f}&deg;C</p><small>{best_temp['Model']}</small></div>
    <div class="kpi"><h3>Best Precip Test RMSE</h3><p>{best_precip['RMSE']:.4f} mm</p><small>{best_precip['Model']}</small></div>
    <div class="kpi"><h3>Anomalies Flagged</h3><p>{anomaly_res['total_anomalies']} ({anomaly_res['anomaly_pct']}%)</p></div>
  </div>

  <section>
    <h2>1–3. Abstract, Problem Statement & Objectives</h2>
    <p>This project delivers a leak-free, reproducible weather analytics and time-series forecasting pipeline over <strong>{audit['initial_rows']:,}</strong> observations across <strong>{audit['unique_countries']}</strong> countries ({audit['date_start']} to {audit['date_end']}). Core objectives include raw data preservation, physical vs. statistical outlier distinction, strictly causal feature engineering, rolling-origin CV, honest multi-model benchmarking, empirical conformal residual bands, and automated pytest verification.</p>
  </section>

  <section>
    <h2>4–6. Dataset Description, Source & Preprocessing</h2>
    <ul>
      <li><strong>Source:</strong> World Weather Repository (Kaggle: <code>nelgiriyewithana/global-weather-repository</code>).</li>
      <li><strong>Integrity:</strong> {audit['duplicates_removed']} duplicates removed; {audit['remaining_missing_values']} missing values remaining via chronological city-level forward-fill and median fallback.</li>
      <li><strong>Sentinels & Sensor Errors:</strong> Negative pollutant sentinels ({audit['sentinels_replaced']}) and physically impossible errors ({audit['sensor_errors_corrected']}, e.g., wind {audit['raw_wind_max_kph']:.1f} kph &rarr; {audit['clean_wind_max_kph']:.1f} kph) replaced; legitimate storms and IQR extremes ({audit['statistical_iqr_outliers']}) preserved.</li>
      <li><strong>Daily Series:</strong> Raw missing dates ({audit['missing_calendar_dates_raw']}) and partial snapshot days ({audit['partial_days_filtered_dates']}) interpolated and flagged via <code>is_interpolated_day</code>.</li>
    </ul>
  </section>

  <section>
    <h2>7. Exploratory Data Analysis & Domain Insights</h2>
    <ul>{eda_obs_html}</ul>
    {img_tag("temp", "Global Temperature Distribution & Daily Rolling Trend")}
    {img_tag("precip", "Zero-Inflated Precipitation Distribution & Daily Trend")}
    {img_tag("hum_wind", "Humidity Time-Series Trend & Wind Speed Distribution")}
    {img_tag("corr", "Correlation Matrix Across Meteorological & Air Quality Variables")}
    {img_tag("cond", "Top Weather Conditions & Monthly Patterns")}
    {img_tag("outlier_rel", "Standardized Outlier Spread & Temperature-Humidity Relationship")}
    <h3>Climate, Air Quality & Spatial Patterns</h3>
    {climate_tbl.to_html(index=False)}
    {continent_tbl.to_html(index=False)}
    {img_tag("decomp", "Additive Weekly Seasonal Decomposition")}
    {img_tag("hemi", "Hemisphere Seasonal Inversion & Climate Belts")}
    {img_tag("env", "Air Quality Correlations & Top Polluted Cities")}
    {img_tag("spatial", "Global Spatial Distribution of Temperature & Precipitation")}
    {img_tag("geo", "Continent-Level Temperature & Precipitation Profiles")}
  </section>

  <section>
    <h2>8–12. Methodology, Forecasting Models, Evaluation & Ensemble Learning</h2>
    <p>Strict 3-way chronological split (Train &rarr; Validation &rarr; Holdout Test) plus 4-fold expanding-window <code>TimeSeriesSplit</code> CV. Ensemble weights were learned strictly on Validation.</p>
    <p><strong>Temperature Ensemble Check:</strong> {temp_ens_note}</p>
    <p><strong>Precipitation Ensemble Check:</strong> {precip_ens_note}</p>
    <h3>Global Mean Temperature (&deg;C) Leaderboard</h3>
    {temp_metrics.to_html(index=False)}
    <h3>Global Mean Precipitation (mm) Leaderboard</h3>
    {precip_metrics.to_html(index=False)}
    {img_tag("rmse", "Holdout Test RMSE Leaderboard")}
  </section>

  <section>
    <h2>13. Explainable Anomaly Detection</h2>
    <p>Isolation Forest (contamination={anomaly_res['contamination']}) flagged {anomaly_res['total_anomalies']} observations across categories: <code>{anomaly_res['category_breakdown']}</code>. Rolling Z-score flagged {anomaly_res['daily_temp_anomaly_days']} daily temp and {anomaly_res['daily_precip_anomaly_days']} daily precip spikes.</p>
    {img_tag("anom", "Categorized Multivariate Anomalies & Temporal Rolling Z-Score Spikes")}
    {top_anoms.to_html(index=False)}
  </section>

  <section>
    <h2>14. Model Interpretability</h2>
    <p>Chronological holdout Permutation Importance evaluated directly on trained forecasting models and cross-sectional physical drivers (kept on native scales).</p>
    {img_tag("f_interp", "Forecasting Model Permutation Importance (Holdout Test)")}
    {img_tag("imp", "Physical Temperature Drivers (Permutation RMSE Impact & Standardized Ridge)")}
    {temp_perm_tbl.to_html(index=False) if not temp_perm_tbl.empty else ""}
    {imp_tbl.to_html(index=False)}
  </section>

  <section>
    <h2>15–18. Forecast Results, Empirical Uncertainty, Limitations & Conclusion</h2>
    <p>Uncertainty bands use <strong>{temp_unc['method']}</strong> calibrated on pre-test rolling origins (Temp: {temp_unc['calibration_origins']} origins, {temp_unc['calibration_empirical_coverage_%']}% calibration coverage; Precip: {precip_unc['calibration_origins']} origins, {precip_unc['calibration_empirical_coverage_%']}% calibration coverage). These are finite-sample empirical prediction bands, not parametric confidence intervals.</p>
    {img_tag("forecast", "Holdout Test Performance & 14-Day Recursive Forecast with Empirical Conformal Bands")}
    <ul>
      <li><strong>Short Historical Span (~7.5 months):</strong> Multi-year seasonal cycles cannot be learned from May–December 2024 alone.</li>
      <li><strong>Global Mean Smoothing:</strong> Averaging 248 cities dampens local storms, making global rainfall noisy and favoring regularized linear/state-space models.</li>
      <li><strong>Conclusion:</strong> Demonstrates statistically honest, leak-free engineering validated by automated unit and leakage tests.</li>
    </ul>
  </section>
</div>
</body>
</html>
"""
    html_path = REPORTS_DIR / "Weather_Trend_Forecasting_Report.html"
    html_path.write_text(html, encoding="utf-8")

    return md_path, html_path
