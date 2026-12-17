"""Interactive Streamlit Dashboard for Global Weather Trend Forecasting."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import PM_ACCELERATOR_INFO, PROCESSED_DIR
from src.data_loader import load_raw_dataset
from src.forecasting import forecast_target
from src.preprocessing import run_preprocessing

st.set_page_config(
    page_title="Weather Trend Forecasting | Technical Assessment",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Loading processed weather data and model outputs...")
def load_dashboard_artifacts() -> dict[str, Any]:
    """Load precomputed pipeline outputs safely with fallback preprocessing if missing."""
    clean_path = PROCESSED_DIR / "cleaned_weather.csv"
    daily_path = PROCESSED_DIR / "daily_global_weather.csv"
    if not (clean_path.exists() and daily_path.exists()):
        raw = load_raw_dataset()
        run_preprocessing(raw, save_outputs=True)

    def _read_csv(name: str, parse_dates: list[str] | None = None) -> pd.DataFrame:
        p = PROCESSED_DIR / name
        return pd.read_csv(p, parse_dates=parse_dates) if p.exists() else pd.DataFrame()

    def _read_json(name: str) -> dict[str, Any]:
        p = PROCESSED_DIR / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    return {
        "clean_df": _read_csv("cleaned_weather.csv", ["last_updated_dt", "date"]),
        "daily_df": _read_csv("daily_global_weather.csv", ["date"]),
        "anom_df": _read_csv("anomaly_detections.csv"),
        "metrics_df": _read_csv("model_comparison.csv"),
        "future_df": _read_csv("future_forecast.csv", ["date"]),
        "test_temp_df": _read_csv("test_predictions_temp.csv", ["date"]),
        "test_precip_df": _read_csv("test_predictions_precip.csv", ["date"]),
        "interp_temp_df": _read_csv("forecast_interpretability_temp.csv"),
        "interp_precip_df": _read_csv("forecast_interpretability_precip.csv"),
        "phys_imp_df": _read_csv("physical_feature_importance.csv"),
        "audit": _read_json("audit_summary.json"),
        "forecast_meta": _read_json("forecast_meta.json"),
    }


@st.cache_data(show_spinner="Training city-level models on chronological splits...")
def run_cached_city_forecast(city_name: str, target_col: str, _clean_df: pd.DataFrame) -> dict[str, Any]:
    """Cache city-level forecasting so changing UI widgets does not retrain needlessly."""
    city_daily = (
        _clean_df[_clean_df["location_name"] == city_name]
        .groupby("date", as_index=False)
        .agg(
            temperature_celsius=("temperature_celsius", "mean"),
            precip_mm=("precip_mm", "mean"),
            humidity=("humidity", "mean"),
            pressure_mb=("pressure_mb", "mean"),
            cloud=("cloud", "mean"),
            wind_kph=("wind_kph", "mean"),
        )
        .sort_values("date")
    )
    full_idx = pd.date_range(city_daily["date"].min(), city_daily["date"].max(), freq="D")
    city_daily = (
        city_daily.set_index("date").reindex(full_idx).rename_axis("date").interpolate(method="time").reset_index()
    )
    return forecast_target(
        series_df=city_daily,
        target_col=target_col,
        target_label=f"{city_name} ({target_col})",
        exog_cols=["humidity", "pressure_mb", "cloud"],
        save_model_artifact=False,
    )


try:
    data = load_dashboard_artifacts()
except Exception as exc:
    st.error(f"Failed to load dataset or processed outputs: {exc}")
    st.stop()

clean_df: pd.DataFrame = data["clean_df"]
daily_df: pd.DataFrame = data["daily_df"]
anom_df: pd.DataFrame = data["anom_df"]
metrics_df: pd.DataFrame = data["metrics_df"]
future_df: pd.DataFrame = data["future_df"]
audit: dict[str, Any] = data["audit"]
forecast_meta: dict[str, Any] = data["forecast_meta"]

# --- Sidebar Filters ---
st.sidebar.header("Global Filters")
continents = sorted(clean_df["continent"].dropna().unique().tolist())
selected_continents = st.sidebar.multiselect("Continents", continents, default=continents)

min_date = clean_df["date"].min().date()
max_date = clean_df["date"].max().date()
date_range = st.sidebar.date_input("Date Range (last_updated)", value=(min_date, max_date), min_value=min_date, max_value=max_date)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    start_d, end_d = pd.to_datetime(min_date), pd.to_datetime(max_date)

filtered_df = clean_df[
    (clean_df["continent"].isin(selected_continents))
    & (clean_df["date"] >= start_d)
    & (clean_df["date"] <= end_d)
].copy()

st.sidebar.divider()
st.sidebar.subheader("PM Accelerator Mission")
st.sidebar.caption(PM_ACCELERATOR_INFO["mission"])
st.sidebar.markdown(f"[Website]({PM_ACCELERATOR_INFO['website']}) | [LinkedIn]({PM_ACCELERATOR_INFO['linkedin']})")

# --- Header ---
st.title("Global Weather Trend Forecasting & Environmental Analytics")
st.caption(
    f"World Weather Repository | {clean_df['date'].min().date()} to {clean_df['date'].max().date()} | "
    f"{clean_df['country'].nunique()} countries, {clean_df['location_name'].nunique()} cities"
)

if filtered_df.empty:
    st.warning("No observations match the selected continent and date filters. Adjust filters in the sidebar.")
    st.stop()

sections = st.tabs(
    [
        "1. Overview & Quality",
        "2. Dataset Explorer",
        "3. Exploratory Analysis",
        "4. Model Comparison",
        "5. Weather Forecasting",
        "6. Anomaly Detection",
        "7. Interpretability",
        "8. Download Results",
    ]
)

# === 1. PROJECT OVERVIEW & DATA QUALITY ===
with sections[0]:
    st.subheader("Project Overview & PM Accelerator Mission")
    st.info(f"**{PM_ACCELERATOR_INFO['name']}**: {PM_ACCELERATOR_INFO['mission']}")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Filtered Observations", f"{len(filtered_df):,}")
    k2.metric("Countries", f"{filtered_df['country'].nunique()}")
    k3.metric("Mean Temp", f"{filtered_df['temperature_celsius'].mean():.2f} °C")
    k4.metric("Mean Precip", f"{filtered_df['precip_mm'].mean():.3f} mm")
    k5.metric("Mean PM2.5", f"{filtered_df['air_quality_PM2.5'].mean():.2f} µg/m³")

    st.subheader("Data Quality & Preprocessing Audit")
    if audit:
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Raw Rows", f"{audit.get('initial_rows', len(clean_df)):,}")
        q2.metric("Duplicates Removed", f"{audit.get('duplicates_removed', 0)}")
        q3.metric("Remaining Missing Values", f"{audit.get('remaining_missing_values', 0)}")
        q4.metric("Interpolated Calendar Days", f"{audit.get('missing_calendar_days_interpolated', 0)}")

        col_q1, col_q2 = st.columns(2)
        with col_q1:
            st.markdown("**Sentinels & Sensor Errors Corrected (Physical Bounds)**")
            st.json(
                {
                    "sentinels_replaced": audit.get("sentinels_replaced", {}),
                    "sensor_errors_corrected": audit.get("sensor_errors_corrected", {}),
                    "raw_vs_clean_wind_max_kph": [audit.get("raw_wind_max_kph"), audit.get("clean_wind_max_kph")],
                    "raw_vs_clean_co_min": [audit.get("raw_co_min"), audit.get("clean_co_min")],
                }
            )
        with col_q2:
            st.markdown("**Preserved Statistical Extremes (3xIQR) & Calendar Gaps**")
            st.json(
                {
                    "statistical_iqr_outliers_preserved": audit.get("statistical_iqr_outliers", {}),
                    "missing_calendar_dates_raw": audit.get("missing_calendar_dates_raw", []),
                    "partial_days_filtered_dates": audit.get("partial_days_filtered_dates", []),
                }
            )
    else:
        st.info("Run `python main.py` to generate the detailed `audit_summary.json` report.")

# === 2. DATASET EXPLORER ===
with sections[1]:
    st.subheader("Dataset Explorer")
    cities_avail = sorted(filtered_df["location_name"].unique().tolist())
    chosen_cities = st.multiselect("Filter Specific Cities (optional)", cities_avail, default=[])
    view_df = filtered_df[filtered_df["location_name"].isin(chosen_cities)] if chosen_cities else filtered_df

    cols_default = [
        "last_updated",
        "country",
        "location_name",
        "continent",
        "temperature_celsius",
        "precip_mm",
        "humidity",
        "wind_kph",
        "pressure_mb",
        "air_quality_PM2.5",
        "condition_text",
    ]
    st.dataframe(view_df[[c for c in cols_default if c in view_df.columns]].head(500), use_container_width=True, hide_index=True)

    st.subheader("Spatial Map")
    map_metric = st.selectbox("Map Metric", ["temperature_celsius", "precip_mm", "air_quality_PM2.5", "wind_kph", "humidity"])
    city_geo = (
        filtered_df.groupby(["location_name", "country", "continent"], as_index=False)
        .agg(
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
            temperature_celsius=("temperature_celsius", "mean"),
            precip_mm=("precip_mm", "mean"),
            air_quality_PM2_5=("air_quality_PM2.5", "mean"),
            wind_kph=("wind_kph", "mean"),
            humidity=("humidity", "mean"),
        )
        .rename(columns={"air_quality_PM2_5": "air_quality_PM2.5"})
    )
    fig_map = px.scatter_geo(
        city_geo,
        lat="latitude",
        lon="longitude",
        color=map_metric,
        hover_name="location_name",
        hover_data=["country", "continent", "temperature_celsius", "precip_mm", "air_quality_PM2.5"],
        color_continuous_scale="RdYlBu_r" if map_metric == "temperature_celsius" else "Viridis",
        projection="natural earth",
        title=f"Global Mean {map_metric} by City",
    )
    st.plotly_chart(fig_map, use_container_width=True)

# === 3. EXPLORATORY DATA ANALYSIS ===
with sections[2]:
    st.subheader("Exploratory Data Analysis")
    daily_f = (
        filtered_df.groupby("date", as_index=False)
        .agg(
            temp=("temperature_celsius", "mean"),
            precip=("precip_mm", "mean"),
            humidity=("humidity", "mean"),
            wind=("wind_kph", "mean"),
        )
        .sort_values("date")
    )

    c1, c2 = st.columns(2)
    fig_t = px.line(daily_f, x="date", y="temp", title="Daily Mean Temperature (°C)", labels={"date": "Date", "temp": "Temperature (°C)"})
    fig_t.update_traces(line_color="#d62828")
    c1.plotly_chart(fig_t, use_container_width=True)

    fig_p = px.bar(daily_f, x="date", y="precip", title="Daily Mean Precipitation (mm)", labels={"date": "Date", "precip": "Precipitation (mm)"})
    fig_p.update_traces(marker_color="#219ebc")
    c2.plotly_chart(fig_p, use_container_width=True)

    c3, c4 = st.columns(2)
    fig_h = px.line(daily_f, x="date", y="humidity", title="Daily Mean Relative Humidity (%)", labels={"date": "Date", "humidity": "Humidity (%)"})
    fig_h.update_traces(line_color="#2a9d8f")
    c3.plotly_chart(fig_h, use_container_width=True)

    fig_w = px.histogram(filtered_df["wind_kph"].clip(upper=80), nbins=35, title="Wind Speed Distribution (kph, display cap 80)", labels={"value": "Wind Speed (kph)"})
    fig_w.update_layout(showlegend=False)
    c4.plotly_chart(fig_w, use_container_width=True)

    c5, c6 = st.columns(2)
    corr_cols = [c for c in ["temperature_celsius", "humidity", "precip_mm", "wind_kph", "pressure_mb", "cloud", "uv_index", "air_quality_PM2.5", "air_quality_Ozone"] if c in filtered_df.columns]
    corr_df = filtered_df[corr_cols].corr().round(2)
    fig_corr = px.imshow(corr_df, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation Matrix")
    c5.plotly_chart(fig_corr, use_container_width=True)

    hemi_df = filtered_df.groupby(["hemisphere", "month"], as_index=False)["temperature_celsius"].mean().sort_values("month")
    fig_hemi = px.line(hemi_df, x="month", y="temperature_celsius", color="hemisphere", markers=True, title="Hemisphere Monthly Temperature Trajectory (°C)")
    c6.plotly_chart(fig_hemi, use_container_width=True)

# === 4. MODEL COMPARISON ===
with sections[3]:
    st.subheader("Chronological Model Comparison & Cross-Validation")
    if metrics_df.empty:
        st.warning("Model comparison file not found. Run `python main.py` first.")
    else:
        target_sel = st.radio("Target Variable", metrics_df["Target"].unique().tolist(), horizontal=True)
        sub_m = metrics_df[metrics_df["Target"] == target_sel].sort_values("RMSE")
        st.dataframe(sub_m, use_container_width=True, hide_index=True)

        meta_key = "temperature" if "Temperature" in target_sel else "precipitation"
        if meta_key in forecast_meta:
            m_info = forecast_meta[meta_key]
            if m_info["ensemble_beat_best_single"]:
                st.success(
                    f"Best ensemble RMSE ({m_info['best_ensemble_rmse']:.4f}) outperformed the best single model "
                    f"({m_info['best_single_model']}: {m_info['best_single_rmse']:.4f})."
                )
            else:
                st.info(
                    f"Honest Assessment: Single model **{m_info['best_single_model']}** "
                    f"(RMSE = {m_info['best_single_rmse']:.4f}) outperformed the best ensemble "
                    f"(RMSE = {m_info['best_ensemble_rmse']:.4f}). Validation weights: {m_info['ensemble_weights']}"
                )

        fig_rmse = px.bar(sub_m, x="RMSE", y="Model", orientation="h", title=f"Holdout Test RMSE — {target_sel}", color="RMSE", color_continuous_scale="Blues_r")
        fig_rmse.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_rmse, use_container_width=True)

# === 5. WEATHER FORECASTING ===
with sections[4]:
    st.subheader("Holdout Test Predictions & 14-Day Recursive Forecast")
    f_target = st.radio(
        "Forecast Target",
        ["Global Mean Temperature (°C)", "Global Mean Precipitation (mm)"],
        horizontal=True,
        key="fc_target_radio",
    )
    is_temp = "Temperature" in f_target
    test_pred_df = data["test_temp_df"] if is_temp else data["test_precip_df"]
    sub_fu = future_df[future_df["target"] == f_target] if not future_df.empty else pd.DataFrame()
    hist_col = "temperature_celsius" if is_temp else "precip_mm"

    if not test_pred_df.empty and not sub_fu.empty:
        avail_models = [c for c in test_pred_df.columns if c not in {"date", "Actual"}]
        default_pick = [m for m in [avail_models[0], "Ridge Regression (Baseline)", "Ensemble (Hybrid Top-3)"] if m in avail_models]
        chosen_overlay = st.multiselect("Select Test Models to Plot", avail_models, default=default_pick[:2])

        fig_hv = go.Figure()
        fig_hv.add_trace(go.Scatter(x=test_pred_df["date"], y=test_pred_df["Actual"], name="Actual (Holdout Test)", line=dict(color="#0f172a", width=2.4)))
        for m_name in chosen_overlay:
            fig_hv.add_trace(go.Scatter(x=test_pred_df["date"], y=test_pred_df[m_name], name=m_name))
        fig_hv.update_layout(title=f"Historical Holdout Test: Actual vs. Predicted ({f_target})", xaxis_title="Date", yaxis_title=f_target)
        st.plotly_chart(fig_hv, use_container_width=True)

        fig_fut = go.Figure()
        fig_fut.add_trace(go.Scatter(x=daily_df["date"].tail(45), y=daily_df[hist_col].tail(45), name="Recent Historical Mean", line=dict(color="#334155", width=2)))
        fig_fut.add_trace(go.Scatter(x=sub_fu["date"], y=sub_fu["forecast"], name="14-Day Recursive ML Forecast", line=dict(color="#d62828", width=2.4), mode="lines+markers"))
        fig_fut.add_trace(
            go.Scatter(
                x=pd.concat([sub_fu["date"], sub_fu["date"][::-1]]),
                y=pd.concat([sub_fu["band_upper_80"], sub_fu["band_lower_80"][::-1]]),
                fill="toself",
                fillcolor="rgba(214, 40, 40, 0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Empirical 80% Conformal Band",
            )
        )
        fig_fut.update_layout(title=f"14-Day Future Projection with Empirical Conformal Residual Bands ({f_target})", xaxis_title="Date", yaxis_title=f_target)
        st.plotly_chart(fig_fut, use_container_width=True)

        meta_u = forecast_meta.get("temperature" if is_temp else "precipitation", {}).get("uncertainty_meta", {})
        if meta_u:
            st.caption(
                f"Uncertainty Method: {meta_u.get('method')} | Pre-test calibration origins: "
                f"{meta_u.get('calibration_origins')} | Empirical calibration coverage: {meta_u.get('calibration_empirical_coverage_%')}%"
            )
    else:
        st.warning("Run `python main.py` to generate forecast outputs.")

    st.divider()
    st.subheader("City-Level Forecasting Sandbox (Cached)")
    city_counts = clean_df["location_name"].value_counts()
    eligible_cities = sorted(city_counts[city_counts >= 120].index.tolist())
    if eligible_cities:
        c_left, c_right = st.columns(2)
        chosen_city = c_left.selectbox("City (120+ days history)", eligible_cities, index=eligible_cities.index("London") if "London" in eligible_cities else 0)
        city_var = c_right.selectbox("Target", ["temperature_celsius", "precip_mm"])
        if st.button("Compute City Forecast"):
            res = run_cached_city_forecast(chosen_city, city_var, clean_df)
            st.dataframe(res["metrics_df"], use_container_width=True, hide_index=True)
            fu_c = res["future_df"]
            fig_c = go.Figure()
            fig_c.add_trace(go.Scatter(x=res["test_results_df"]["date"], y=res["test_results_df"]["Actual"], name="Actual (Test)"))
            fig_c.add_trace(go.Scatter(x=fu_c["date"], y=fu_c["forecast"], name="14-Day Forecast", mode="lines+markers"))
            fig_c.add_trace(
                go.Scatter(
                    x=pd.concat([fu_c["date"], fu_c["date"][::-1]]),
                    y=pd.concat([fu_c["band_upper_80"], fu_c["band_lower_80"][::-1]]),
                    fill="toself",
                    fillcolor="rgba(37, 99, 235, 0.15)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="Empirical 80% Band",
                )
            )
            fig_c.update_layout(title=f"{chosen_city} — Holdout Test & 14-Day Forecast ({city_var})")
            st.plotly_chart(fig_c, use_container_width=True)

# === 6. ANOMALY DETECTION ===
with sections[5]:
    st.subheader("Explainable Anomaly Detection")
    if anom_df.empty:
        st.warning("Anomaly file not found. Run `python main.py` first.")
    else:
        anom_f = anom_df[anom_df["continent"].isin(selected_continents)] if "continent" in anom_df.columns else anom_df
        if anom_f.empty:
            st.info("No anomalies in the currently selected continents.")
        else:
            if "anomaly_category" in anom_f.columns:
                cats = sorted(anom_f["anomaly_category"].unique().tolist())
                sel_cats = st.multiselect("Anomaly Category", cats, default=cats)
                anom_f = anom_f[anom_f["anomaly_category"].isin(sel_cats)]

            fig_a = px.scatter(
                anom_f.head(500),
                x="temperature_celsius",
                y="eval_pm25",
                color="anomaly_category" if "anomaly_category" in anom_f.columns else "continent",
                size="anomaly_score",
                hover_data=[c for c in ["country", "location_name", "last_updated", "eval_wind_kph", "primary_driver"] if c in anom_f.columns],
                title="Flagged Anomalies: Sensor Errors vs. Genuine Severe Weather & Pollution",
                labels={"temperature_celsius": "Temperature (°C)", "eval_pm25": "PM2.5 (µg/m³)"},
            )
            st.plotly_chart(fig_a, use_container_width=True)
            st.dataframe(anom_f.head(30), use_container_width=True, hide_index=True)

# === 7. MODEL INTERPRETABILITY ===
with sections[6]:
    st.subheader("Model Interpretability & Feature Importance")
    col_i1, col_i2 = st.columns(2)
    with col_i1:
        st.markdown("**Temperature Forecaster — Holdout Permutation Importance**")
        it_df = data["interp_temp_df"]
        if not it_df.empty:
            fig_it = px.bar(it_df.head(10), x="Permutation_RMSE_Increase", y="feature", orientation="h", error_x="Permutation_RMSE_Std", title="Temperature Lag/Feature RMSE Impact (°C)")
            fig_it.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_it, use_container_width=True)
            st.dataframe(it_df, use_container_width=True, hide_index=True)
    with col_i2:
        st.markdown("**Cross-Sectional Physical Temperature Drivers (Chronological Holdout)**")
        ph_df = data["phys_imp_df"]
        if not ph_df.empty:
            fig_ph = px.bar(ph_df.head(10), x="Permutation_RMSE_Impact_C", y="feature", orientation="h", error_x="Permutation_Std_C", title="Physical Driver Permutation RMSE Impact (°C)")
            fig_ph.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_ph, use_container_width=True)
            st.dataframe(ph_df, use_container_width=True, hide_index=True)

# === 8. DOWNLOADABLE RESULTS ===
with sections[7]:
    st.subheader("Download Processed Datasets & Model Outputs")
    downloads = [
        ("Daily Global Weather Time Series (CSV)", daily_df, "daily_global_weather.csv"),
        ("Model Comparison Leaderboard (CSV)", metrics_df, "model_comparison.csv"),
        ("14-Day Recursive Forecast & Uncertainty Bands (CSV)", future_df, "future_forecast.csv"),
        ("Explainable Anomaly Detections (CSV)", anom_df, "anomaly_detections.csv"),
        ("Physical Feature Importance (CSV)", data["phys_imp_df"], "physical_feature_importance.csv"),
    ]
    for label, df_obj, fname in downloads:
        if not df_obj.empty:
            st.download_button(
                label=f"Download {label} ({len(df_obj):,} rows)",
                data=df_obj.to_csv(index=False).encode("utf-8"),
                file_name=fname,
                mime="text/csv",
            )
