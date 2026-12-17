"""Advanced EDA (explainable anomaly detection), model interpretability, and unique domain analyses."""

from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import seasonal_decompose

from src.config import AIR_QUALITY_FEATURES, FIGURES_DIR, PROCESSED_DIR, RANDOM_SEED, ensure_directories

sns.set_theme(style="whitegrid")


def _classify_anomaly_row(row: pd.Series, z_cols: dict[str, str]) -> tuple[str, str, float]:
    """Identify primary Z-score driver and distinguish sensor errors from genuine severe weather/pollution."""
    best_label = "Multivariate Combination"
    best_abs_z = 0.0
    best_signed_z = 0.0

    for col, label in z_cols.items():
        z_val = float(row.get(f"__z_{col}", 0.0))
        if abs(z_val) > best_abs_z:
            best_abs_z = abs(z_val)
            best_signed_z = z_val
            best_label = label

    wind_val = float(row.get("eval_wind_kph", 0.0))
    co_val = float(row.get("raw_air_quality_CO", 0.0))
    pressure_val = float(row.get("pressure_mb", 1013.0))
    pm25_val = float(row.get("eval_pm25", 0.0))
    is_err = bool(row.get("is_sensor_error", False))

    if is_err or wind_val > 410.0 or co_val < 0 or pressure_val < 850.0 or pressure_val > 1090.0:
        category = "Sensor Error / Invalid Reading"
    elif "PM2.5" in best_label or pm25_val >= 150.0:
        category = "Severe Air Quality Episode"
    else:
        category = "Genuine Extreme Weather Event"

    driver_text = f"{best_label} (Z={best_signed_z:+.2f})"
    return category, driver_text, round(best_signed_z, 2)


def run_anomaly_detection(
    clean_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    contamination: float = 0.02,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """
    Detect and explain weather anomalies using Isolation Forest (multivariate)
    and 14-day Rolling Z-Score (temporal), distinguishing sensor errors from genuine extremes.
    """
    ensure_directories()
    if clean_df.empty or daily_df.empty:
        raise ValueError("Cannot run anomaly detection on empty DataFrames.")

    work_df = clean_df.copy()
    work_df["eval_wind_kph"] = work_df["raw_wind_kph"] if "raw_wind_kph" in work_df.columns else work_df["wind_kph"]
    work_df["eval_pm25"] = work_df["raw_air_quality_PM2.5"] if "raw_air_quality_PM2.5" in work_df.columns else work_df["air_quality_PM2.5"]
    work_df["eval_precip_mm"] = work_df["raw_precip_mm"] if "raw_precip_mm" in work_df.columns else work_df["precip_mm"]

    iso_features = [
        "temperature_celsius",
        "humidity",
        "pressure_mb",
        "eval_wind_kph",
        "eval_precip_mm",
        "eval_pm25",
        "uv_index",
    ]
    available_iso = [c for c in iso_features if c in work_df.columns]
    X_raw = work_df[available_iso].copy()
    # Safe missing-value handling prior to scaling & Isolation Forest
    for col in available_iso:
        if X_raw[col].isna().any():
            X_raw[col] = X_raw[col].fillna(X_raw[col].median())

    scaler = StandardScaler()
    X_iso = scaler.fit_transform(X_raw)
    for idx, col in enumerate(available_iso):
        work_df[f"__z_{col}"] = X_iso[:, idx]

    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )
    work_df["anomaly_flag"] = iso.fit_predict(X_iso)  # -1 = anomaly, 1 = normal
    work_df["anomaly_score"] = -iso.decision_function(X_iso)  # higher = more anomalous

    # Combine statistical Isolation Forest detection with deterministic physical sensor-error flags
    # (prevents small-subsample Isolation Forest from missing isolated 1-in-43k sensor glitches)
    sensor_err_mask = work_df["is_sensor_error"].astype(bool) if "is_sensor_error" in work_df.columns else pd.Series(False, index=work_df.index)
    if sensor_err_mask.any():
        work_df.loc[sensor_err_mask, "anomaly_flag"] = -1
        max_score = float(work_df["anomaly_score"].max())
        work_df.loc[sensor_err_mask, "anomaly_score"] = np.maximum(
            work_df.loc[sensor_err_mask, "anomaly_score"], max_score + 0.05
        )

    anomalies = work_df[work_df["anomaly_flag"] == -1].sort_values("anomaly_score", ascending=False).copy()

    z_label_map = {
        "temperature_celsius": "Extreme Temperature",
        "humidity": "Extreme Humidity",
        "pressure_mb": "Extreme Pressure",
        "eval_wind_kph": "High Wind Speed",
        "eval_precip_mm": "Heavy Precipitation",
        "eval_pm25": "Severe PM2.5",
        "uv_index": "Extreme UV Index",
    }
    classified = anomalies.apply(lambda r: _classify_anomaly_row(r, z_label_map), axis=1)
    anomalies["anomaly_category"] = [c[0] for c in classified]
    anomalies["primary_driver"] = [c[1] for c in classified]
    anomalies["driver_zscore"] = [c[2] for c in classified]

    # Temporal rolling Z-score on daily global temperature & precipitation
    daily = daily_df.sort_values("date").copy()
    for col, prefix in [("temperature_celsius", "temp"), ("precip_mm", "precip")]:
        roll_mean = daily[col].rolling(14, min_periods=5, center=True).mean()
        roll_std = daily[col].rolling(14, min_periods=5, center=True).std().replace(0, np.nan).bfill().ffill().fillna(1.0)
        daily[f"{prefix}_rolling_z"] = (daily[col] - roll_mean) / roll_std

    daily_temp_anomalies = daily[daily["temp_rolling_z"].abs() > 2.0]
    daily_precip_anomalies = daily[daily["precip_rolling_z"].abs() > 2.0]

    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    sample_norm = work_df[work_df["anomaly_flag"] == 1].sample(
        min(4000, len(work_df[work_df["anomaly_flag"] == 1])), random_state=RANDOM_SEED
    )
    axes[0].scatter(
        sample_norm["temperature_celsius"],
        sample_norm["eval_pm25"].clip(upper=500),
        alpha=0.28,
        s=12,
        color="#8d99ae",
        label="Normal Observations",
    )
    cat_palette = {
        "Genuine Extreme Weather Event": "#1d3557",
        "Severe Air Quality Episode": "#e63946",
        "Sensor Error / Invalid Reading": "#ffb703",
    }
    for cat, color in cat_palette.items():
        sub = anomalies[anomalies["anomaly_category"] == cat]
        if not sub.empty:
            axes[0].scatter(
                sub["temperature_celsius"],
                sub["eval_pm25"].clip(upper=500),
                alpha=0.8,
                s=24,
                color=color,
                label=f"{cat} (n={len(sub)})",
            )
    axes[0].set_title(f"Explainable Anomaly Detection (Isolation Forest, contamination={contamination:.0%})", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Temperature (°C)")
    axes[0].set_ylabel("PM2.5 (µg/m³, visual cap 500)")
    axes[0].legend(fontsize=8.5)

    axes[1].plot(daily["date"], daily["precip_mm"], color="#219ebc", linewidth=1.6, label="Daily Global Mean Precip (mm)")
    axes[1].scatter(
        daily_precip_anomalies["date"],
        daily_precip_anomalies["precip_mm"],
        color="#d62828",
        s=45,
        zorder=5,
        label=f"Rolling Z-Score |Z| > 2.0 (n={len(daily_precip_anomalies)})",
    )
    axes[1].set_title("Temporal Precipitation Anomaly Detection (14-Day Rolling Z-Score)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Date (last_updated)")
    axes[1].set_ylabel("Mean Precipitation (mm)")
    axes[1].legend(fontsize=8.5)
    plt.xticks(rotation=25)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "anomaly_detection.png", dpi=150)
    plt.close(fig)

    cols_to_export = [
        c
        for c in [
            "country",
            "location_name",
            "continent",
            "last_updated",
            "temperature_celsius",
            "eval_wind_kph",
            "eval_precip_mm",
            "eval_pm25",
            "pressure_mb",
            "humidity",
            "anomaly_score",
            "anomaly_category",
            "primary_driver",
            "driver_zscore",
        ]
        if c in anomalies.columns
    ]
    top_anomalies = anomalies[cols_to_export].head(25).copy()
    if save_outputs:
        anomalies[cols_to_export].to_csv(PROCESSED_DIR / "anomaly_detections.csv", index=False)

    return {
        "total_anomalies": int(len(anomalies)),
        "anomaly_pct": round(float(len(anomalies) / len(work_df) * 100), 2),
        "contamination": contamination,
        "daily_temp_anomaly_days": int(len(daily_temp_anomalies)),
        "daily_precip_anomaly_days": int(len(daily_precip_anomalies)),
        "category_breakdown": anomalies["anomaly_category"].value_counts().to_dict(),
        "top_anomalies": top_anomalies,
        "anomalies_by_continent": anomalies["continent"].value_counts().to_dict() if "continent" in anomalies.columns else {},
    }


def run_climate_analysis(clean_df: pd.DataFrame, daily_df: pd.DataFrame) -> dict[str, Any]:
    """Study weekly seasonal decomposition, hemisphere inversion, and climate belt variations."""
    ensure_directories()

    ts_temp = daily_df.sort_values("date").set_index("date")["temperature_celsius"]
    decomp = seasonal_decompose(ts_temp, model="additive", period=7)

    fig, axes = plt.subplots(4, 1, figsize=(13, 8.5), sharex=True)
    decomp.observed.plot(ax=axes[0], color="#264653")
    axes[0].set_ylabel("Observed (°C)")
    axes[0].set_title("Additive Seasonal Decomposition of Global Daily Mean Temperature (Period = 7 Days)", fontsize=13, fontweight="bold")
    decomp.trend.plot(ax=axes[1], color="#e76f51")
    axes[1].set_ylabel("Trend (°C)")
    decomp.seasonal.plot(ax=axes[2], color="#2a9d8f")
    axes[2].set_ylabel("Weekly Cycle (°C)")
    decomp.resid.plot(ax=axes[3], color="#6c757d")
    axes[3].set_ylabel("Residual (°C)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "climate_decomposition.png", dpi=150)
    plt.close(fig)

    hemi_monthly = (
        clean_df.groupby(["hemisphere", "month"], as_index=False)
        .agg(mean_temp=("temperature_celsius", "mean"), mean_precip=("precip_mm", "mean"))
        .sort_values("month")
    )
    zone_summary = (
        clean_df.groupby("climate_zone", as_index=False)
        .agg(
            mean_temp=("temperature_celsius", "mean"),
            std_temp=("temperature_celsius", "std"),
            mean_precip=("precip_mm", "mean"),
            mean_humidity=("humidity", "mean"),
            observations=("location_name", "count"),
        )
        .round(2)
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for hemi, color in [("Northern", "#e63946"), ("Southern", "#1d3557")]:
        sub = hemi_monthly[hemi_monthly["hemisphere"] == hemi]
        axes[0].plot(sub["month"], sub["mean_temp"], marker="o", linewidth=2.3, color=color, label=f"{hemi} Hemisphere")
    axes[0].set_title("Hemisphere Seasonal Inversion (May–Dec 2024)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Month (2024)")
    axes[0].set_ylabel("Mean Temperature (°C)")
    axes[0].legend()

    order = ["Tropical (<23.5°)", "Subtropical (23.5°-35°)", "Temperate (35°-55°)", "Polar / Subpolar (>55°)"]
    sns.boxplot(
        data=clean_df,
        x="climate_zone",
        y="temperature_celsius",
        order=order,
        hue="climate_zone",
        palette="coolwarm_r",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Temperature Distribution by Latitude Climate Belt", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Climate Zone")
    axes[1].set_ylabel("Temperature (°C)")
    axes[1].tick_params(axis="x", rotation=15)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "climate_hemisphere_trends.png", dpi=150)
    plt.close(fig)

    return {
        "hemisphere_monthly": hemi_monthly,
        "climate_zone_summary": zone_summary,
        "trend_start_c": round(float(decomp.trend.dropna().iloc[0]), 2),
        "trend_end_c": round(float(decomp.trend.dropna().iloc[-1]), 2),
    }


def run_environmental_impact(clean_df: pd.DataFrame) -> dict[str, Any]:
    """Analyze air quality pollutants and their correlations with weather parameters."""
    ensure_directories()

    weather_vars = ["temperature_celsius", "humidity", "wind_kph", "pressure_mb", "precip_mm", "uv_index", "visibility_km"]
    aq_vars = [c for c in AIR_QUALITY_FEATURES if c in clean_df.columns]
    cross_corr = clean_df[aq_vars + weather_vars].corr().loc[aq_vars, weather_vars].round(3)

    top_polluted = (
        clean_df.groupby(["country", "location_name"], as_index=False)["air_quality_PM2.5"]
        .mean()
        .sort_values("air_quality_PM2.5", ascending=False)
        .head(12)
        .round(2)
    )
    top_polluted["city_label"] = top_polluted["location_name"] + " (" + top_polluted["country"] + ")"
    epa_by_continent = pd.crosstab(clean_df["continent"], clean_df["air_quality_us-epa-index"], normalize="index").round(3) * 100

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    sns.heatmap(cross_corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, linewidths=0.5, ax=axes[0])
    axes[0].set_title("Air Quality vs. Weather Parameter Correlations", fontsize=12.5, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=25)

    sns.barplot(
        data=top_polluted,
        x="air_quality_PM2.5",
        y="city_label",
        hue="city_label",
        palette="flare",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Top 12 Cities by Mean PM2.5 (µg/m³)", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("Mean PM2.5 (µg/m³)")
    axes[1].set_ylabel("")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "environmental_impact.png", dpi=150)
    plt.close(fig)

    return {
        "aq_weather_corr": cross_corr,
        "top_polluted_cities": top_polluted,
        "epa_pct_by_continent": epa_by_continent,
    }


def run_forecast_interpretability(forecast_res: dict[str, Any]) -> dict[str, Any]:
    """
    Compute rigorous chronological holdout Permutation Importance and model-native
    feature weights on the actual trained temperature & precipitation forecasting models.
    """
    ensure_directories()
    results: dict[str, Any] = {}

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
    for idx, key in enumerate(["temperature", "precipitation"]):
        bundle = forecast_res[key]["interpretability_bundle"]
        model = bundle["model"]
        X_test = bundle["X_test"]
        y_test = bundle["y_test"]
        feature_cols = bundle["feature_cols"]
        use_diff = bundle["use_diff_target"]
        model_name = bundle["best_ml_name"]
        target_col = "temperature_celsius" if key == "temperature" else "precip_mm"

        def _predict_actual(X_frame: pd.DataFrame) -> np.ndarray:
            raw_p = model.predict(X_frame)
            if use_diff and "Ridge" not in model_name:
                return X_frame[f"{target_col}_lag1"].values + raw_p
            return raw_p

        base_rmse = float(root_mean_squared_error(y_test, _predict_actual(X_test)))
        rng = np.random.default_rng(RANDOM_SEED)
        perm_rows = []
        for col in feature_cols:
            deltas = []
            for _ in range(15):
                X_perm = X_test.copy()
                X_perm[col] = rng.permutation(X_perm[col].values)
                perm_rmse = float(root_mean_squared_error(y_test, _predict_actual(X_perm)))
                deltas.append(perm_rmse - base_rmse)
            perm_rows.append(
                {
                    "feature": col,
                    "Permutation_RMSE_Increase": round(float(np.mean(deltas)), 5),
                    "Permutation_RMSE_Std": round(float(np.std(deltas)), 5),
                }
            )

        perm_df = pd.DataFrame(perm_rows).sort_values("Permutation_RMSE_Increase", ascending=False).reset_index(drop=True)

        # Native model importance / linear standardized coefficient (kept separate, never averaged)
        if hasattr(model, "feature_importances_"):
            native_vals = np.asarray(model.feature_importances_, dtype=float)
            native_label = "Native_Tree_Importance"
        elif hasattr(model, "named_steps") and "ridge" in model.named_steps:
            native_vals = np.asarray(model.named_steps["ridge"].coef_, dtype=float)
            native_label = "Standardized_Ridge_Coef"
        else:
            native_vals = np.zeros(len(feature_cols))
            native_label = "Native_Weight"

        native_map = dict(zip(feature_cols, np.round(native_vals, 5)))
        perm_df[native_label] = perm_df["feature"].map(native_map)
        results[key] = {"model_name": model_name, "base_test_rmse": round(base_rmse, 4), "table": perm_df}

        top10 = perm_df.head(10).sort_values("Permutation_RMSE_Increase", ascending=True)
        colors = ["#e63946" if v > 0 else "#8d99ae" for v in top10["Permutation_RMSE_Increase"]]
        axes[idx].barh(top10["feature"], top10["Permutation_RMSE_Increase"], xerr=top10["Permutation_RMSE_Std"], color=colors, capsize=3)
        axes[idx].axvline(0, color="#1d3557", linewidth=0.8)
        axes[idx].set_title(f"{key.title()} Forecaster Permutation Importance\n({model_name}, Holdout Test)", fontsize=11.5, fontweight="bold")
        axes[idx].set_xlabel("RMSE Increase When Shuffled (Lower = Less Impact)")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "forecast_interpretability.png", dpi=150)
    plt.close(fig)
    return results


def run_feature_importance(clean_df: pd.DataFrame) -> dict[str, Any]:
    """
    Analyze physical & spatial temperature drivers using chronological holdout Permutation Importance
    (RMSE impact in °C) and signed standardized Ridge coefficients (no misleading cross-scale averaging).
    """
    ensure_directories()

    feature_cols = [
        "latitude",
        "longitude",
        "humidity",
        "pressure_mb",
        "uv_index",
        "wind_kph",
        "cloud",
        "visibility_km",
        "precip_mm",
        "air_quality_Ozone",
        "air_quality_PM2.5",
        "month",
        "day_of_year",
    ]
    available_cols = [c for c in feature_cols if c in clean_df.columns]

    # Chronological split (first 80% dates -> train, last 20% dates -> test)
    ordered = clean_df.sort_values("last_updated_dt").reset_index(drop=True)
    split_idx = int(len(ordered) * 0.8)
    train_part = ordered.iloc[:split_idx].sample(min(15000, split_idx), random_state=RANDOM_SEED)
    test_part = ordered.iloc[split_idx:].sample(min(5000, len(ordered) - split_idx), random_state=RANDOM_SEED)

    X_train, y_train = train_part[available_cols], train_part["temperature_celsius"]
    X_test, y_test = test_part[available_cols], test_part["temperature_celsius"]

    rf = RandomForestRegressor(n_estimators=120, max_depth=14, random_state=RANDOM_SEED, n_jobs=1)
    rf.fit(X_train, y_train)
    perm = permutation_importance(
        rf,
        X_test,
        y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=5,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    ridge = Ridge(alpha=1.0, random_state=RANDOM_SEED).fit(X_train_sc, y_train)

    imp_df = pd.DataFrame(
        {
            "feature": available_cols,
            "Permutation_RMSE_Impact_C": np.round(perm.importances_mean, 4),
            "Permutation_Std_C": np.round(perm.importances_std, 4),
            "RF_Impurity_Share": np.round(rf.feature_importances_, 4),
            "Standardized_Ridge_Coef_C": np.round(ridge.coef_, 4),
        }
    ).sort_values("Permutation_RMSE_Impact_C", ascending=False).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))
    top_perm = imp_df.head(10).sort_values("Permutation_RMSE_Impact_C", ascending=True)
    axes[0].barh(top_perm["feature"], top_perm["Permutation_RMSE_Impact_C"], xerr=top_perm["Permutation_Std_C"], color="#2a9d8f", capsize=3)
    axes[0].set_title("Chronological Holdout Permutation Importance\n(Random Forest Physical Temperature Drivers)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Test RMSE Increase When Permuted (°C)")

    ridge_sorted = imp_df.reindex(imp_df["Standardized_Ridge_Coef_C"].abs().sort_values(ascending=True).tail(10).index)
    r_colors = ["#e63946" if v > 0 else "#457b9d" for v in ridge_sorted["Standardized_Ridge_Coef_C"]]
    axes[1].barh(ridge_sorted["feature"], ridge_sorted["Standardized_Ridge_Coef_C"], color=r_colors)
    axes[1].axvline(0, color="#1d3557", linewidth=0.8)
    axes[1].set_title("Signed Standardized Ridge Coefficients\n(°C Change per +1 SD Feature Shift)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Standardized Coefficient (°C / SD)")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    return {
        "importance_table": imp_df,
        "rf_test_r2": round(float(rf.score(X_test, y_test)), 3),
        "rf_test_rmse": round(float(root_mean_squared_error(y_test, rf.predict(X_test))), 3),
    }


def run_spatial_and_geographical_analysis(clean_df: pd.DataFrame) -> dict[str, Any]:
    """Analyze geographical patterns across continents, countries, and latitude/longitude gradients."""
    ensure_directories()

    continent_summary = (
        clean_df.groupby("continent", as_index=False)
        .agg(
            mean_temp_c=("temperature_celsius", "mean"),
            mean_precip_mm=("precip_mm", "mean"),
            mean_humidity=("humidity", "mean"),
            mean_wind_kph=("wind_kph", "mean"),
            mean_pm25=("air_quality_PM2.5", "mean"),
            countries=("country", "nunique"),
            observations=("location_name", "count"),
        )
        .sort_values("mean_temp_c", ascending=False)
        .round(2)
    )

    country_summary = (
        clean_df.groupby(["country", "continent"], as_index=False)
        .agg(
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
            mean_temp_c=("temperature_celsius", "mean"),
            mean_precip_mm=("precip_mm", "mean"),
            mean_pm25=("air_quality_PM2.5", "mean"),
        )
        .round(2)
    )

    city_means = (
        clean_df.groupby(["location_name", "country", "continent"], as_index=False)
        .agg(
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
            mean_temp_c=("temperature_celsius", "mean"),
            mean_precip_mm=("precip_mm", "mean"),
            mean_pm25=("air_quality_PM2.5", "mean"),
        )
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    sc1 = axes[0].scatter(
        city_means["longitude"],
        city_means["latitude"],
        c=city_means["mean_temp_c"],
        cmap="RdYlBu_r",
        s=32,
        alpha=0.85,
        edgecolors="black",
        linewidth=0.25,
    )
    plt.colorbar(sc1, ax=axes[0], label="Mean Temperature (°C)")
    axes[0].set_title("Global Spatial Distribution of Mean Temperature (°C)", fontsize=12.5, fontweight="bold")
    axes[0].set_xlabel("Longitude (°)")
    axes[0].set_ylabel("Latitude (°)")
    axes[0].axhline(0, color="gray", linestyle="--", linewidth=0.7)

    sc2 = axes[1].scatter(
        city_means["longitude"],
        city_means["latitude"],
        c=city_means["mean_precip_mm"],
        cmap="YlGnBu",
        s=32,
        alpha=0.85,
        edgecolors="black",
        linewidth=0.25,
    )
    plt.colorbar(sc2, ax=axes[1], label="Mean Precipitation (mm)")
    axes[1].set_title("Global Spatial Distribution of Mean Precipitation (mm)", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("Longitude (°)")
    axes[1].set_ylabel("Latitude (°)")
    axes[1].axhline(0, color="gray", linestyle="--", linewidth=0.7)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "spatial_global_map.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    order = continent_summary["continent"].tolist()
    sns.violinplot(
        data=clean_df,
        x="continent",
        y="temperature_celsius",
        order=order,
        hue="continent",
        palette="Set2",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Temperature Distribution Across Continents (°C)", fontsize=12.5, fontweight="bold")
    axes[0].set_xlabel("Continent")
    axes[0].set_ylabel("Temperature (°C)")
    axes[0].tick_params(axis="x", rotation=20)

    sns.barplot(
        data=continent_summary.sort_values("mean_precip_mm", ascending=False),
        x="continent",
        y="mean_precip_mm",
        hue="continent",
        palette="Blues_d",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Mean Precipitation Across Continents (mm)", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("Continent")
    axes[1].set_ylabel("Mean Precipitation (mm)")
    axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "geographical_patterns.png", dpi=150)
    plt.close(fig)

    return {
        "continent_summary": continent_summary,
        "country_summary": country_summary,
        "city_means": city_means,
        "warmest_countries": country_summary.sort_values("mean_temp_c", ascending=False).head(5),
        "coldest_countries": country_summary.sort_values("mean_temp_c", ascending=True).head(5),
        "wettest_countries": country_summary.sort_values("mean_precip_mm", ascending=False).head(5),
    }
