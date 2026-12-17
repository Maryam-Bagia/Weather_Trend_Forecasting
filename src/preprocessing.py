"""Reproducible data cleaning, validation, outlier auditing, feature engineering, and daily aggregation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.config import (
    AIR_QUALITY_FEATURES,
    CONTINENT_OVERRIDE,
    PROCESSED_DIR,
    SOUTH_AMERICA_COUNTRIES,
    WEATHER_CORE_FEATURES,
    ensure_directories,
)
from src.data_loader import validate_raw_schema

logger = logging.getLogger(__name__)

# Physical plausibility thresholds used ONLY to isolate clear sensor errors
# (legitimate storms and severe pollution episodes remain intact).
PHYSICAL_BOUNDS = {
    "temperature_celsius": (-90.0, 60.0),
    "humidity": (0.0, 100.0),
    "cloud": (0.0, 100.0),
    "precip_mm": (0.0, 1000.0),
    "wind_kph": (0.0, 410.0),
    "gust_kph": (0.0, 450.0),
    "pressure_mb": (850.0, 1090.0),
    "uv_index": (0.0, 20.0),
}

NON_NEGATIVE_POLLUTANTS = [
    "air_quality_Carbon_Monoxide",
    "air_quality_Ozone",
    "air_quality_Nitrogen_dioxide",
    "air_quality_Sulphur_dioxide",
    "air_quality_PM2.5",
    "air_quality_PM10",
]


@dataclass
class PreprocessingResult:
    """Container for cleaned, normalized, and daily aggregated datasets plus audit stats."""

    raw_df: pd.DataFrame
    clean_df: pd.DataFrame
    normalized_df: pd.DataFrame
    daily_df: pd.DataFrame
    audit: dict[str, Any]


def map_continent(row: pd.Series) -> str:
    """Resolve continent cleanly from timezone, country, and latitude."""
    tz = str(row.get("timezone", ""))
    country = str(row.get("country", ""))

    if tz in CONTINENT_OVERRIDE:
        return CONTINENT_OVERRIDE[tz]

    prefix = tz.split("/")[0]
    if prefix in {"Asia", "Europe", "Africa"}:
        return prefix
    if prefix in {"Pacific", "Australia"}:
        return "Oceania"
    if prefix == "America":
        if country in SOUTH_AMERICA_COUNTRIES or float(row.get("latitude", 0.0)) < 12.0:
            return "South America"
        return "North America"
    if prefix == "Indian":
        return "Asia" if float(row.get("longitude", 0.0)) > 60.0 else "Africa"
    if prefix == "Atlantic":
        return "Europe" if float(row.get("latitude", 0.0)) > 30.0 else "Africa"
    return "Other"


def map_climate_zone(latitude: float) -> str:
    """Classify latitude into major geographic climate belts."""
    abs_lat = abs(float(latitude))
    if abs_lat < 23.5:
        return "Tropical (<23.5°)"
    if abs_lat < 35.0:
        return "Subtropical (23.5°-35°)"
    if abs_lat < 55.0:
        return "Temperate (35°-55°)"
    return "Polar / Subpolar (>55°)"


def map_season(month: int, latitude: float) -> str:
    """Assign meteorological season adjusted for Northern vs. Southern Hemisphere."""
    north = latitude >= 0
    if month in (12, 1, 2):
        return "Winter" if north else "Summer"
    if month in (3, 4, 5):
        return "Spring" if north else "Autumn"
    if month in (6, 7, 8):
        return "Summer" if north else "Winter"
    return "Autumn" if north else "Spring"


def run_preprocessing(raw_df: pd.DataFrame, save_outputs: bool = True) -> PreprocessingResult:
    """
    Clean raw weather observations reproducibly without overwriting the raw dataset.

    Steps:
    1. Validate schema and preserve raw input untouched.
    2. Normalize string/categorical fields safely without converting NaNs to literal 'nan'.
    3. Parse and validate `last_updated` datetimes, sort chronologically, and drop duplicates.
    4. Coerce numeric dtypes, convert sentinel values (e.g. -9999) and impossible physical
       sensor readings (e.g. wind_kph > 410) to NaN while preserving genuine weather extremes.
    5. Impute missing values chronologically within each location (ffill -> global median).
    6. Record statistical IQR outlier counts without deleting legitimate severe weather.
    7. Generate exploratory StandardScaler / MinMaxScaler dataset (not used in forecasting).
    8. Build continuous daily global time series with explicit partial-day & gap auditing.
    """
    validate_raw_schema(raw_df)
    ensure_directories()
    df = raw_df.copy()

    initial_rows, initial_cols = df.shape

    # 1. Clean text columns without corrupting real NaNs or valid place names like "Nan" (Thailand)
    text_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in text_cols:
        series = df[col]
        is_missing = series.isna()
        cleaned_str = series.where(~is_missing, "").astype(str).str.strip()
        is_missing = is_missing | (cleaned_str == "")
        df[col] = cleaned_str.mask(is_missing, np.nan)

    if "condition_text" in df.columns:
        df["condition_text"] = df["condition_text"].where(
            df["condition_text"].isna(), df["condition_text"].str.title()
        )

    # 2. Parse last_updated for chronological sorting and time-series integrity
    df["last_updated_dt"] = pd.to_datetime(df["last_updated"], errors="coerce")
    invalid_timestamps = int(df["last_updated_dt"].isna().sum())
    if invalid_timestamps == len(df):
        raise ValueError("All rows have unparseable 'last_updated' timestamps.")
    df = df.dropna(subset=["last_updated_dt"]).copy()
    df = df.sort_values(["last_updated_dt", "country", "location_name"]).reset_index(drop=True)

    # Deduplicate same location + timestamp observations
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["country", "location_name", "last_updated_dt"]).reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)

    # 3. Numeric type validation & coercion
    candidate_numeric = [
        c
        for c in (
            ["latitude", "longitude", "last_updated_epoch"]
            + WEATHER_CORE_FEATURES
            + AIR_QUALITY_FEATURES
            + ["wind_mph", "gust_mph", "precip_in", "pressure_in", "visibility_miles", "temperature_fahrenheit", "feels_like_fahrenheit", "wind_degree", "moon_illumination"]
        )
        if c in df.columns
    ]
    coerced_to_nan: dict[str, int] = {}
    for col in candidate_numeric:
        before_na = int(df[col].isna().sum())
        df[col] = pd.to_numeric(df[col], errors="coerce")
        after_na = int(df[col].isna().sum())
        if after_na > before_na:
            coerced_to_nan[col] = after_na - before_na

    initial_missing = int(df.isna().sum().sum())

    # Preserve raw values for anomaly & sensor-error auditing
    df["raw_wind_kph"] = df["wind_kph"]
    df["raw_precip_mm"] = df["precip_mm"]
    if "air_quality_PM2.5" in df.columns:
        df["raw_air_quality_PM2.5"] = df["air_quality_PM2.5"]
    if "air_quality_Carbon_Monoxide" in df.columns:
        df["raw_air_quality_CO"] = df["air_quality_Carbon_Monoxide"]

    # 4. Sentinel values (e.g., -9999) and physically impossible sensor error flagging
    df["is_sensor_error"] = False
    sentinels_replaced: dict[str, int] = {}
    for col in NON_NEGATIVE_POLLUTANTS:
        if col in df.columns:
            neg_mask = df[col] < 0
            count = int(neg_mask.sum())
            if count > 0:
                sentinels_replaced[col] = count
                df["is_sensor_error"] = df["is_sensor_error"] | neg_mask
                df.loc[neg_mask, col] = np.nan

    sensor_errors_replaced: dict[str, int] = {}
    for col, (low, high) in PHYSICAL_BOUNDS.items():
        if col not in df.columns:
            continue
        if col in {"humidity", "cloud"}:
            out_mask = (df[col] < low) | (df[col] > high)
            if out_mask.any():
                sensor_errors_replaced[col] = int(out_mask.sum())
                df["is_sensor_error"] = df["is_sensor_error"] | out_mask
                df[col] = df[col].clip(low, high)
        else:
            err_mask = (df[col] < low) | (df[col] > high)
            if err_mask.any():
                sensor_errors_replaced[col] = int(err_mask.sum())
                df["is_sensor_error"] = df["is_sensor_error"] | err_mask
                df.loc[err_mask, col] = np.nan

    # 5. Chronological, location-aware missing value imputation (ffill past -> median fallback)
    df = df.sort_values(["location_name", "last_updated_dt"]).reset_index(drop=True)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    imputed_counts: dict[str, int] = {}
    for col in numeric_cols:
        missing_count = int(df[col].isna().sum())
        if missing_count > 0:
            imputed_counts[col] = missing_count
            # Forward-fill past observations within the same city first (no future leakage),
            # then fall back to the city's median and global median.
            df[col] = df.groupby("location_name")[col].ffill()
            if df[col].isna().any():
                df[col] = df.groupby("location_name")[col].transform(lambda s: s.fillna(s.median()))
            if df[col].isna().any():
                global_med = df[col].median()
                df[col] = df[col].fillna(0.0 if pd.isna(global_med) else global_med)

    for col in df.select_dtypes(include=["object", "string"]).columns:
        missing_count = int(df[col].isna().sum())
        if missing_count > 0:
            imputed_counts[col] = missing_count
            mode_vals = df[col].mode(dropna=True)
            fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
            df[col] = df[col].fillna(fill_val)

    # Restore strict chronological ordering
    df = df.sort_values(["last_updated_dt", "country", "location_name"]).reset_index(drop=True)

    # Synchronize unit-converted columns after sensor-error fixes
    if "wind_kph" in df.columns:
        df["wind_mph"] = (df["wind_kph"] * 0.621371).round(2)
    if "gust_kph" in df.columns:
        df["gust_mph"] = (df["gust_kph"] * 0.621371).round(2)
    if "precip_mm" in df.columns:
        df["precip_in"] = (df["precip_mm"] * 0.0393701).round(4)

    # 6. Statistical IQR outlier auditing (preserved intact, NOT deleted or capped)
    iqr_audit_cols = [
        c
        for c in ["temperature_celsius", "wind_kph", "precip_mm", "pressure_mb", "humidity", "air_quality_PM2.5"]
        if c in df.columns
    ]
    statistical_iqr_outliers: dict[str, int] = {}
    any_iqr_outlier = pd.Series(False, index=df.index)
    for col in iqr_audit_cols:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        if iqr > 0:
            low_fence = q1 - 3.0 * iqr
            high_fence = q3 + 3.0 * iqr
            mask = (df[col] < low_fence) | (df[col] > high_fence)
        else:
            mask = pd.Series(False, index=df.index)
        statistical_iqr_outliers[col] = int(mask.sum())
        any_iqr_outlier = any_iqr_outlier | mask
    df["is_iqr_extreme"] = any_iqr_outlier

    # 7. Target validation
    if df["temperature_celsius"].isna().any() or not df["temperature_celsius"].between(-90.0, 60.0).all():
        raise ValueError("Target 'temperature_celsius' failed post-cleaning physical validation.")
    if df["precip_mm"].isna().any() or (df["precip_mm"] < 0).any():
        raise ValueError("Target 'precip_mm' failed post-cleaning non-negativity validation.")

    # 8. Temporal, spatial & climatic feature engineering
    df["date"] = df["last_updated_dt"].dt.normalize()
    df["year"] = df["last_updated_dt"].dt.year
    df["month"] = df["last_updated_dt"].dt.month
    df["day"] = df["last_updated_dt"].dt.day
    df["day_of_week"] = df["last_updated_dt"].dt.day_of_week
    df["day_of_year"] = df["last_updated_dt"].dt.day_of_year
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["hemisphere"] = np.where(df["latitude"] >= 0, "Northern", "Southern")
    df["continent"] = df.apply(map_continent, axis=1)
    df["climate_zone"] = df["latitude"].apply(map_climate_zone)
    df["season"] = [map_season(m, lat) for m, lat in zip(df["month"], df["latitude"])]

    # 9. Exploratory feature scaling (for EDA/clustering only; forecasting scales inside train folds)
    scale_features = [c for c in (WEATHER_CORE_FEATURES + AIR_QUALITY_FEATURES) if c in df.columns]
    std_scaled = StandardScaler().fit_transform(df[scale_features])
    mm_scaled = MinMaxScaler().fit_transform(df[scale_features])

    normalized_df = df[["country", "location_name", "continent", "last_updated_dt", "date"]].copy()
    for idx, col in enumerate(scale_features):
        normalized_df[f"{col}_zscore"] = np.round(std_scaled[:, idx], 4)
        normalized_df[f"{col}_minmax"] = np.round(mm_scaled[:, idx], 4)

    # 10. Daily global time-series aggregation based on last_updated
    agg_dict: dict[str, tuple[str, str]] = {
        "temperature_celsius": ("temperature_celsius", "mean"),
        "temperature_min": ("temperature_celsius", "min"),
        "temperature_max": ("temperature_celsius", "max"),
        "temperature_std": ("temperature_celsius", "std"),
        "precip_mm": ("precip_mm", "mean"),
        "precip_total_mm": ("precip_mm", "sum"),
        "humidity": ("humidity", "mean"),
        "wind_kph": ("wind_kph", "mean"),
        "pressure_mb": ("pressure_mb", "mean"),
        "n_observations": ("location_name", "count"),
    }
    optional_aggs = {
        "feels_like_celsius": ("feels_like_celsius", "mean"),
        "cloud": ("cloud", "mean"),
        "uv_index": ("uv_index", "mean"),
        "air_quality_PM2_5": ("air_quality_PM2.5", "mean"),
        "air_quality_PM10": ("air_quality_PM10", "mean"),
        "air_quality_Ozone": ("air_quality_Ozone", "mean"),
        "air_quality_Carbon_Monoxide": ("air_quality_Carbon_Monoxide", "mean"),
        "air_quality_Nitrogen_dioxide": ("air_quality_Nitrogen_dioxide", "mean"),
    }
    for out_col, spec in optional_aggs.items():
        if spec[0] in df.columns:
            agg_dict[out_col] = spec

    daily_raw = df.groupby("date", as_index=False).agg(**agg_dict).sort_values("date").reset_index(drop=True)
    daily_raw["temperature_std"] = daily_raw["temperature_std"].fillna(0.0)

    # Identify genuinely missing calendar days prior to partial-day filtering
    raw_full_range = pd.date_range(daily_raw["date"].min(), daily_raw["date"].max(), freq="D")
    missing_dates_raw = [d.strftime("%Y-%m-%d") for d in sorted(set(raw_full_range) - set(daily_raw["date"]))]

    # Filter incomplete snapshot days (< 50% of median daily station coverage) to avoid aggregation bias
    median_daily_obs = float(daily_raw["n_observations"].median())
    min_obs_threshold = median_daily_obs * 0.5
    partial_mask = daily_raw["n_observations"] < min_obs_threshold
    partial_dates = [d.strftime("%Y-%m-%d") for d in daily_raw.loc[partial_mask, "date"]]
    daily_filtered = daily_raw.loc[~partial_mask].copy()

    if daily_filtered.empty:
        daily_filtered = daily_raw.copy()
        partial_dates = []

    full_date_range = pd.date_range(daily_filtered["date"].min(), daily_filtered["date"].max(), freq="D")
    observed_dates = set(daily_filtered["date"])
    daily_df = (
        daily_filtered.set_index("date")
        .reindex(full_date_range)
        .rename_axis("date")
        .interpolate(method="time")
        .reset_index()
    )
    daily_df["is_interpolated_day"] = ~daily_df["date"].isin(observed_dates)
    daily_df["n_observations"] = daily_df["n_observations"].round().astype(int)

    missing_calendar_days_interpolated = int(daily_df["is_interpolated_day"].sum())

    audit = {
        "initial_rows": initial_rows,
        "initial_cols": initial_cols,
        "final_rows": len(df),
        "final_cols": df.shape[1],
        "invalid_timestamps_dropped": invalid_timestamps,
        "duplicates_removed": duplicates_removed,
        "coerced_to_nan": coerced_to_nan,
        "initial_missing_values": initial_missing,
        "sentinels_replaced": sentinels_replaced,
        "sensor_errors_corrected": sensor_errors_replaced,
        "imputed_counts": imputed_counts,
        "remaining_missing_values": int(df.isna().sum().sum()),
        "statistical_iqr_outliers": statistical_iqr_outliers,
        "date_start": str(df["date"].min().date()),
        "date_end": str(df["date"].max().date()),
        "unique_dates_observed": int((~daily_df["is_interpolated_day"]).sum()),
        "missing_calendar_dates_raw": missing_dates_raw,
        "partial_days_filtered": len(partial_dates),
        "partial_days_filtered_dates": partial_dates,
        "missing_calendar_days_interpolated": missing_calendar_days_interpolated,
        "unique_countries": int(df["country"].nunique()),
        "unique_locations": int(df["location_name"].nunique()),
        "raw_wind_max_kph": float(raw_df["wind_kph"].max()),
        "clean_wind_max_kph": float(df["wind_kph"].max()),
        "raw_pm25_max": float(raw_df["air_quality_PM2.5"].max()) if "air_quality_PM2.5" in raw_df.columns else 0.0,
        "clean_pm25_max": float(df["air_quality_PM2.5"].max()) if "air_quality_PM2.5" in df.columns else 0.0,
        "raw_co_min": float(raw_df["air_quality_Carbon_Monoxide"].min()) if "air_quality_Carbon_Monoxide" in raw_df.columns else 0.0,
        "clean_co_min": float(df["air_quality_Carbon_Monoxide"].min()) if "air_quality_Carbon_Monoxide" in df.columns else 0.0,
        "scaled_feature_count": len(scale_features),
    }

    logger.info(
        "Preprocessed %d -> %d rows | dupes=%d | sentinels=%s | sensor_errors=%s | partial_days=%s",
        initial_rows,
        len(df),
        duplicates_removed,
        sentinels_replaced,
        sensor_errors_replaced,
        partial_dates,
    )

    if save_outputs:
        df.to_csv(PROCESSED_DIR / "cleaned_weather.csv", index=False)
        normalized_df.to_csv(PROCESSED_DIR / "normalized_weather.csv", index=False)
        daily_df.to_csv(PROCESSED_DIR / "daily_global_weather.csv", index=False)

    return PreprocessingResult(
        raw_df=raw_df,
        clean_df=df,
        normalized_df=normalized_df,
        daily_df=daily_df,
        audit=audit,
    )
