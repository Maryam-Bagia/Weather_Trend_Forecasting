"""Automated tests for data loading, validation, cleaning, sentinel handling, and daily aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_raw_dataset, validate_raw_schema
from src.preprocessing import run_preprocessing


def _make_synthetic_raw(n_days: int = 30) -> pd.DataFrame:
    dates = pd.date_range("2024-06-01", periods=n_days, freq="D")
    rows = []
    for i, d in enumerate(dates):
        for city, country, lat, lon, tz, base_t in [
            ("London", "United Kingdom", 51.5, -0.1, "Europe/London", 18.0),
            ("Cairo", "Egypt", 30.0, 31.2, "Africa/Cairo", 30.0),
            ("Tokyo", "Japan", 35.7, 139.7, "Asia/Tokyo", 24.0),
        ]:
            rows.append(
                {
                    "country": country,
                    "location_name": city,
                    "latitude": lat,
                    "longitude": lon,
                    "timezone": tz,
                    "last_updated_epoch": int(d.timestamp()),
                    "last_updated": d.strftime("%Y-%m-%d 12:00"),
                    "temperature_celsius": base_t + np.sin(i / 4.0),
                    "feels_like_celsius": base_t + np.sin(i / 4.0),
                    "condition_text": "Partly cloudy" if i % 2 == 0 else "Partly Cloudy",
                    "wind_kph": 12.0 + (i % 5),
                    "gust_kph": 18.0 + (i % 5),
                    "pressure_mb": 1013.0,
                    "precip_mm": 0.5 if i % 3 == 0 else 0.0,
                    "humidity": 60,
                    "cloud": 35,
                    "visibility_km": 10.0,
                    "uv_index": 5.0,
                    "air_quality_Carbon_Monoxide": 220.0,
                    "air_quality_Ozone": 55.0,
                    "air_quality_Nitrogen_dioxide": 10.0,
                    "air_quality_Sulphur_dioxide": 2.0,
                    "air_quality_PM2.5": 14.0,
                    "air_quality_PM10": 22.0,
                    "air_quality_us-epa-index": 1,
                    "air_quality_gb-defra-index": 2,
                }
            )
    return pd.DataFrame(rows)


def test_validate_raw_schema_rejects_empty_and_missing_columns() -> None:
    with pytest.raises(ValueError, match="empty"):
        validate_raw_schema(pd.DataFrame())

    bad_df = pd.DataFrame({"country": ["UK"], "location_name": ["London"]})
    with pytest.raises(ValueError, match="missing required columns"):
        validate_raw_schema(bad_df)


def test_load_raw_dataset_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_raw_dataset("non_existent_weather_file_12345.csv")


def test_preprocessing_preserves_raw_and_handles_missing_and_duplicates() -> None:
    raw = _make_synthetic_raw(20)
    # Shuffle rows, inject duplicate, real NaN in text & numeric, and literal "nan" string
    raw_copy = raw.copy()
    raw_copy.loc[0, "condition_text"] = np.nan
    raw_copy.loc[1, "condition_text"] = "  "
    raw_copy.loc[2, "humidity"] = np.nan
    dup_row = raw_copy.iloc[[5]].copy()
    shuffled = pd.concat([raw_copy.sample(frac=1.0, random_state=42), dup_row], ignore_index=True)

    raw_snapshot = shuffled.copy()
    res = run_preprocessing(shuffled, save_outputs=False)

    # Raw input DataFrame must never be mutated
    pd.testing.assert_frame_equal(shuffled, raw_snapshot)

    assert res.audit["duplicates_removed"] == 1
    assert res.audit["remaining_missing_values"] == 0
    assert res.clean_df["last_updated_dt"].is_monotonic_increasing


def test_preprocessing_preserves_nan_thailand_city_name() -> None:
    raw = _make_synthetic_raw(15)
    raw.loc[raw["location_name"] == "Tokyo", "country"] = "Thailand"
    raw.loc[raw["location_name"] == "Tokyo", "location_name"] = "Nan"

    res = run_preprocessing(raw, save_outputs=False)
    assert (res.clean_df["location_name"] == "Nan").sum() == 15
    assert res.audit["unique_locations"] == 3


def test_preprocessing_replaces_sentinels_and_sensor_errors_but_preserves_storms() -> None:
    raw = _make_synthetic_raw(15)
    # Inject sentinel negative pollutant (-9999) and impossible wind sensor spike (2963.2)
    raw.loc[3, "air_quality_Carbon_Monoxide"] = -9999.0
    raw.loc[6, "wind_kph"] = 2963.2
    # Inject legitimate severe hurricane wind (135.0 kph) -> MUST be preserved!
    raw.loc[9, "wind_kph"] = 135.0

    res = run_preprocessing(raw, save_outputs=False)
    clean = res.clean_df

    assert res.audit["sentinels_replaced"].get("air_quality_Carbon_Monoxide") == 1
    assert res.audit["sensor_errors_corrected"].get("wind_kph") == 1
    assert clean["air_quality_Carbon_Monoxide"].min() >= 0.0
    assert clean["wind_kph"].max() <= 410.0
    # Verify legitimate storm observation (135 kph) was NOT erased/capped
    assert (clean["wind_kph"] == 135.0).any()


def test_daily_aggregation_filters_partial_days_and_flags_interpolated_gaps() -> None:
    raw = _make_synthetic_raw(12)
    # Remove all rows on day 5 (2024-06-06) -> creates a genuine missing calendar day
    raw = raw[raw["last_updated"] != "2024-06-06 12:00"].copy()
    # Keep only 1 city on day 9 (2024-06-10) -> creates a partial-coverage day (<50% of 3 cities)
    mask_partial = (raw["last_updated"] == "2024-06-10 12:00") & (raw["location_name"] != "London")
    raw = raw[~mask_partial].copy()

    res = run_preprocessing(raw, save_outputs=False)
    daily = res.daily_df

    assert len(daily) == 12  # continuous 12-day daily grid restored
    assert "2024-06-06" in res.audit["missing_calendar_dates_raw"]
    assert "2024-06-10" in res.audit["partial_days_filtered_dates"]
    assert daily["is_interpolated_day"].sum() == 2
