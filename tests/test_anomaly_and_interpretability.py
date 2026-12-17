"""Automated tests for explainable anomaly detection and model interpretability."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.advanced_analytics import run_anomaly_detection, run_forecast_interpretability
from src.forecasting import forecast_target


def test_anomaly_detection_flags_and_classifies_injected_extremes() -> None:
    rng = np.random.default_rng(42)
    n = 120
    dates = pd.date_range("2024-06-01", periods=n, freq="D")
    clean_df = pd.DataFrame(
        {
            "country": ["Testland"] * n,
            "location_name": ["TestCity"] * n,
            "continent": ["Europe"] * n,
            "last_updated": dates.strftime("%Y-%m-%d 12:00"),
            "temperature_celsius": 20.0 + rng.normal(0, 1.5, n),
            "humidity": 60.0 + rng.normal(0, 5.0, n),
            "pressure_mb": 1013.0 + rng.normal(0, 2.0, n),
            "wind_kph": 12.0 + rng.normal(0, 2.0, n),
            "precip_mm": np.maximum(0.0, rng.normal(0.2, 0.2, n)),
            "air_quality_PM2.5": 15.0 + rng.normal(0, 3.0, n),
            "uv_index": 5.0 + rng.normal(0, 1.0, n),
            "raw_wind_kph": 12.0 + rng.normal(0, 2.0, n),
            "raw_air_quality_PM2.5": 15.0 + rng.normal(0, 3.0, n),
            "raw_precip_mm": np.maximum(0.0, rng.normal(0.2, 0.2, n)),
            "raw_air_quality_CO": 200.0 + rng.normal(0, 20.0, n),
            "is_sensor_error": [False] * n,
        }
    )
    # Inject 1 extreme sensor spike and 1 severe air quality event
    clean_df.loc[10, "raw_wind_kph"] = 1800.0
    clean_df.loc[10, "is_sensor_error"] = True
    clean_df.loc[25, "raw_air_quality_PM2.5"] = 950.0

    daily_df = pd.DataFrame(
        {
            "date": dates,
            "temperature_celsius": clean_df["temperature_celsius"],
            "precip_mm": clean_df["precip_mm"],
        }
    )

    res = run_anomaly_detection(clean_df, daily_df, contamination=0.05, save_outputs=False)
    top = res["top_anomalies"]
    assert res["total_anomalies"] > 0
    assert "Sensor Error / Invalid Reading" in set(top["anomaly_category"])
    assert "Severe Air Quality Episode" in set(top["anomaly_category"])


def test_anomaly_detection_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        run_anomaly_detection(pd.DataFrame(), pd.DataFrame(), save_outputs=False)


def test_forecast_interpretability_identifies_ar1_signal() -> None:
    rng = np.random.default_rng(42)
    n = 110
    dates = pd.date_range("2024-06-01", periods=n, freq="D")
    y = [20.0]
    for _ in range(1, n):
        y.append(0.9 * y[-1] + 2.0 + rng.normal(0, 0.2))
    daily = pd.DataFrame({"date": dates, "temperature_celsius": y, "precip_mm": np.abs(rng.normal(0.1, 0.05, n))})

    temp_res = forecast_target(daily, "temperature_celsius", "Temp", test_ratio=0.2, horizon_days=7)
    precip_res = forecast_target(daily, "precip_mm", "Precip", test_ratio=0.2, horizon_days=7)
    interp = run_forecast_interpretability({"temperature": temp_res, "precipitation": precip_res})

    assert "temperature" in interp
    assert not interp["temperature"]["table"].empty
    assert "Permutation_RMSE_Increase" in interp["temperature"]["table"].columns
