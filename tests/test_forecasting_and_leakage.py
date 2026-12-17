"""Automated tests for time-series forecasting, leakage prevention, uncertainty bands, and metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.forecasting import build_time_series_features, compute_metrics, forecast_target


def _make_synthetic_daily(n_days: int = 140) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-05-01", periods=n_days, freq="D")
    t = np.arange(n_days, dtype=float)
    temp = 24.0 - 0.05 * t + 2.0 * np.sin(2 * np.pi * t / 7.0) + rng.normal(0, 0.25, n_days)
    precip = np.maximum(0.0, 0.25 + 0.1 * np.cos(2 * np.pi * t / 7.0) + rng.normal(0, 0.05, n_days))
    humidity = 60.0 - 0.5 * (temp - 20.0) + rng.normal(0, 2.0, n_days)
    pressure = 1013.0 + rng.normal(0, 2.0, n_days)
    cloud = np.clip(40.0 + 30.0 * precip, 0, 100)
    wind = 12.0 + rng.normal(0, 1.5, n_days)
    return pd.DataFrame(
        {
            "date": dates,
            "temperature_celsius": temp,
            "precip_mm": precip,
            "humidity": humidity,
            "pressure_mb": pressure,
            "cloud": cloud,
            "wind_kph": wind,
        }
    )


def test_causal_feature_engineering_has_zero_future_leakage() -> None:
    df = _make_synthetic_daily(80)
    cutoff = 50
    feat_prefix, cols = build_time_series_features(df.iloc[:cutoff].copy(), "temperature_celsius", ["humidity"])

    # Corrupt all future observations strictly AFTER cutoff
    df_perturbed = df.copy()
    df_perturbed.loc[cutoff:, "temperature_celsius"] = 999.0
    df_perturbed.loc[cutoff:, "humidity"] = -500.0
    feat_full, _ = build_time_series_features(df_perturbed, "temperature_celsius", ["humidity"])

    # Features on every row <= cutoff must be identical regardless of future perturbation
    sub_full = feat_full[feat_full["date"].isin(feat_prefix["date"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(feat_prefix[cols], sub_full[cols])


def test_chronological_splitting_and_recursive_forecast_order() -> None:
    daily = _make_synthetic_daily(140)
    res = forecast_target(
        series_df=daily,
        target_col="temperature_celsius",
        target_label="Synthetic Temp (°C)",
        exog_cols=["humidity", "pressure_mb"],
        test_ratio=0.2,
        horizon_days=14,
        save_model_artifact=False,
    )

    train_dates = pd.to_datetime(res["train_df"]["date"])
    test_dates = pd.to_datetime(res["test_results_df"]["date"])
    future_dates = pd.to_datetime(res["future_df"]["date"])

    assert train_dates.max() < test_dates.min()
    assert test_dates.max() < future_dates.min()
    assert len(res["future_df"]) == 14
    assert future_dates.is_monotonic_increasing

    # Check uncertainty band invariants
    fu = res["future_df"]
    assert (fu["band_lower_80"] <= fu["forecast"]).all()
    assert (fu["forecast"] <= fu["band_upper_80"]).all()
    assert fu["half_width"].is_monotonic_increasing


def test_precipitation_forecasts_are_non_negative() -> None:
    daily = _make_synthetic_daily(120)
    res = forecast_target(
        series_df=daily,
        target_col="precip_mm",
        target_label="Synthetic Precip (mm)",
        exog_cols=["humidity"],
        test_ratio=0.2,
        horizon_days=10,
        save_model_artifact=False,
    )
    assert (res["future_df"]["forecast"] >= 0.0).all()
    assert (res["future_df"]["band_lower_80"] >= 0.0).all()


def test_compute_metrics_validity_and_error_handling() -> None:
    y_true = np.array([10.0, 12.0, 14.0, 16.0])
    y_pred = np.array([10.5, 11.5, 14.5, 15.5])
    m = compute_metrics(y_true, y_pred)
    assert m["MAE"] == pytest.approx(0.5)
    assert m["RMSE"] == pytest.approx(0.5)
    assert m["Pct_Metric_Type"] == "MAPE"
    assert m["R2"] > 0.9

    # Near-zero target should automatically switch to sMAPE without division-by-zero
    m_zero = compute_metrics(np.array([0.0, 0.1, 0.0]), np.array([0.05, 0.15, 0.0]))
    assert m_zero["Pct_Metric_Type"] == "sMAPE"
    assert np.isfinite(m_zero["Pct_Error_%"])

    with pytest.raises(ValueError):
        compute_metrics(np.array([1.0, 2.0]), np.array([1.0]))


def test_forecast_target_rejects_insufficient_history() -> None:
    short_df = _make_synthetic_daily(20)
    with pytest.raises(ValueError, match="Insufficient time-series length"):
        forecast_target(short_df, "temperature_celsius", "Short")
