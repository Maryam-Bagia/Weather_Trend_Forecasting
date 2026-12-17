"""End-to-end execution entry point for the Weather Trend Forecasting project."""

from __future__ import annotations

import json
import logging

from src.advanced_analytics import (
    run_anomaly_detection,
    run_climate_analysis,
    run_environmental_impact,
    run_feature_importance,
    run_forecast_interpretability,
    run_spatial_and_geographical_analysis,
)
from src.config import PROCESSED_DIR, ensure_directories
from src.data_loader import load_raw_dataset
from src.eda import run_basic_eda
from src.forecasting import run_forecasting_pipeline
from src.preprocessing import run_preprocessing
from src.reporting import generate_reports

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")


def main() -> None:
    ensure_directories()

    print("[1/8] Loading Global Weather Repository dataset...")
    raw_df = load_raw_dataset()
    print(f"      Loaded {raw_df.shape[0]:,} rows x {raw_df.shape[1]} columns.")

    print("[2/8] Running reproducible cleaning, validation, outlier auditing & normalization...")
    prep = run_preprocessing(raw_df, save_outputs=True)
    (PROCESSED_DIR / "audit_summary.json").write_text(json.dumps(prep.audit, indent=2), encoding="utf-8")
    print(
        f"      Cleaned dataset: {prep.audit['final_rows']:,} rows | "
        f"missing remaining: {prep.audit['remaining_missing_values']} | "
        f"sentinels fixed: {prep.audit['sentinels_replaced']} | "
        f"sensor errors fixed: {prep.audit['sensor_errors_corrected']}"
    )

    print("[3/8] Running Exploratory Data Analysis (EDA)...")
    eda_res = run_basic_eda(prep.clean_df, prep.daily_df)

    print("[4/8] Running Explainable Anomaly Detection (Isolation Forest + Rolling Z-Score)...")
    anomaly_res = run_anomaly_detection(prep.clean_df, prep.daily_df, save_outputs=True)
    print(
        f"      Flagged {anomaly_res['total_anomalies']} anomalies ({anomaly_res['anomaly_pct']}%) | "
        f"breakdown: {anomaly_res['category_breakdown']}"
    )

    print("[5/8] Running Domain Analyses (Climate, Air Quality, Physical Drivers, Spatial & Geographical)...")
    climate_res = run_climate_analysis(prep.clean_df, prep.daily_df)
    env_res = run_environmental_impact(prep.clean_df)
    feat_res = run_feature_importance(prep.clean_df)
    spatial_res = run_spatial_and_geographical_analysis(prep.clean_df)
    feat_res["importance_table"].to_csv(PROCESSED_DIR / "physical_feature_importance.csv", index=False)

    print("[6/8] Training, cross-validating & evaluating forecasting models + ensembles...")
    forecast_res = run_forecasting_pipeline(prep.daily_df, save_outputs=True)
    forecast_res["temperature"]["test_results_df"].to_csv(PROCESSED_DIR / "test_predictions_temp.csv", index=False)
    forecast_res["precipitation"]["test_results_df"].to_csv(PROCESSED_DIR / "test_predictions_precip.csv", index=False)
    (PROCESSED_DIR / "forecast_meta.json").write_text(
        json.dumps(
            {
                "temperature": {
                    "ensemble_weights": forecast_res["temperature"]["ensemble_weights"],
                    "ensemble_beat_best_single": forecast_res["temperature"]["ensemble_beat_best_single"],
                    "best_single_model": forecast_res["temperature"]["best_single_model"],
                    "best_single_rmse": forecast_res["temperature"]["best_single_rmse"],
                    "best_ensemble_rmse": forecast_res["temperature"]["best_ensemble_rmse"],
                    "uncertainty_meta": forecast_res["temperature"]["uncertainty_meta"],
                },
                "precipitation": {
                    "ensemble_weights": forecast_res["precipitation"]["ensemble_weights"],
                    "ensemble_beat_best_single": forecast_res["precipitation"]["ensemble_beat_best_single"],
                    "best_single_model": forecast_res["precipitation"]["best_single_model"],
                    "best_single_rmse": forecast_res["precipitation"]["best_single_rmse"],
                    "best_ensemble_rmse": forecast_res["precipitation"]["best_ensemble_rmse"],
                    "uncertainty_meta": forecast_res["precipitation"]["uncertainty_meta"],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n--- Temperature Forecast Leaderboard ---")
    print(forecast_res["temperature"]["metrics_df"].to_string(index=False))
    print("\n--- Precipitation Forecast Leaderboard ---")
    print(forecast_res["precipitation"]["metrics_df"].to_string(index=False))

    print("\n[7/8] Running Forecast Model Interpretability (Holdout Permutation Importance)...")
    interp_res = run_forecast_interpretability(forecast_res)
    interp_res["temperature"]["table"].to_csv(PROCESSED_DIR / "forecast_interpretability_temp.csv", index=False)
    interp_res["precipitation"]["table"].to_csv(PROCESSED_DIR / "forecast_interpretability_precip.csv", index=False)

    print("[8/8] Generating 18-Section Markdown & HTML Technical Reports...")
    md_path, html_path = generate_reports(
        audit=prep.audit,
        eda_res=eda_res,
        anomaly_res=anomaly_res,
        climate_res=climate_res,
        env_res=env_res,
        feat_res=feat_res,
        spatial_res=spatial_res,
        forecast_res=forecast_res,
        interp_res=interp_res,
    )
    print(f"      Reports saved to:\n      - {md_path}\n      - {html_path}")
    print("\nPipeline complete!")


if __name__ == "__main__":
    main()
