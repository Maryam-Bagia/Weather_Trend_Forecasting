"""Exploratory Data Analysis (EDA) computations, visualizations, and analytical insights."""

from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, WEATHER_CORE_FEATURES, ensure_directories

sns.set_theme(style="whitegrid", palette="deep")


def run_basic_eda(clean_df: pd.DataFrame, daily_df: pd.DataFrame) -> dict[str, Any]:
    """Generate comprehensive EDA summary statistics, visualizations, and data-backed insights."""
    ensure_directories()
    daily = daily_df.copy()

    # 1. Summary statistics
    summary_cols = [c for c in WEATHER_CORE_FEATURES + ["air_quality_PM2.5", "air_quality_Ozone"] if c in clean_df.columns]
    summary_stats = clean_df[summary_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2)

    # 2. Correlation matrix
    corr_cols = [
        "temperature_celsius",
        "humidity",
        "precip_mm",
        "wind_kph",
        "pressure_mb",
        "cloud",
        "uv_index",
        "visibility_km",
        "air_quality_PM2.5",
        "air_quality_Ozone",
        "air_quality_Carbon_Monoxide",
    ]
    corr_cols = [c for c in corr_cols if c in clean_df.columns]
    corr_matrix = clean_df[corr_cols].corr().round(3)

    # --- Figure 1: Temperature Distribution & Daily Trend ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    sns.histplot(clean_df["temperature_celsius"], bins=45, kde=True, color="#e76f51", ax=axes[0])
    mean_t = float(clean_df["temperature_celsius"].mean())
    med_t = float(clean_df["temperature_celsius"].median())
    axes[0].axvline(mean_t, color="#264653", linestyle="--", linewidth=1.8, label=f"Mean: {mean_t:.1f}°C")
    axes[0].axvline(med_t, color="#2a9d8f", linestyle=":", linewidth=1.8, label=f"Median: {med_t:.1f}°C")
    axes[0].set_title("Global Temperature Distribution (°C)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Temperature (°C)")
    axes[0].set_ylabel("Observation Count")
    axes[0].legend()

    daily["temp_roll7"] = daily["temperature_celsius"].rolling(7, min_periods=1).mean()
    axes[1].plot(daily["date"], daily["temperature_celsius"], alpha=0.45, color="#f4a261", label="Daily Global Mean (°C)")
    axes[1].plot(daily["date"], daily["temp_roll7"], color="#d62828", linewidth=2.2, label="7-Day Rolling Mean (°C)")
    axes[1].set_title("Global Mean Temperature Over Time (last_updated)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Date (last_updated)")
    axes[1].set_ylabel("Temperature (°C)")
    axes[1].legend()
    plt.xticks(rotation=25)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_temperature_overview.png", dpi=150)
    plt.close(fig)

    # --- Figure 2: Precipitation Distribution (Zero-inflated + Rainy Events) & Daily Trend ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    rainy = clean_df[clean_df["precip_mm"] > 0]
    dry_pct = float((clean_df["precip_mm"] == 0).mean() * 100.0)
    sns.histplot(rainy["precip_mm"], bins=40, log_scale=(False, True), color="#219ebc", ax=axes[0])
    axes[0].set_title(f"Precipitation Distribution (Rainy Events > 0 mm; {dry_pct:.1f}% Dry)", fontsize=12.5, fontweight="bold")
    axes[0].set_xlabel("Precipitation (mm)")
    axes[0].set_ylabel("Observation Count (Log Scale)")

    daily["precip_roll7"] = daily["precip_mm"].rolling(7, min_periods=1).mean()
    axes[1].bar(daily["date"], daily["precip_mm"], alpha=0.35, color="#8ecae6", label="Daily Global Mean (mm)")
    axes[1].plot(daily["date"], daily["precip_roll7"], color="#023047", linewidth=2.2, label="7-Day Rolling Mean (mm)")
    axes[1].set_title("Global Mean Precipitation Over Time (last_updated)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Date (last_updated)")
    axes[1].set_ylabel("Precipitation (mm)")
    axes[1].legend()
    plt.xticks(rotation=25)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_precipitation_overview.png", dpi=150)
    plt.close(fig)

    # --- Figure 3: Humidity Trends & Wind Speed Patterns ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    daily["hum_roll7"] = daily["humidity"].rolling(7, min_periods=1).mean()
    axes[0].plot(daily["date"], daily["humidity"], alpha=0.45, color="#52b788", label="Daily Mean Humidity (%)")
    axes[0].plot(daily["date"], daily["hum_roll7"], color="#1b4332", linewidth=2.2, label="7-Day Rolling Mean (%)")
    axes[0].set_title("Global Mean Relative Humidity Over Time (%)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Date (last_updated)")
    axes[0].set_ylabel("Relative Humidity (%)")
    axes[0].legend()
    axes[0].tick_params(axis="x", rotation=25)

    wind_capped_vis = clean_df["wind_kph"].clip(upper=80)
    sns.histplot(wind_capped_vis, bins=35, kde=True, color="#457b9d", ax=axes[1])
    axes[1].axvline(float(clean_df["wind_kph"].mean()), color="#1d3557", linestyle="--", label=f"Mean: {clean_df['wind_kph'].mean():.1f} kph")
    axes[1].axvline(float(clean_df["wind_kph"].median()), color="#e63946", linestyle=":", label=f"Median: {clean_df['wind_kph'].median():.1f} kph")
    axes[1].set_title("Wind Speed Distribution (kph, visual cap 80 kph; max preserved)", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("Wind Speed (km/h)")
    axes[1].set_ylabel("Observation Count")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_humidity_and_wind.png", dpi=150)
    plt.close(fig)

    # --- Figure 4: Correlation Heatmap ---
    fig, ax = plt.subplots(figsize=(11, 8.5))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Matrix: Meteorological & Air Quality Variables", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # --- Figure 5: Monthly Patterns & Top Conditions ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    top_cond = clean_df["condition_text"].value_counts().head(10)
    sns.barplot(x=top_cond.values, y=top_cond.index, hue=top_cond.index, palette="viridis", legend=False, ax=axes[0])
    axes[0].set_title("Top 10 Global Weather Conditions", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Observation Count")
    axes[0].set_ylabel("Weather Condition")

    monthly = (
        clean_df.groupby("month", as_index=False)
        .agg(
            mean_temp=("temperature_celsius", "mean"),
            mean_precip=("precip_mm", "mean"),
            mean_humidity=("humidity", "mean"),
            mean_wind=("wind_kph", "mean"),
        )
        .sort_values("month")
        .round(3)
    )
    ax_temp = axes[1]
    ax_precip = ax_temp.twinx()
    l1 = ax_temp.plot(monthly["month"], monthly["mean_temp"], marker="o", color="#e63946", linewidth=2.2, label="Mean Temp (°C)")
    b1 = ax_precip.bar(monthly["month"], monthly["mean_precip"], alpha=0.35, color="#457b9d", label="Mean Precip (mm)")
    ax_temp.set_title("Monthly Global Temperature vs. Precipitation (May–Dec 2024)", fontsize=12.5, fontweight="bold")
    ax_temp.set_xlabel("Month (2024)")
    ax_temp.set_ylabel("Mean Temperature (°C)", color="#e63946")
    ax_precip.set_ylabel("Mean Precipitation (mm)", color="#457b9d")
    ax_temp.set_xticks(monthly["month"])
    lines = l1 + [b1]
    labels = [l.get_label() for l in lines]
    ax_temp.legend(lines, labels, loc="upper right")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_conditions_and_monthly.png", dpi=150)
    plt.close(fig)

    # --- Figure 6: Outlier Analysis & Bivariate Weather Relationships ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    outlier_cols = [c for c in ["temperature_celsius", "humidity", "wind_kph", "pressure_mb", "precip_mm"] if c in clean_df.columns]
    z_df = ((clean_df[outlier_cols] - clean_df[outlier_cols].mean()) / clean_df[outlier_cols].std()).melt(
        var_name="Variable", value_name="Z-Score"
    )
    sns.boxplot(data=z_df, x="Z-Score", y="Variable", color="#a8dadc", fliersize=2, ax=axes[0])
    axes[0].axvline(-3, color="#e63946", linestyle="--", linewidth=1.2, label="|Z| = 3")
    axes[0].axvline(3, color="#e63946", linestyle="--", linewidth=1.2)
    axes[0].set_title("Standardized Outlier Distribution Across Core Weather Variables", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Standardized Z-Score (σ)")
    axes[0].legend()

    sample_rel = clean_df.sample(min(5000, len(clean_df)), random_state=42)
    sns.regplot(
        data=sample_rel,
        x="temperature_celsius",
        y="humidity",
        scatter_kws={"alpha": 0.18, "s": 10, "color": "#457b9d"},
        line_kws={"color": "#e63946", "linewidth": 2.2},
        ax=axes[1],
    )
    th_corr = float(corr_matrix.loc["temperature_celsius", "humidity"])
    axes[1].set_title(f"Temperature vs. Relative Humidity (r = {th_corr:.3f})", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("Temperature (°C)")
    axes[1].set_ylabel("Relative Humidity (%)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_outlier_and_relationships.png", dpi=150)
    plt.close(fig)

    rain_pct = float((clean_df["precip_mm"] > 0).mean() * 100)
    temp_uv_corr = float(corr_matrix.loc["temperature_celsius", "uv_index"])
    precip_hum_corr = float(corr_matrix.loc["precip_mm", "humidity"])

    july_vals = monthly.loc[monthly["month"] == 7, "mean_temp"].values
    july_text = f"{july_vals[0]:.2f}°C" if len(july_vals) > 0 else "mid-summer"
    observations = [
        f"Global temperature is left-skewed (mean {mean_t:.2f}°C vs. median {med_t:.2f}°C), reflecting dense tropical/northern-summer stations alongside colder high-latitude winter points.",
        f"Precipitation is strongly zero-inflated: {dry_pct:.1f}% of observations record 0.0 mm rainfall, while rainy events ({rain_pct:.1f}%) are right-skewed.",
        f"Relative humidity correlates negatively with temperature (r = {th_corr:.3f}) and positively with precipitation (r = {precip_hum_corr:.3f}).",
        f"UV index shows the strongest positive linear association with temperature (r = {temp_uv_corr:.3f}) due to solar irradiance.",
        f"Monthly global mean temperature peaks around July ({july_text}) and declines through December because Northern Hemisphere landmass stations dominate global coverage.",
    ]

    return {
        "summary_stats": summary_stats,
        "corr_matrix": corr_matrix,
        "top_conditions": top_cond.to_dict(),
        "monthly_summary": monthly,
        "rainy_observation_pct": round(rain_pct, 2),
        "dry_observation_pct": round(dry_pct, 2),
        "temp_humidity_corr": round(th_corr, 3),
        "temp_uv_corr": round(temp_uv_corr, 3),
        "precip_humidity_corr": round(precip_hum_corr, 3),
        "mean_temp_c": round(mean_t, 2),
        "median_temp_c": round(med_t, 2),
        "mean_precip_mm": round(float(clean_df["precip_mm"].mean()), 3),
        "mean_humidity_pct": round(float(clean_df["humidity"].mean()), 2),
        "mean_wind_kph": round(float(clean_df["wind_kph"].mean()), 2),
        "observations": observations,
    }
