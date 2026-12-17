"""Time-series feature engineering, chronological CV, multi-model forecasting, ensembling, and empirical uncertainty."""

from __future__ import annotations

import logging
import warnings
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

from src.config import FIGURES_DIR, MODELS_DIR, PROCESSED_DIR, RANDOM_SEED, ensure_directories

logger = logging.getLogger(__name__)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, mathematically valid MAPE/sMAPE, R², and directional accuracy."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty arrays of equal length.")

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 and np.var(y_true) > 0 else 0.0

    # Use MAPE only when targets are strictly well away from zero; otherwise use bounded sMAPE
    if np.min(np.abs(y_true)) > 0.5:
        pct_metric = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)
        pct_label = "MAPE"
    else:
        denom = np.abs(y_true) + np.abs(y_pred)
        safe_denom = np.where(denom > 1e-6, denom, 1.0)
        pct_metric = float(np.mean(np.where(denom > 1e-6, 200.0 * np.abs(y_true - y_pred) / safe_denom, 0.0)))
        pct_label = "sMAPE"

    if len(y_true) > 1:
        true_diff = np.sign(np.diff(y_true))
        pred_diff = np.sign(y_pred[1:] - y_true[:-1])
        dir_acc = float(np.mean(true_diff == pred_diff) * 100.0)
    else:
        dir_acc = 0.0

    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "Pct_Error_%": round(pct_metric, 2),
        "Pct_Metric_Type": pct_label,
        "R2": round(r2, 4),
        "Directional_Acc_%": round(dir_acc, 2),
    }


def build_time_series_features(
    series_df: pd.DataFrame,
    target_col: str,
    exog_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Create strictly causal (past-only) lagged, rolling, momentum, and cyclical features.

    All rolling windows and differences operate exclusively on `series[target_col].shift(1)`
    so that row `t` only uses observations from `<= t-1`.
    """
    if "date" not in series_df.columns or target_col not in series_df.columns:
        raise ValueError(f"series_df must contain 'date' and '{target_col}'.")

    df = series_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    lags = [1, 2, 3, 7, 14]
    for lag in lags:
        df[f"{target_col}_lag{lag}"] = df[target_col].shift(lag)

    shifted = df[target_col].shift(1)
    df[f"{target_col}_roll3_mean"] = shifted.rolling(3).mean()
    df[f"{target_col}_roll7_mean"] = shifted.rolling(7).mean()
    df[f"{target_col}_roll7_std"] = shifted.rolling(7).std().fillna(0.0)
    df[f"{target_col}_roll14_mean"] = shifted.rolling(14).mean()
    df[f"{target_col}_roll14_std"] = shifted.rolling(14).std().fillna(0.0)
    df[f"{target_col}_ema7"] = shifted.ewm(span=7, adjust=False).mean()
    df[f"{target_col}_diff1"] = shifted.diff(1).fillna(0.0)
    df[f"{target_col}_momentum7"] = (df[f"{target_col}_lag1"] - df[f"{target_col}_lag7"]).fillna(0.0)

    if exog_cols:
        for col in exog_cols:
            if col in df.columns and col != target_col:
                df[f"{col}_lag1"] = df[col].shift(1)

    doy = df["date"].dt.day_of_year
    dow = df["date"].dt.day_of_week
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    feature_cols = [
        c
        for c in df.columns
        if c.startswith(f"{target_col}_lag")
        or c.startswith(f"{target_col}_roll")
        or c.startswith(f"{target_col}_ema")
        or c.startswith(f"{target_col}_diff")
        or c.startswith(f"{target_col}_momentum")
        or c.endswith("_lag1")
        or c in {"doy_sin", "doy_cos", "dow_sin", "dow_cos"}
    ]
    df = df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
    return df, feature_cols


def _fit_statistical_models(
    train_series: pd.Series,
    test_series: pd.Series,
) -> dict[str, np.ndarray]:
    """Fit 1-step-ahead causal statistical time-series forecasts (SARIMAX & Holt-Winters)."""
    preds: dict[str, np.ndarray] = {}
    train_vals = np.asarray(train_series.values, dtype=float)
    test_vals = np.asarray(test_series.values, dtype=float)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # 1. Holt-Winters Exponential Smoothing (refit on expanding history at each step)
        try:
            hw_preds = []
            history = list(train_vals)
            for val in test_vals:
                hw = ExponentialSmoothing(
                    history,
                    trend="add",
                    seasonal="add" if len(history) >= 14 else None,
                    seasonal_periods=7 if len(history) >= 14 else None,
                    initialization_method="estimated",
                ).fit(optimized=True)
                hw_preds.append(float(hw.forecast(1)[0]))
                history.append(float(val))
            preds["Holt-Winters ExpSmoothing"] = np.array(hw_preds)
        except Exception as exc:
            logger.warning("Holt-Winters failed (%s); falling back to persistence.", exc)
            preds["Holt-Winters ExpSmoothing"] = np.concatenate([[train_vals[-1]], test_vals[:-1]]) if len(test_vals) > 1 else np.array([train_vals[-1]])

        # 2. SARIMAX (parameters estimated strictly on train; state filtered sequentially on past test observations)
        try:
            sarimax_fit = SARIMAX(
                train_vals,
                order=(1, 1, 1),
                seasonal_order=(1, 0, 1, 7),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)
            full_series = np.concatenate([train_vals, test_vals])
            applied = sarimax_fit.apply(full_series)
            preds["SARIMAX (1,1,1)(1,0,1,7)"] = applied.fittedvalues[len(train_vals) :]
        except Exception as exc:
            logger.warning("SARIMAX failed (%s); falling back to persistence.", exc)
            preds["SARIMAX (1,1,1)(1,0,1,7)"] = np.concatenate([[train_vals[-1]], test_vals[:-1]]) if len(test_vals) > 1 else np.array([train_vals[-1]])

    return preds


def _build_ml_models(random_state: int = RANDOM_SEED) -> dict[str, Any]:
    """Return dictionary of reproducible ML regression models for time-series forecasting."""
    return {
        "Ridge Regression (Baseline)": make_pipeline(StandardScaler(), Ridge(alpha=5.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=random_state, n_jobs=1
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=180, learning_rate=0.05, max_depth=4, random_state=random_state
        ),
        "XGBoost": XGBRegressor(
            n_estimators=180,
            learning_rate=0.04,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            n_jobs=1,
            verbosity=0,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=180,
            learning_rate=0.04,
            max_depth=4,
            num_leaves=15,
            subsample=0.85,
            random_state=random_state,
            n_jobs=1,
            verbose=-1,
        ),
    }


def _compute_rolling_origin_cv(
    train_val_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    use_diff_target: bool,
    n_splits: int = 4,
) -> pd.DataFrame:
    """Run expanding-window TimeSeriesSplit CV strictly within the pre-test window."""
    if len(train_val_df) < 40:
        return pd.DataFrame(columns=["Model", "CV_Mean_RMSE", "CV_Std_RMSE"])

    tscv = TimeSeriesSplit(n_splits=min(n_splits, max(2, len(train_val_df) // 25)))
    X_all = train_val_df[feature_cols]
    y_all = train_val_df[target_col].values

    scores: dict[str, list[float]] = {name: [] for name in _build_ml_models()}
    scores["Naive Persistence (t-1)"] = []

    for tr_idx, va_idx in tscv.split(X_all):
        X_tr, y_tr = X_all.iloc[tr_idx], y_all[tr_idx]
        X_va, y_va = X_all.iloc[va_idx], y_all[va_idx]
        lag1_va = X_va[f"{target_col}_lag1"].values
        scores["Naive Persistence (t-1)"].append(float(root_mean_squared_error(y_va, lag1_va)))

        y_tr_fit = (y_tr - X_tr[f"{target_col}_lag1"].values) if use_diff_target else y_tr
        fold_models = _build_ml_models()
        for name, model in fold_models.items():
            if use_diff_target and "Ridge" not in name:
                model.fit(X_tr, y_tr_fit)
                pred = lag1_va + model.predict(X_va)
            else:
                model.fit(X_tr, y_tr)
                pred = model.predict(X_va)
            if "precip" in target_col:
                pred = np.maximum(pred, 0.0)
            scores[name].append(float(root_mean_squared_error(y_va, pred)))

    rows = [
        {"Model": name, "CV_Mean_RMSE": round(float(np.mean(vals)), 4), "CV_Std_RMSE": round(float(np.std(vals)), 4)}
        for name, vals in scores.items()
        if vals
    ]
    return pd.DataFrame(rows).sort_values("CV_Mean_RMSE").reset_index(drop=True)


def _step_feature_row(history_vals: list[float], f_date: pd.Timestamp, target_col: str) -> dict[str, float]:
    """Build causal feature vector for one recursive future step from historical + previously predicted values."""
    doy = f_date.day_of_year
    dow = f_date.day_of_week
    s = pd.Series(history_vals)
    ema7 = float(s.ewm(span=7, adjust=False).mean().iloc[-1])
    return {
        f"{target_col}_lag1": float(history_vals[-1]),
        f"{target_col}_lag2": float(history_vals[-2]),
        f"{target_col}_lag3": float(history_vals[-3]),
        f"{target_col}_lag7": float(history_vals[-7]),
        f"{target_col}_lag14": float(history_vals[-14]),
        f"{target_col}_roll3_mean": float(np.mean(history_vals[-3:])),
        f"{target_col}_roll7_mean": float(np.mean(history_vals[-7:])),
        f"{target_col}_roll7_std": float(np.std(history_vals[-7:], ddof=1)) if len(history_vals) >= 7 else 0.0,
        f"{target_col}_roll14_mean": float(np.mean(history_vals[-14:])),
        f"{target_col}_roll14_std": float(np.std(history_vals[-14:], ddof=1)) if len(history_vals) >= 14 else 0.0,
        f"{target_col}_ema7": ema7,
        f"{target_col}_diff1": float(history_vals[-1] - history_vals[-2]),
        f"{target_col}_momentum7": float(history_vals[-1] - history_vals[-7]),
        "doy_sin": float(np.sin(2 * np.pi * doy / 365.25)),
        "doy_cos": float(np.cos(2 * np.pi * doy / 365.25)),
        "dow_sin": float(np.sin(2 * np.pi * dow / 7.0)),
        "dow_cos": float(np.cos(2 * np.pi * dow / 7.0)),
    }


def _recursive_ml_predict(
    history_vals: list[float],
    start_date: pd.Timestamp,
    horizon_days: int,
    target_col: str,
    pure_cols: list[str],
    models: dict[str, Any],
    weights: dict[str, float],
    use_diff_target: bool,
) -> np.ndarray:
    """Generate sequential multi-step recursive predictions updating lags and rolling windows chronologically."""
    buf = list(history_vals)
    preds = []
    for step in range(1, horizon_days + 1):
        f_date = start_date + pd.Timedelta(days=step)
        row_feat = _step_feature_row(buf, f_date, target_col)
        X_step = pd.DataFrame([row_feat])[pure_cols]
        step_pred = 0.0
        for name, w in weights.items():
            raw_p = float(models[name].predict(X_step)[0])
            p_val = (buf[-1] + raw_p) if (use_diff_target and "Ridge" not in name) else raw_p
            step_pred += w * p_val
        if "precip" in target_col:
            step_pred = max(step_pred, 0.0)
        buf.append(step_pred)
        preds.append(step_pred)
    return np.array(preds, dtype=float)


def _calibrate_conformal_horizon_bands(
    series_df: pd.DataFrame,
    target_col: str,
    horizon_days: int,
    ml_weights: dict[str, float],
    use_diff_target: bool,
    test_ratio: float,
    nominal_coverage: float = 0.80,
) -> tuple[np.ndarray, float, int]:
    """
    Estimate horizon-dependent empirical prediction bands using rolling-origin residuals
    within the pre-test window (no test leakage).

    Returns:
      - half_widths: monotonic empirical |residual| quantile per horizon step 1..horizon_days
      - val_empirical_coverage: actual coverage measured across pre-test rolling origins
      - n_origins: number of rolling origins evaluated
    """
    ordered = series_df.sort_values("date").reset_index(drop=True)
    pure_df, pure_cols = build_time_series_features(ordered, target_col, exog_cols=None)
    pretest_len = max(int(len(pure_df) * (1.0 - test_ratio)), 30)
    pretest_pure = pure_df.iloc[:pretest_len].reset_index(drop=True)

    # Fit recursive models strictly on the first 65% of pretest window, then evaluate multi-step residuals on remaining pretest
    cal_split = max(int(len(pretest_pure) * 0.65), 25)
    if len(pretest_pure) - cal_split < horizon_days + 3:
        # Fallback if series is too short (e.g., short city series)
        fallback_std = float(pretest_pure[target_col].diff().dropna().std()) if len(pretest_pure) > 5 else 1.0
        half_widths = np.array([1.28 * fallback_std * np.sqrt(h) for h in range(1, horizon_days + 1)])
        return half_widths, float("nan"), 0

    X_cal_tr, y_cal_tr = pretest_pure[pure_cols].iloc[:cal_split], pretest_pure[target_col].values[:cal_split]
    cal_models = _build_ml_models()
    y_cal_fit = (y_cal_tr - X_cal_tr[f"{target_col}_lag1"].values) if use_diff_target else y_cal_tr
    for name, model in cal_models.items():
        model.fit(X_cal_tr, y_cal_fit if (use_diff_target and "Ridge" not in name) else y_cal_tr)

    # Map pure_df row back into ordered raw series index
    last_train_date = pretest_pure["date"].iloc[cal_split - 1]
    ordered_cal_start = int(ordered.index[ordered["date"] == last_train_date][0])
    ordered_pretest_end = int(ordered.index[ordered["date"] == pretest_pure["date"].iloc[-1]][0])

    abs_errors_by_h: dict[int, list[float]] = {h: [] for h in range(1, horizon_days + 1)}
    all_origins = list(range(ordered_cal_start, ordered_pretest_end - horizon_days + 1))
    if len(all_origins) > 20:
        idx_sample = np.linspace(0, len(all_origins) - 1, 20, dtype=int)
        all_origins = [all_origins[i] for i in idx_sample]

    for origin_idx in all_origins:
        hist_vals = ordered[target_col].iloc[: origin_idx + 1].tolist()
        origin_date = pd.to_datetime(ordered["date"].iloc[origin_idx])
        preds = _recursive_ml_predict(
            history_vals=hist_vals,
            start_date=origin_date,
            horizon_days=horizon_days,
            target_col=target_col,
            pure_cols=pure_cols,
            models=cal_models,
            weights=ml_weights,
            use_diff_target=use_diff_target,
        )
        actuals = ordered[target_col].iloc[origin_idx + 1 : origin_idx + 1 + horizon_days].values
        for h_idx, (pred_val, act_val) in enumerate(zip(preds, actuals), start=1):
            abs_errors_by_h[h_idx].append(abs(float(act_val) - float(pred_val)))

    n_origins = len(abs_errors_by_h[1])
    if n_origins < 3:
        fallback_std = float(pretest_pure[target_col].diff().dropna().std())
        return np.array([1.28 * fallback_std * np.sqrt(h) for h in range(1, horizon_days + 1)]), float("nan"), n_origins

    # Finite-sample conformal quantile per horizon h, enforced monotonically non-decreasing across horizon
    raw_q = []
    for h in range(1, horizon_days + 1):
        errs = np.sort(abs_errors_by_h[h])
        q_level = min(1.0, ((n_origins + 1) * nominal_coverage) / n_origins)
        raw_q.append(float(np.quantile(errs, q_level)))
    half_widths = np.maximum.accumulate(np.array(raw_q))

    # Measure in-calibration empirical coverage across all (origin, horizon) pairs
    covered = 0
    total = 0
    for h in range(1, horizon_days + 1):
        for err in abs_errors_by_h[h]:
            covered += int(err <= half_widths[h - 1])
            total += 1
    emp_cov = round(float(covered / total * 100.0), 1) if total > 0 else float("nan")
    return half_widths, emp_cov, n_origins


def forecast_target(
    series_df: pd.DataFrame,
    target_col: str,
    target_label: str,
    exog_cols: list[str] | None = None,
    test_ratio: float = 0.2,
    horizon_days: int = 14,
    save_model_artifact: bool = False,
) -> dict[str, Any]:
    """Train, validate via rolling CV, evaluate on chronological holdout test, ensemble, and forecast future."""
    if len(series_df) < 45:
        raise ValueError(f"Insufficient time-series length ({len(series_df)} rows); need at least 45 days.")

    df_feat, feature_cols = build_time_series_features(series_df, target_col, exog_cols=exog_cols)
    split_idx = max(int(len(df_feat) * (1.0 - test_ratio)), 30)
    if split_idx >= len(df_feat):
        raise ValueError("Test split is empty; increase series length or adjust test_ratio.")

    train_val_df = df_feat.iloc[:split_idx].copy()
    test_df = df_feat.iloc[split_idx:].copy()

    X_train_val, y_train_val = train_val_df[feature_cols], train_val_df[target_col].values
    X_test, y_test = test_df[feature_cols], test_df[target_col].values

    # Strict 3-way chronological split: Train (first 75% of pre-test) -> Validation (last 25% of pre-test) -> Test
    val_split = max(int(len(train_val_df) * 0.75), 20)
    X_tr, y_tr = X_train_val.iloc[:val_split], y_train_val[:val_split]
    X_val, y_val = X_train_val.iloc[val_split:], y_train_val[val_split:]

    use_diff_target = "temperature" in target_col
    cv_summary = _compute_rolling_origin_cv(train_val_df, feature_cols, target_col, use_diff_target=use_diff_target)

    ml_models = _build_ml_models()
    val_preds: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}

    # Meaningful Baseline Comparisons
    lag1_val = X_val[f"{target_col}_lag1"].values
    lag1_test = test_df[f"{target_col}_lag1"].values
    test_preds["Naive Persistence (t-1)"] = lag1_test
    test_preds["Moving Average (7-Day)"] = test_df[f"{target_col}_roll7_mean"].values
    val_preds["Naive Persistence (t-1)"] = lag1_val
    val_preds["Moving Average (7-Day)"] = X_val[f"{target_col}_roll7_mean"].values

    y_tr_fit = (y_tr - X_tr[f"{target_col}_lag1"].values) if use_diff_target else y_tr
    y_train_val_fit = (y_train_val - X_train_val[f"{target_col}_lag1"].values) if use_diff_target else y_train_val

    for name, model in ml_models.items():
        if use_diff_target and "Ridge" not in name:
            model.fit(X_tr, y_tr_fit)
            val_preds[name] = lag1_val + model.predict(X_val)

            model.fit(X_train_val, y_train_val_fit)
            test_preds[name] = lag1_test + model.predict(X_test)
        else:
            model.fit(X_tr, y_tr)
            val_preds[name] = model.predict(X_val)

            model.fit(X_train_val, y_train_val)
            test_preds[name] = model.predict(X_test)

    # Statistical models on validation and test slices
    stat_val_preds = _fit_statistical_models(train_val_df[target_col].iloc[:val_split], train_val_df[target_col].iloc[val_split:])
    val_preds.update(stat_val_preds)

    stat_test_preds = _fit_statistical_models(train_val_df[target_col], test_df[target_col])
    test_preds.update(stat_test_preds)

    if "precip" in target_col:
        for k in test_preds:
            test_preds[k] = np.maximum(test_preds[k], 0.0)
        for k in val_preds:
            val_preds[k] = np.maximum(val_preds[k], 0.0)

    # --- Ensemble Optimization Strictly on Validation Split (never on Test!) ---
    candidate_names = [n for n in val_preds if n not in {"Naive Persistence (t-1)", "Moving Average (7-Day)"}]
    val_rmses = {name: float(root_mean_squared_error(y_val, val_preds[name])) for name in candidate_names}
    sorted_val = sorted(val_rmses.items(), key=lambda x: x[1])[:3]
    inv_sq = {name: 1.0 / max(rmse**2, 1e-8) for name, rmse in sorted_val}
    total_w = sum(inv_sq.values())
    weights = {name: w / total_w for name, w in inv_sq.items()}

    weighted_val = sum(weights[name] * val_preds[name] for name in weights)
    weighted_test = sum(weights[name] * test_preds[name] for name in weights)
    test_preds["Ensemble (Hybrid Top-3)"] = weighted_test

    # Stacking Ridge trained on validation predictions
    stack_cols = sorted(candidate_names)
    V_val = np.column_stack([val_preds[c] for c in stack_cols])
    V_test = np.column_stack([test_preds[c] for c in stack_cols])
    meta = Ridge(alpha=20.0, random_state=RANDOM_SEED)
    meta.fit(V_val, y_val)
    stack_test = meta.predict(V_test)
    if "precip" in target_col:
        stack_test = np.maximum(stack_test, 0.0)
    test_preds["Ensemble (Stacking Ridge)"] = stack_test

    # Compile evaluation leaderboard
    rows = []
    for model_name, pred in test_preds.items():
        m = compute_metrics(y_test, pred)
        m["Model"] = model_name
        m["Target"] = target_label
        m["Val_RMSE"] = round(val_rmses.get(model_name, float(root_mean_squared_error(y_val, weighted_val)) if "Hybrid" in model_name else np.nan), 4)
        rows.append(m)

    metrics_df = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    if not cv_summary.empty:
        metrics_df = metrics_df.merge(cv_summary, on="Model", how="left")
    else:
        metrics_df["CV_Mean_RMSE"] = np.nan
        metrics_df["CV_Std_RMSE"] = np.nan

    metrics_df = metrics_df[
        ["Target", "Model", "MAE", "RMSE", "Val_RMSE", "CV_Mean_RMSE", "CV_Std_RMSE", "Pct_Error_%", "Pct_Metric_Type", "R2", "Directional_Acc_%"]
    ]

    best_single_df = metrics_df[~metrics_df["Model"].str.startswith("Ensemble")]
    best_single_rmse = float(best_single_df["RMSE"].min())
    best_ensemble_df = metrics_df[metrics_df["Model"].str.startswith("Ensemble")]
    best_ensemble_rmse = float(best_ensemble_df["RMSE"].min())
    ensemble_beat_best_single = bool(best_ensemble_rmse < best_single_rmse)

    # --- Recursive Multi-Step Future Forecast ---
    pure_df, pure_cols = build_time_series_features(series_df, target_col, exog_cols=None)
    X_full, y_full = pure_df[pure_cols], pure_df[target_col].values

    full_models = _build_ml_models()
    y_full_fit = (y_full - X_full[f"{target_col}_lag1"].values) if use_diff_target else y_full
    for name, m in full_models.items():
        m.fit(X_full, y_full_fit if (use_diff_target and "Ridge" not in name) else y_full)

    # Use validation-selected ML weights for recursive multi-step projection
    ml_val_rmses = {name: val_rmses[name] for name in ml_models}
    top_ml = sorted(ml_val_rmses.items(), key=lambda x: x[1])[:3]
    ml_inv_sq = {name: 1.0 / max(rmse**2, 1e-8) for name, rmse in top_ml}
    ml_total_w = sum(ml_inv_sq.values())
    ml_weights = {name: w / ml_total_w for name, w in ml_inv_sq.items()}

    # Empirical horizon-dependent prediction bands calibrated on pre-test rolling origins
    half_widths, val_emp_coverage, n_cal_origins = _calibrate_conformal_horizon_bands(
        series_df=series_df,
        target_col=target_col,
        horizon_days=horizon_days,
        ml_weights=ml_weights,
        use_diff_target=use_diff_target,
        test_ratio=test_ratio,
        nominal_coverage=0.80,
    )

    ordered_hist = series_df.sort_values("date")
    history_vals = ordered_hist[target_col].tolist()
    last_date = pd.to_datetime(ordered_hist["date"].max())
    future_preds = _recursive_ml_predict(
        history_vals=history_vals,
        start_date=last_date,
        horizon_days=horizon_days,
        target_col=target_col,
        pure_cols=pure_cols,
        models=full_models,
        weights=ml_weights,
        use_diff_target=use_diff_target,
    )

    future_rows = []
    for step in range(1, horizon_days + 1):
        f_date = last_date + pd.Timedelta(days=step)
        pred_val = float(future_preds[step - 1])
        margin = float(half_widths[step - 1])
        lower_band = max(0.0, pred_val - margin) if "precip" in target_col else pred_val - margin
        upper_band = pred_val + margin
        future_rows.append(
            {
                "date": f_date,
                "target": target_label,
                "horizon_step": step,
                "forecast": round(pred_val, 3),
                "band_lower_80": round(lower_band, 3),
                "band_upper_80": round(upper_band, 3),
                "half_width": round(margin, 3),
            }
        )

    future_df = pd.DataFrame(future_rows)
    test_results_df = pd.DataFrame({"date": test_df["date"].values, "Actual": y_test})
    for name, pred in test_preds.items():
        test_results_df[name] = np.round(pred, 4)

    # Identify best ML model on validation for interpretability & artifact saving
    best_ml_name = sorted(ml_val_rmses.items(), key=lambda x: x[1])[0][0]
    best_ml_model_test = _build_ml_models()[best_ml_name]
    best_ml_model_test.fit(X_train_val, y_train_val_fit if (use_diff_target and "Ridge" not in best_ml_name) else y_train_val)

    if save_model_artifact:
        ensure_directories()
        slug = "temperature" if "temperature" in target_col else "precipitation"
        joblib.dump(
            {
                "target_col": target_col,
                "best_ml_name": best_ml_name,
                "model": best_ml_model_test,
                "feature_cols": feature_cols,
                "ml_weights": ml_weights,
                "ensemble_weights": weights,
            },
            MODELS_DIR / f"{slug}_forecaster.joblib",
        )

    return {
        "metrics_df": metrics_df,
        "test_results_df": test_results_df,
        "train_df": train_val_df[["date", target_col]],
        "future_df": future_df,
        "ensemble_weights": {k: round(v, 3) for k, v in weights.items()},
        "ml_weights": {k: round(v, 3) for k, v in ml_weights.items()},
        "ensemble_beat_best_single": ensemble_beat_best_single,
        "best_single_model": str(best_single_df.iloc[0]["Model"]),
        "best_single_rmse": best_single_rmse,
        "best_ensemble_rmse": best_ensemble_rmse,
        "uncertainty_meta": {
            "method": "Empirical rolling-origin conformal residual bands (nominal 80%)",
            "calibration_origins": n_cal_origins,
            "calibration_empirical_coverage_%": val_emp_coverage,
        },
        "interpretability_bundle": {
            "best_ml_name": best_ml_name,
            "model": best_ml_model_test,
            "X_train_val": X_train_val,
            "y_train_val": y_train_val,
            "X_test": X_test,
            "y_test": y_test,
            "feature_cols": feature_cols,
            "use_diff_target": use_diff_target,
        },
    }


def run_forecasting_pipeline(daily_df: pd.DataFrame, save_outputs: bool = True) -> dict[str, Any]:
    """Run full basic + advanced forecasting comparison for Temperature and Precipitation."""
    ensure_directories()

    temp_res = forecast_target(
        series_df=daily_df,
        target_col="temperature_celsius",
        target_label="Global Mean Temperature (°C)",
        exog_cols=["humidity", "pressure_mb", "cloud", "wind_kph"],
        test_ratio=0.20,
        horizon_days=14,
        save_model_artifact=save_outputs,
    )
    precip_res = forecast_target(
        series_df=daily_df,
        target_col="precip_mm",
        target_label="Global Mean Precipitation (mm)",
        exog_cols=["humidity", "pressure_mb", "cloud", "temperature_celsius"],
        test_ratio=0.20,
        horizon_days=14,
        save_model_artifact=save_outputs,
    )

    combined_metrics = pd.concat([temp_res["metrics_df"], precip_res["metrics_df"]], ignore_index=True)
    combined_future = pd.concat([temp_res["future_df"], precip_res["future_df"]], ignore_index=True)

    if save_outputs:
        combined_metrics.to_csv(PROCESSED_DIR / "model_comparison.csv", index=False)
        combined_future.to_csv(PROCESSED_DIR / "future_forecast.csv", index=False)

    # --- Figure: Forecast Comparison & 14-Day Horizon with Empirical Residual Bands ---
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 9.2))

    for ax, res, col, title, ylabel, loc in [
        (
            axes[0],
            temp_res,
            "temperature_celsius",
            "Global Mean Temperature Forecasting: Multi-Model & 14-Day Empirical Band Projection",
            "Temperature (°C)",
            "lower left",
        ),
        (
            axes[1],
            precip_res,
            "precip_mm",
            "Global Mean Precipitation Forecasting: Multi-Model & 14-Day Empirical Band Projection",
            "Precipitation (mm)",
            "upper left",
        ),
    ]:
        tr = res["train_df"].tail(60)
        te = res["test_results_df"]
        fu = res["future_df"]
        best_model = str(res["metrics_df"].iloc[0]["Model"])
        ax.plot(tr["date"], tr[col], color="#6c757d", alpha=0.65, label="Recent Pre-Test History")
        ax.plot(te["date"], te["Actual"], color="#1d3557", linewidth=2.2, label="Actual (Holdout Test)")
        ax.plot(te["date"], te["Ridge Regression (Baseline)"], color="#457b9d", linestyle="--", linewidth=1.3, label="Ridge Baseline")
        ax.plot(te["date"], te[best_model], color="#e63946", linewidth=2.0, label=f"Best Test Model ({best_model})")
        ax.plot(fu["date"], fu["forecast"], color="#f77f00", marker="o", markersize=4, linewidth=2.0, label="14-Day Recursive ML Forecast")
        ax.fill_between(
            fu["date"],
            fu["band_lower_80"],
            fu["band_upper_80"],
            color="#f77f00",
            alpha=0.18,
            label="Empirical 80% Conformal Residual Band",
        )
        ax.set_title(title, fontsize=12.5, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.legend(loc=loc, ncol=3, fontsize=8.5)

    axes[1].set_xlabel("Date (last_updated)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "forecasting_models_and_future.png", dpi=150)
    plt.close(fig)

    # --- Figure: Model RMSE Leaderboard Comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    for idx, (label, sub_df) in enumerate(
        [
            ("Global Mean Temperature (°C)", temp_res["metrics_df"]),
            ("Global Mean Precipitation (mm)", precip_res["metrics_df"]),
        ]
    ):
        ordered = sub_df.sort_values("RMSE", ascending=True)
        colors = ["#e63946" if "Ensemble" in m else ("#6c757d" if ("Baseline" in m or "Naive" in m or "Moving" in m) else "#457b9d") for m in ordered["Model"]]
        axes[idx].barh(ordered["Model"], ordered["RMSE"], color=colors)
        axes[idx].invert_yaxis()
        axes[idx].set_title(f"Test RMSE Comparison — {label}", fontsize=11.5, fontweight="bold")
        axes[idx].set_xlabel("Holdout Test RMSE (Lower is Better)")
        for bar_i, val in enumerate(ordered["RMSE"]):
            axes[idx].text(val, bar_i, f" {val:.4f}", va="center", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "model_rmse_comparison.png", dpi=150)
    plt.close(fig)

    return {
        "temperature": temp_res,
        "precipitation": precip_res,
        "combined_metrics": combined_metrics,
        "combined_future": combined_future,
    }
