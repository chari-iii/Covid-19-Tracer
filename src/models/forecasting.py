"""Time-series COVID-19 case forecasting using Linear Regression, Random Forest, and LSTM."""

from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.config import (
    FORECAST_HORIZON,
    FORECAST_WINDOW,
    OUTPUT_MODELS_DIR,
    RANDOM_SEED,
    ensure_directories,
)
from src.models.lstm_numpy import NumpyLSTM

logger = logging.getLogger(__name__)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and R2 score."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    denom = np.maximum(np.abs(y_true), 1.0)
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape_pct": round(mape, 2),
        "r2": round(r2, 4),
    }


def _seasonal_features(dates: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """Return weekly sine/cosine periodicity encodings for a series of dates."""
    day_of_week = pd.to_datetime(dates).dt.day_of_week.to_numpy(dtype=float)
    angle = 2.0 * np.pi * day_of_week / 7.0
    return np.sin(angle), np.cos(angle)


def prepare_series_dataframe(
    clean_ts: pd.DataFrame, country: str = "Global"
) -> pd.DataFrame:
    """Aggregate Global daily series or filter a single country from cleaned data."""
    if country.lower() == "global":
        series_df = (
            clean_ts.groupby("date", as_index=False)[
                ["confirmed", "deaths", "recovered", "active", "new_cases", "new_deaths"]
            ]
            .sum()
            .sort_values("date")
            .reset_index(drop=True)
        )
    else:
        series_df = (
            clean_ts[clean_ts["country"] == country]
            .sort_values("date")
            .reset_index(drop=True)
        )
        if series_df.empty:
            raise ValueError(f"Country '{country}' not found in cleaned time-series data.")

    series_df["cases_7d_ma"] = (
        series_df["new_cases"].rolling(window=7, min_periods=1).mean()
    )
    return series_df


def _build_windows(
    values: np.ndarray,
    sin_yr: np.ndarray,
    cos_yr: np.ndarray,
    window: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct tabular lag+seasonal features and sequence inputs for LSTM."""
    X_tab_list, X_seq_list, y_list = [], [], []
    for i in range(window, len(values)):
        lag_vals = values[i - window : i]
        tab_row = np.concatenate([lag_vals, [sin_yr[i], cos_yr[i]]])
        seq_block = np.column_stack(
            [lag_vals, sin_yr[i - window : i], cos_yr[i - window : i]]
        )
        X_tab_list.append(tab_row)
        X_seq_list.append(seq_block)
        y_list.append(values[i])

    return (
        np.asarray(X_tab_list, dtype=float),
        np.asarray(X_seq_list, dtype=float),
        np.asarray(y_list, dtype=float),
    )


def train_and_evaluate_forecasters(
    clean_ts: pd.DataFrame,
    country: str = "Global",
    window: int = FORECAST_WINDOW,
    horizon: int = FORECAST_HORIZON,
    save_models: bool = True,
) -> Dict[str, Any]:
    """Train Linear Regression, Random Forest, and LSTM forecasters and generate forecasts."""
    ensure_directories()
    series_df = prepare_series_dataframe(clean_ts, country=country)
    dates = pd.to_datetime(series_df["date"])
    target_series = series_df["new_cases"].to_numpy(dtype=float)

    sin_yr, cos_yr = _seasonal_features(dates)
    X_tab, X_seq, y = _build_windows(target_series, sin_yr, cos_yr, window=window)
    window_dates = dates.iloc[window:].reset_index(drop=True)

    # Chronological 80/20 split
    split_idx = int(len(y) * 0.80)
    X_tab_train, X_tab_test = X_tab[:split_idx], X_tab[split_idx:]
    X_seq_train, X_seq_test = X_seq[:split_idx], X_seq[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    test_dates = window_dates.iloc[split_idx:].dt.strftime("%Y-%m-%d").tolist()

    # 1. Linear Regression
    lr_scaler = StandardScaler()
    X_lr_train = lr_scaler.fit_transform(X_tab_train)
    X_lr_test = lr_scaler.transform(X_tab_test)
    lr_model = LinearRegression()
    lr_model.fit(X_lr_train, y_train)
    lr_pred_test = np.maximum(0.0, lr_model.predict(X_lr_test))

    # 2. Random Forest Regressor
    rf_model = RandomForestRegressor(
        n_estimators=160,
        max_depth=12,
        min_samples_leaf=3,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf_model.fit(X_tab_train, y_train)
    rf_pred_test = np.maximum(0.0, rf_model.predict(X_tab_test))

    # 3. Pure-NumPy LSTM Regressor
    y_scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    y_scaler.fit(y_train.reshape(-1, 1))

    def _scale_seq(seq: np.ndarray) -> np.ndarray:
        scaled = seq.copy()
        scaled[:, :, 0] = y_scaler.transform(seq[:, :, 0].reshape(-1, 1)).reshape(
            seq.shape[0], seq.shape[1]
        )
        return scaled

    X_seq_train_scaled = _scale_seq(X_seq_train)
    X_seq_test_scaled = _scale_seq(X_seq_test)
    y_train_scaled = y_scaler.transform(y_train.reshape(-1, 1)).ravel()

    val_split = max(1, int(len(X_seq_train_scaled) * 0.85))
    lstm_model = NumpyLSTM(
        input_dim=3,
        hidden_dim=32,
        task="regression",
        lr=0.01,
        seed=RANDOM_SEED,
    )
    lstm_history = lstm_model.fit(
        X_seq_train_scaled[:val_split],
        y_train_scaled[:val_split],
        epochs=140,
        batch_size=32,
        X_val=X_seq_train_scaled[val_split:],
        y_val=y_train_scaled[val_split:],
    )
    lstm_pred_scaled = lstm_model.predict(X_seq_test_scaled)
    lstm_pred_test = np.maximum(
        0.0, y_scaler.inverse_transform(lstm_pred_scaled.reshape(-1, 1)).ravel()
    )

    metrics = {
        "Linear Regression": _regression_metrics(y_test, lr_pred_test),
        "Random Forest": _regression_metrics(y_test, rf_pred_test),
        "LSTM": _regression_metrics(y_test, lstm_pred_test),
    }

    # Recursive multi-step future forecast beyond the last observed date
    last_date = dates.iloc[-1]
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    future_sin, future_cos = _seasonal_features(pd.Series(future_dates))

    lr_buffer = list(target_series[-window:])
    rf_buffer = list(target_series[-window:])
    lstm_buffer = list(target_series[-window:])
    lstm_sin_buf = list(sin_yr[-window:])
    lstm_cos_buf = list(cos_yr[-window:])

    lr_future, rf_future, lstm_future = [], [], []
    for step in range(horizon):
        s_f, c_f = float(future_sin[step]), float(future_cos[step])

        lr_feat = np.concatenate([np.array(lr_buffer[-window:]), [s_f, c_f]]).reshape(1, -1)
        lr_next = max(0.0, float(lr_model.predict(lr_scaler.transform(lr_feat))[0]))
        lr_future.append(round(lr_next, 1))
        lr_buffer.append(lr_next)

        rf_feat = np.concatenate([np.array(rf_buffer[-window:]), [s_f, c_f]]).reshape(1, -1)
        rf_next = max(0.0, float(rf_model.predict(rf_feat)[0]))
        rf_future.append(round(rf_next, 1))
        rf_buffer.append(rf_next)

        seq_raw = np.column_stack(
            [
                np.array(lstm_buffer[-window:]),
                np.array(lstm_sin_buf[-window:]),
                np.array(lstm_cos_buf[-window:]),
            ]
        ).reshape(1, window, 3)
        seq_scaled = _scale_seq(seq_raw)
        lstm_next_scaled = lstm_model.predict(seq_scaled)[0]
        lstm_next = max(
            0.0, float(y_scaler.inverse_transform([[lstm_next_scaled]])[0, 0])
        )
        lstm_future.append(round(lstm_next, 1))
        lstm_buffer.append(lstm_next)
        lstm_sin_buf.append(s_f)
        lstm_cos_buf.append(c_f)

    if save_models:
        joblib.dump(
            {"model": lr_model, "scaler": lr_scaler},
            OUTPUT_MODELS_DIR / "forecaster_linear_regression.joblib",
        )
        joblib.dump(rf_model, OUTPUT_MODELS_DIR / "forecaster_random_forest.joblib")
        joblib.dump(y_scaler, OUTPUT_MODELS_DIR / "forecaster_lstm_scaler.joblib")
        lstm_model.save(OUTPUT_MODELS_DIR / "forecaster_lstm.npz")
        logger.info("Saved forecasting models to %s", OUTPUT_MODELS_DIR)

    return {
        "country": country,
        "metrics": metrics,
        "test_dates": test_dates,
        "y_test": y_test.round(1).tolist(),
        "test_predictions": {
            "Linear Regression": lr_pred_test.round(1).tolist(),
            "Random Forest": rf_pred_test.round(1).tolist(),
            "LSTM": lstm_pred_test.round(1).tolist(),
        },
        "future_dates": future_dates.strftime("%Y-%m-%d").tolist(),
        "future_forecast": {
            "Linear Regression": lr_future,
            "Random Forest": rf_future,
            "LSTM": lstm_future,
        },
        "lstm_history": lstm_history,
        "recent_history_dates": series_df["date"].iloc[-60:].tolist(),
        "recent_history_cases": series_df["new_cases"].iloc[-60:].round(1).tolist(),
    }
