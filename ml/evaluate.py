"""Shared time-based splitting and regression metrics for model evaluation."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


def time_based_split(
    data: pd.DataFrame,
    date_column: str = "Date",
    validation_weeks: int = 6,
    test_weeks: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data by date into training, validation, and final test periods."""
    if validation_weeks <= 0 or test_weeks <= 0:
        raise ValueError("validation_weeks and test_weeks must be greater than zero")
    if date_column not in data.columns:
        raise KeyError(f"Missing date column: {date_column}")

    dates = pd.to_datetime(data[date_column], errors="raise")
    if dates.empty or dates.isna().any():
        raise ValueError("Date column must contain non-missing dates")
    latest_date = dates.max()
    test_start = latest_date - pd.Timedelta(weeks=test_weeks)
    validation_start = latest_date - pd.Timedelta(
        weeks=validation_weeks + test_weeks
    )
    train = data.loc[dates <= validation_start].copy()
    validation = data.loc[
        (dates > validation_start) & (dates <= test_start)
    ].copy()
    test = data.loc[dates > test_start].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError(
            "Time-based split must produce non-empty train, validation, and test sets"
        )
    return train, validation, test


def chronological_date_folds(
    dates: pd.Series,
    n_splits: int = 3,
    validation_weeks: int = 6,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield expanding folds with consecutive, whole-date validation periods."""
    if n_splits <= 0 or validation_weeks <= 0:
        raise ValueError("n_splits and validation_weeks must be greater than zero")

    date_values = pd.to_datetime(dates, errors="raise")
    if date_values.empty or date_values.isna().any():
        raise ValueError("dates must contain non-missing values")
    date_values = date_values.dt.normalize().reset_index(drop=True)

    period = pd.Timedelta(weeks=validation_weeks)
    day = pd.Timedelta(days=1)
    final_date = date_values.max()
    for fold_number in range(n_splits):
        validation_end = final_date - period * (n_splits - fold_number - 1)
        validation_start = validation_end - period + day
        train_mask = date_values < validation_start
        validation_mask = date_values.between(validation_start, validation_end)
        if not train_mask.any() or not validation_mask.any():
            raise ValueError(
                "Dates must provide training rows before each validation period "
                "and rows within every validation period"
            )
        yield (
            np.flatnonzero(train_mask.to_numpy()),
            np.flatnonzero(validation_mask.to_numpy()),
        )


def regression_metrics(
    actual: pd.Series | np.ndarray,
    predicted: pd.Series | np.ndarray,
) -> dict[str, float]:
    """Return MAE, RMSE, MAPE, RMSPE, and R²."""
    y_true = np.asarray(actual, dtype=float)
    y_pred = np.asarray(predicted, dtype=float)

    if y_true.shape != y_pred.shape:
        raise ValueError("actual and predicted must have the same shape")
    if y_true.ndim != 1:
        raise ValueError("actual and predicted must be one-dimensional")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("actual and predicted must contain only finite values")

    errors = y_pred - y_true
    nonzero = y_true != 0
    if not nonzero.any():
        raise ValueError("MAPE and RMSPE require at least one non-zero actual value")

    percentage_errors = errors[nonzero] / y_true[nonzero]
    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors**2))),
        "MAPE": float(np.mean(np.abs(percentage_errors)) * 100),
        "RMSPE": float(np.sqrt(np.mean(percentage_errors**2)) * 100),
        "R2": float(r2_score(y_true, y_pred)),
    }


def evaluate_model(
    model: Any,
    features: pd.DataFrame,
    actual: pd.Series | np.ndarray,
    predict: Callable[[Any, pd.DataFrame], np.ndarray] | None = None,
) -> dict[str, float]:
    """Predict with a fitted model and score it using the shared metrics."""
    predictor = predict or (lambda fitted_model, values: fitted_model.predict(values))
    predicted = predictor(model, features)
    return regression_metrics(actual, predicted)
