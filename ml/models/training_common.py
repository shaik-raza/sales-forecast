"""Shared data preparation and tuning helpers for model training scripts."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import optuna
import pandas as pd

from ml.evaluate import (
    chronological_date_folds,
    regression_metrics,
    time_based_split,
)
from ml.features import FEATURE_COLUMNS, build_features

DATA_PATH = Path("Data/processed/train_merged_clean.csv")
ARTIFACT_DIR = Path("ml/artifacts")
TARGET = "Sales"
RANDOM_STATE = 42
N_TRIALS = int(os.getenv("OPTUNA_TRIALS", "30"))


@dataclass
class DataSplits:
    train_features: pd.DataFrame
    validation_features: pd.DataFrame
    test_features: pd.DataFrame
    train_target: pd.Series
    validation_target: pd.Series
    test_target: pd.Series
    train_dates: pd.Series


def load_split() -> DataSplits:
    """Build shared chronological train, validation, and test data."""
    data = pd.read_csv(DATA_PATH)
    engineered = build_features(data)
    partitions = time_based_split(engineered)

    prepared: list[tuple[pd.DataFrame, pd.Series, pd.Series]] = []
    for partition in partitions:
        features = partition[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
        valid_rows = features.notna().all(axis=1)
        prepared.append(
            (
                features.loc[valid_rows].reset_index(drop=True),
                partition.loc[valid_rows, TARGET].reset_index(drop=True),
                pd.to_datetime(partition.loc[valid_rows, "Date"]).reset_index(drop=True),
            )
        )

    train, validation, test = prepared
    return DataSplits(
        train_features=train[0],
        validation_features=validation[0],
        test_features=test[0],
        train_target=train[1],
        validation_target=validation[1],
        test_target=test[1],
        train_dates=train[2],
    )


def tune_model(
    make_model: Callable[[dict[str, Any]], Any],
    search_space: Callable[[optuna.Trial], dict[str, Any]],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    train_dates: pd.Series,
) -> dict[str, Any]:
    """Tune a model on chronological folds and return its best parameters."""
    folds = list(chronological_date_folds(train_dates))

    def objective(trial: optuna.Trial) -> float:
        parameters = search_space(trial)
        fold_scores: list[float] = []
        for fold_train, fold_validation in folds:
            model = make_model(parameters)
            model.fit(x_train.iloc[fold_train], y_train.iloc[fold_train])
            predictions = model.predict(x_train.iloc[fold_validation])
            fold_scores.append(
                regression_metrics(y_train.iloc[fold_validation], predictions)["RMSPE"]
            )
        return float(np.mean(fold_scores))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    return study.best_params


def train_and_save(
    name: str,
    make_model: Callable[[dict[str, Any]], Any],
    search_space: Callable[[optuna.Trial], dict[str, Any]],
) -> None:
    """Tune, fit, evaluate, and persist one model."""
    splits = load_split()
    best_parameters = tune_model(
        make_model,
        search_space,
        splits.train_features,
        splits.train_target,
        splits.train_dates,
    )
    model = make_model(best_parameters)
    model.fit(splits.train_features, splits.train_target)
    validation_rmspe = regression_metrics(
        splits.validation_target,
        model.predict(splits.validation_features),
    )["RMSPE"]
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "features": FEATURE_COLUMNS,
            "validation_rmspe": validation_rmspe,
            "parameters": best_parameters,
        },
        ARTIFACT_DIR / f"{name}.joblib",
        compress=3,
    )
    print(f"{name} validation RMSPE for ensemble weighting: {validation_rmspe:.4f}%")
    print(f"Saved to {ARTIFACT_DIR / f'{name}.joblib'}")
