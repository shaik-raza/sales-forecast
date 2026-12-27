"""Save and display final test metrics for every model."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.evaluate import regression_metrics
from ml.evaluate import time_based_split
from ml.features import FEATURE_COLUMNS, build_features
from ml.models.train_ensemble import MODEL_NAMES
from ml.models.training_common import ARTIFACT_DIR, DATA_PATH, load_split


def baseline_predictions(
    train_rows: pd.DataFrame,
    test_rows: pd.DataFrame,
) -> np.ndarray:
    """Predict training means by (Store, DayOfWeek, Promo), with Store fallback."""
    required = {"Store", "DayOfWeek", "Promo", "Sales"}
    missing = required.difference(train_rows.columns)
    if missing:
        raise KeyError(f"Missing baseline columns: {sorted(missing)}")
    missing_test = {"Store", "DayOfWeek", "Promo"}.difference(test_rows.columns)
    if missing_test:
        raise KeyError(f"Missing baseline test columns: {sorted(missing_test)}")

    keys = ["Store", "DayOfWeek", "Promo"]
    combination_means = train_rows.groupby(keys, sort=False)["Sales"].mean()
    store_means = train_rows.groupby("Store", sort=False)["Sales"].mean()
    global_mean = float(train_rows["Sales"].mean())

    predictions = []
    for row in test_rows[keys].itertuples(index=False, name=None):
        if row in combination_means.index:
            predictions.append(float(combination_means.loc[row]))
        else:
            store = row[0]
            predictions.append(
                float(store_means.loc[store]) if store in store_means.index else global_mean
            )
    return np.asarray(predictions, dtype=float)


def baseline_test_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build training and test rows using the shared chronological split."""
    data = pd.read_csv(DATA_PATH)
    engineered = build_features(data)
    train_rows, _, test_rows = time_based_split(engineered)
    features = test_rows[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    valid_rows = features.notna().all(axis=1)
    return train_rows, test_rows.loc[valid_rows].reset_index(drop=True)


def main() -> None:
    splits = load_split()
    predictions: dict[str, object] = {}
    results: dict[str, dict[str, float | bool]] = {}
    train_rows, test_rows = baseline_test_rows()
    baseline_prediction = baseline_predictions(train_rows, test_rows)
    if len(baseline_prediction) != len(splits.test_target):
        raise ValueError("Baseline and model test rows do not match")
    results["baseline"] = regression_metrics(splits.test_target, baseline_prediction)

    for name in MODEL_NAMES:
        artifact = joblib.load(ARTIFACT_DIR / f"{name}.joblib")
        predictions[name] = artifact["model"].predict(splits.test_features)
        results[name] = regression_metrics(splits.test_target, predictions[name])

    ensemble = joblib.load(ARTIFACT_DIR / "ensemble.joblib")
    weights = ensemble["weights"]
    ensemble_prediction = sum(weights[name] * predictions[name] for name in MODEL_NAMES)
    ensemble_test_metrics = regression_metrics(splits.test_target, ensemble_prediction)
    beats_every_single_model = all(
        ensemble_test_metrics["RMSPE"] < results[name]["RMSPE"]
        for name in MODEL_NAMES
    )
    results["ensemble"] = {
        **ensemble_test_metrics,
        "beats_every_single_model": beats_every_single_model,
    }

    ordered = dict(sorted(results.items(), key=lambda item: item[1]["RMSPE"]))
    output_path = ARTIFACT_DIR / "model_metrics.json"
    output_path.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")

    print(f"{'Model':<16} {'MAE':>12} {'RMSE':>12} {'MAPE':>10} {'RMSPE':>10} {'R2':>10}")
    print("-" * 76)
    for name, metrics in ordered.items():
        print(
            f"{name:<16} {metrics['MAE']:>12.2f} {metrics['RMSE']:>12.2f} "
            f"{metrics['MAPE']:>9.2f}% {metrics['RMSPE']:>9.2f}% {metrics['R2']:>10.4f}"
        )
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
