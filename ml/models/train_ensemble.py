"""Build and evaluate an inverse-RMSPE weighted ensemble."""

from __future__ import annotations

import joblib

from ml.models.training_common import ARTIFACT_DIR


MODEL_NAMES = ("xgboost", "lightgbm", "catboost", "random_forest")


def main() -> None:
    validation_rmspe: dict[str, float] = {}
    for name in MODEL_NAMES:
        artifact = joblib.load(ARTIFACT_DIR / f"{name}.joblib")
        validation_rmspe[name] = artifact["validation_rmspe"]

    inverse_scores = {
        name: 1.0 / score
        for name, score in validation_rmspe.items()
    }
    denominator = sum(inverse_scores.values())
    weights = {name: score / denominator for name, score in inverse_scores.items()}

    artifact = {
        "model_names": list(MODEL_NAMES),
        "weights": weights,
        "validation_rmspe": validation_rmspe,
    }
    joblib.dump(artifact, ARTIFACT_DIR / "ensemble.joblib", compress=3)

    print("Ensemble weights:")
    for name, weight in weights.items():
        print(f"  {name}: {weight:.4f}")
    print(f"Saved to {ARTIFACT_DIR / 'ensemble.joblib'}")


if __name__ == "__main__":
    main()
