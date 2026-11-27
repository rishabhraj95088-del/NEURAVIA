
from pathlib import Path
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# NEURAVIA - FINAL MODEL TRAINING
# ============================================================

DATA_PATH = Path(
    "dataset/processed/neuravia_longitudinal_dataset_v2.csv"
)

OUTPUT_DIR = Path("models/final")

FEATURES = [
    "BASELINE_NP3TOT",
    "NP2PTOT",
]

TARGET = "TARGET_NP3TOT"
GROUP = "PATNO"
RIDGE_ALPHA = 10


def main():

    print("=" * 65)
    print("NEURAVIA - FINAL MODEL TRAINING")
    print("=" * 65)

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # LOAD AND FILTER DATA
    # --------------------------------------------------------

    df = pd.read_csv(DATA_PATH)

    required = (
        FEATURES
        + [TARGET, GROUP, "INTERVAL_MONTHS"]
    )

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    df = df[df["INTERVAL_MONTHS"] == 12].copy()

    df[GROUP] = df[GROUP].astype(str)

    df = df.replace([np.inf, -np.inf], np.nan)

    df = df.dropna(
        subset=[GROUP, TARGET, "BASELINE_NP3TOT"]
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError("No eligible training records found.")

    if df[FEATURES].notna().sum().eq(0).any():
        raise ValueError("At least one feature has no valid values.")

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    print(f"\nTraining records: {len(df)}")
    print(f"Unique participants: {df[GROUP].nunique()}")
    print(f"Features: {FEATURES}")
    print(f"Target: {TARGET}")

    print("\nMissing feature values:")
    print(X.isna().sum().to_string())

    # --------------------------------------------------------
    # BUILD FINAL PIPELINE
    # --------------------------------------------------------

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=RIDGE_ALPHA)),
    ])

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    print("\nTraining final Ridge model...")

    model.fit(X, y)

    print("Training completed.")

    # --------------------------------------------------------
    # TRAINING FIT METRICS
    # These are descriptive, NOT validation metrics.
    # --------------------------------------------------------

    predictions = model.predict(X)

    training_metrics = {
        "metric_type": "in_sample_training_fit_not_validation",
        "records": int(len(df)),
        "participants": int(df[GROUP].nunique()),
        "mae": float(mean_absolute_error(y, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y, predictions))),
        "r2": float(r2_score(y, predictions)),
        "warning": (
            "These metrics are calculated on training data and "
            "must not be presented as independent model performance."
        ),
    }

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    model_path = OUTPUT_DIR / "neuravia_final_model.joblib"

    joblib.dump(model, model_path)

    # --------------------------------------------------------
    # SAVE METADATA
    # --------------------------------------------------------

    metadata = {
        "project": "NEURAVIA",
        "model_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": "Ridge Regression",
        "ridge_alpha": RIDGE_ALPHA,
        "features": FEATURES,
        "target": TARGET,
        "prediction_horizon": "approximately 12 months",
        "dataset": str(DATA_PATH),
        "training_records": int(len(df)),
        "training_participants": int(df[GROUP].nunique()),
        "interval_months": 12,
        "preprocessing": [
            "Median imputation",
            "StandardScaler",
        ],
        "validation_reference": {
            "method": "5-fold nested participant-level cross-validation",
            "selected_feature_set": "Baseline + NP2PTOT",
            "selected_in_all_outer_folds": 5,
            "outer_folds": 5,
            "participant_mae": 7.343667,
            "pooled_mae": 7.305881,
            "pooled_rmse": 9.527638,
            "pooled_r2": 0.581413,
            "note": (
                "Historical validation results, not a new evaluation "
                "of the final refitted artifact."
            ),
        },
        "limitations": [
            "Research prototype; not a diagnostic tool.",
            "Predictions concern MDS-UPDRS Part III score only.",
            "Performance may vary between individuals.",
            "Historical validation does not establish clinical utility.",
        ],
    }

    with open(
        OUTPUT_DIR / "model_metadata.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metadata, f, indent=4)

    with open(
        OUTPUT_DIR / "training_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(training_metrics, f, indent=4)

    # --------------------------------------------------------
    # VERIFY SAVED MODEL
    # --------------------------------------------------------

    loaded_model = joblib.load(model_path)

    test_input = X.iloc[[0]]
    test_prediction = loaded_model.predict(test_input)

    if not np.isfinite(test_prediction).all():
        raise RuntimeError("Saved model returned invalid predictions.")

    print("\n" + "=" * 65)
    print("FINAL MODEL SAVED SUCCESSFULLY")
    print("=" * 65)

    print(f"\nModel: {model_path}")
    print(f"Metadata: {OUTPUT_DIR / 'model_metadata.json'}")
    print(f"Training metrics: {OUTPUT_DIR / 'training_metrics.json'}")

    print("\nVerification prediction:")
    print(f"Baseline NP3TOT: {test_input.iloc[0, 0]}")
    print(f"Baseline NP2PTOT: {test_input.iloc[0, 1]}")
    print(f"Predicted future NP3TOT: {test_prediction[0]:.2f}")

    print("\nTraining-fit metrics (NOT validation metrics):")
    print(json.dumps(training_metrics, indent=4))


if __name__ == "__main__":
    main()
