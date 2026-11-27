from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge


DATA_PATH = Path("dataset/processed/neuravia_clinical_dataset.csv")
MODEL_PATH = Path("models/neuravia_ridge_baseline.joblib")
METADATA_PATH = Path("models/neuravia_ridge_baseline_metadata.json")

FEATURES = ["BASELINE_NP3TOT"]
TARGET = "TARGET_NP3TOT"


def main():
    print("=" * 60)
    print("NEURAVIA - FINAL RIDGE MODEL BUILD")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH)

    required = ["PATNO", *FEATURES, TARGET]
    missing_columns = [
        column for column in required
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if df["PATNO"].duplicated().any():
        raise ValueError("Duplicate participants detected.")

    if df[required].isnull().any().any():
        raise ValueError("Missing values in required model data.")

    if not df[TARGET].between(0, 132).all():
        raise ValueError("Target scores outside valid range.")

    X = df[FEATURES]
    y = df[TARGET]

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ])

    model.fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    metadata = {
        "model_name": "Ridge Baseline Regression",
        "dataset": "PPMI",
        "training_participants": len(df),
        "features": FEATURES,
        "target": TARGET,
        "validation_method": "Repeated 5-fold CV, 10 repeats",
        "validation_mae": 7.468,
        "role": "Secondary research model",
        "primary_benchmark": "Persistence",
        "clinical_status": "Not clinically validated"
    }

    with open(METADATA_PATH, "w") as file:
        json.dump(metadata, file, indent=4)

    print("\nModel saved:", MODEL_PATH)
    print("Metadata saved:", METADATA_PATH)
    print("Training participants:", len(df))
    print("Features:", FEATURES)
    print("\nDEPLOYMENT MODEL CREATED SUCCESSFULLY")


if __name__ == "__main__":
    main()
