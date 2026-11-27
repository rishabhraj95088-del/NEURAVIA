
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, RepeatedKFold
from sklearn.metrics import mean_absolute_error


DATA_PATH = Path("dataset/processed/neuravia_clinical_dataset.csv")

OUTPUT_PATH = Path("evaluation/feature_ablation.csv")

TARGET = "TARGET_NP3TOT"

FEATURE_SETS = {
    "BASELINE_ONLY": [
        "BASELINE_NP3TOT"
    ],

    "BASELINE_AGE": [
        "BASELINE_NP3TOT",
        "AGE_YEARS"
    ],

    "BASELINE_AGE_SEX": [
        "BASELINE_NP3TOT",
        "AGE_YEARS",
        "SEX"
    ],

    "ALL_FEATURES": [
        "BASELINE_NP3TOT",
        "AGE_YEARS",
        "SEX",
        "NP1RTOT"
    ]
}


def build_model():

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("regressor", Ridge(alpha=1.0))
    ])


# Load dataset
df = pd.read_csv(DATA_PATH)

y = df[TARGET]

# Same original training split
train_idx, test_idx = train_test_split(
    np.arange(len(df)),
    test_size=0.20,
    random_state=42
)

train_df = df.iloc[train_idx].reset_index(drop=True)

print("=" * 65)
print("NEURAVIA - FEATURE ABLATION STUDY")
print("=" * 65)

print("Training participants:", len(train_df))
print("Held-out participants:", len(test_idx))

cv = RepeatedKFold(
    n_splits=5,
    n_repeats=10,
    random_state=42
)

results = []

for name, features in FEATURE_SETS.items():

    print(f"\nEvaluating: {name}")

    X = train_df[features]
    target = train_df[TARGET]

    fold_scores = []

    for fold, (tr_idx, val_idx) in enumerate(
        cv.split(X),
        start=1
    ):

        X_train = X.iloc[tr_idx]
        X_val = X.iloc[val_idx]

        y_train = target.iloc[tr_idx]
        y_val = target.iloc[val_idx]

        model = build_model()

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        mae = mean_absolute_error(
            y_val,
            predictions
        )

        fold_scores.append(mae)

    results.append({
        "FEATURE_SET": name,
        "FEATURES": ", ".join(features),
        "MEAN_MAE": np.mean(fold_scores),
        "STD_MAE": np.std(fold_scores),
        "MEDIAN_MAE": np.median(fold_scores)
    })

    print("Mean MAE:", round(np.mean(fold_scores), 3))
    print("Std MAE:", round(np.std(fold_scores), 3))


# Save results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values("MEAN_MAE")

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n" + "=" * 65)
print("FEATURE IMPORTANCE COMPARISON")
print("=" * 65)

print(
    results_df[
        ["FEATURE_SET", "MEAN_MAE", "STD_MAE"]
    ].to_string(index=False)
)

print("\nSaved:", OUTPUT_PATH)
print("FEATURE ABLATION COMPLETE")
