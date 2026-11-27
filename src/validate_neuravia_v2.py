
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = "dataset/processed/neuravia_longitudinal_dataset_v2.csv"
OUTPUT_DIR = "models/v2_benchmark"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 65)
print("NEURAVIA V2 - REPEATED GROUP CROSS-VALIDATION")
print("=" * 65)

df = pd.read_csv(DATA_PATH)

df = df[df["INTERVAL_MONTHS"] == 12].copy()
df["PATNO"] = df["PATNO"].astype(str)

target = "TARGET_NP3TOT"

features = {
    "Baseline Total Ridge": ["BASELINE_NP3TOT"],
    "Motor Items Ridge": [
        c for c in df.columns
        if c.startswith("BASELINE_NP3")
        and c != "BASELINE_NP3TOT"
    ],
    "Expanded Clinical Ridge": [
        c for c in df.columns
        if c.startswith("BASELINE_NP3")
        and c != "BASELINE_NP3TOT"
    ] + [
        "NP1RTOT",
        "NP1PTOT",
        "NP2PTOT",
        "NP4TOT",
        "ESS_TOTAL"
    ]
}

def create_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=10.0))
    ])

all_results = []

# Five repetitions with different deterministic participant orderings
for repeat in range(5):

    shuffled = df.sample(
        frac=1,
        random_state=100 + repeat
    ).reset_index(drop=True)

    splitter = GroupKFold(n_splits=5)

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(
            shuffled,
            groups=shuffled["PATNO"]
        ),
        start=1
    ):

        train = shuffled.iloc[train_idx]
        test = shuffled.iloc[test_idx]

        assert set(train["PATNO"]).isdisjoint(
            set(test["PATNO"])
        )

        y_train = train[target]
        y_test = test[target]

        for name, cols in features.items():

            model = create_model()

            model.fit(train[cols], y_train)

            predictions = model.predict(test[cols])

            all_results.append({
                "Repeat": repeat + 1,
                "Fold": fold,
                "Model": name,
                "MAE": mean_absolute_error(
                    y_test,
                    predictions
                ),
                "RMSE": np.sqrt(
                    mean_squared_error(
                        y_test,
                        predictions
                    )
                ),
                "R2": r2_score(
                    y_test,
                    predictions
                )
            })

results = pd.DataFrame(all_results)

summary = results.groupby("Model").agg(
    MAE_mean=("MAE", "mean"),
    MAE_std=("MAE", "std"),
    RMSE_mean=("RMSE", "mean"),
    RMSE_std=("RMSE", "std"),
    R2_mean=("R2", "mean"),
    R2_std=("R2", "std")
).reset_index()

print("\nCROSS-VALIDATION SUMMARY")
print(summary.to_string(index=False))

results.to_csv(
    f"{OUTPUT_DIR}/v2_repeated_cv_folds.csv",
    index=False
)

summary.to_csv(
    f"{OUTPUT_DIR}/v2_repeated_cv_summary.csv",
    index=False
)

print("\nSaved fold results and summary.")
print("REPEATED GROUP CV COMPLETE")
