
import os
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================================
# NEURAVIA V2 - TRUE REPEATED PARTICIPANT-LEVEL VALIDATION
# ============================================================

DATA_PATH = "dataset/processed/neuravia_longitudinal_dataset_v2.csv"
OUTPUT_DIR = "models/v2_benchmark"

os.makedirs(OUTPUT_DIR, exist_ok=True)

N_REPEATS = 5
N_FOLDS = 5
TARGET = "TARGET_NP3TOT"

print("=" * 70)
print("NEURAVIA V2 - CORRECTED REPEATED GROUP VALIDATION")
print("=" * 70)

# 1. Load and prepare data
df = pd.read_csv(DATA_PATH)

df = df[df["INTERVAL_MONTHS"] == 12].copy()
df["PATNO"] = df["PATNO"].astype(str)

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

assert df[TARGET].notna().all()

# 2. Define feature sets
motor_features = [
    col for col in df.columns
    if col.startswith("BASELINE_NP3")
    and col != "BASELINE_NP3TOT"
]

feature_sets = {
    "Baseline Total Ridge": ["BASELINE_NP3TOT"],

    "Motor Items Ridge": motor_features,

    "Expanded Clinical Ridge": motor_features + [
        "NP1RTOT",
        "NP1PTOT",
        "NP2PTOT",
        "NP4TOT",
        "ESS_TOTAL"
    ]
}

print("\nDataset rows:", len(df))
print("Unique participants:", df["PATNO"].nunique())

# 3. Model pipeline
def create_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=10.0))
    ])

# 4. Create genuinely different participant partitions
participants = df["PATNO"].unique()

assert len(participants) >= N_FOLDS

all_results = []
all_assignments = []

for repeat in range(N_REPEATS):

    rng = np.random.default_rng(100 + repeat)

    shuffled_participants = rng.permutation(participants)

    participant_folds = np.array_split(
        shuffled_participants,
        N_FOLDS
    )

    print(f"\nREPEAT {repeat + 1}/{N_REPEATS}")

    repeat_predictions = {}

    for fold_number, test_participants in enumerate(
        participant_folds,
        start=1
    ):

        test_mask = df["PATNO"].isin(test_participants)

        train = df.loc[~test_mask].copy()
        test = df.loc[test_mask].copy()

        # Strict participant separation
        assert set(train["PATNO"]).isdisjoint(
            set(test["PATNO"])
        )

        assert set(test["PATNO"]) == set(test_participants)

        for participant in test_participants:
            all_assignments.append({
                "Repeat": repeat + 1,
                "Fold": fold_number,
                "PATNO": participant
            })

        for model_name, columns in feature_sets.items():

            model = create_model()

            model.fit(
                train[columns],
                train[TARGET]
            )

            predictions = model.predict(test[columns])

            errors = np.abs(
                test[TARGET].to_numpy() - predictions
            )

            participant_errors = pd.DataFrame({
                "PATNO": test["PATNO"].to_numpy(),
                "ERROR": errors
            }).groupby("PATNO")["ERROR"].mean()

            result = {
                "Repeat": repeat + 1,
                "Fold": fold_number,
                "Model": model_name,
                "Train_Participants": train["PATNO"].nunique(),
                "Test_Participants": test["PATNO"].nunique(),
                "Test_Rows": len(test),
                "MAE": mean_absolute_error(
                    test[TARGET],
                    predictions
                ),
                "Participant_Weighted_MAE": participant_errors.mean(),
                "RMSE": np.sqrt(
                    mean_squared_error(
                        test[TARGET],
                        predictions
                    )
                ),
                "R2": r2_score(
                    test[TARGET],
                    predictions
                )
            }

            all_results.append(result)

            repeat_predictions.setdefault(
                model_name, []
            ).append({
                "PATNO": test["PATNO"].to_numpy(),
                "ACTUAL": test[TARGET].to_numpy(),
                "PREDICTED": predictions
            })

        print(
            f"  Fold {fold_number}: "
            f"{len(train)} train rows, "
            f"{len(test)} test rows, "
            f"{len(test_participants)} test participants"
        )

    # Each participant must appear in exactly one test fold per repeat
    assigned = [
        p for fold in participant_folds for p in fold
    ]

    assert len(assigned) == len(participants)
    assert len(set(assigned)) == len(participants)

# 5. Save fold-level results
results = pd.DataFrame(all_results)

results_path = os.path.join(
    OUTPUT_DIR,
    "v2_corrected_repeated_cv_folds.csv"
)

results.to_csv(results_path, index=False)

# 6. Save participant fold assignments
assignments = pd.DataFrame(all_assignments)

assignments_path = os.path.join(
    OUTPUT_DIR,
    "v2_corrected_fold_assignments.csv"
)

assignments.to_csv(assignments_path, index=False)

# 7. Summary across folds
summary = results.groupby("Model").agg(
    MAE_mean=("MAE", "mean"),
    MAE_std=("MAE", "std"),
    Participant_MAE_mean=("Participant_Weighted_MAE", "mean"),
    Participant_MAE_std=("Participant_Weighted_MAE", "std"),
    RMSE_mean=("RMSE", "mean"),
    RMSE_std=("RMSE", "std"),
    R2_mean=("R2", "mean"),
    R2_std=("R2", "std")
).reset_index()

summary_path = os.path.join(
    OUTPUT_DIR,
    "v2_corrected_repeated_cv_summary.csv"
)

summary.to_csv(summary_path, index=False)

# 8. Final validation checks
print("\n" + "=" * 70)
print("VALIDATION SUMMARY")
print("=" * 70)

print(summary.to_string(index=False))

print("\nFold evaluations:", len(results))
print("Expected evaluations:", N_REPEATS * N_FOLDS * len(feature_sets))

for repeat in range(1, N_REPEATS + 1):
    count = assignments[
        assignments["Repeat"] == repeat
    ]["PATNO"].nunique()

    assert count == len(participants)

print("\nPARTICIPANT SPLIT AUDIT: PASS")
print("Every participant appears in exactly one test fold per repeat.")

print("\nSaved:")
print(results_path)
print(assignments_path)
print(summary_path)

print("\nCORRECTED VALIDATION COMPLETE")
