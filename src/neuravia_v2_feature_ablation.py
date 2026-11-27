
import os
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

DATA_PATH = "dataset/processed/neuravia_longitudinal_dataset_v2.csv"
OUTPUT_DIR = "models/v2_benchmark"

N_REPEATS = 5
N_FOLDS = 5
N_BOOTSTRAPS = 5000

TARGET = "TARGET_NP3TOT"
BASELINE = ["BASELINE_NP3TOT"]

NEW_FEATURES = [
    "NP1RTOT",
    "NP1PTOT",
    "NP2PTOT",
    "NP4TOT",
    "ESS_TOTAL"
]

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df = df[df["INTERVAL_MONTHS"] == 12].copy()
df["PATNO"] = df["PATNO"].astype(str)

assert df[TARGET].notna().all()

feature_sets = {
    "Baseline Total": BASELINE
}

for feature in NEW_FEATURES:
    feature_sets[f"Baseline + {feature}"] = BASELINE + [feature]

feature_sets["Baseline + All Clinical"] = BASELINE + NEW_FEATURES

participants = df["PATNO"].unique()

prediction_records = []

print("=" * 65)
print("NEURAVIA V2 - INDIVIDUAL FEATURE ABLATION")
print("=" * 65)

# 1. Repeated participant-level validation
for repeat in range(N_REPEATS):

    rng = np.random.default_rng(100 + repeat)
    shuffled = rng.permutation(participants)
    folds = np.array_split(shuffled, N_FOLDS)

    for fold_number, test_participants in enumerate(folds, 1):

        test_mask = df["PATNO"].isin(test_participants)

        train = df.loc[~test_mask]
        test = df.loc[test_mask]

        assert set(train["PATNO"]).isdisjoint(
            set(test["PATNO"])
        )

        for model_name, columns in feature_sets.items():

            model = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=10.0))
            ])

            model.fit(train[columns], train[TARGET])

            predictions = model.predict(test[columns])

            for patno, actual, predicted in zip(
                test["PATNO"],
                test[TARGET],
                predictions
            ):
                prediction_records.append({
                    "Repeat": repeat + 1,
                    "Fold": fold_number,
                    "PATNO": patno,
                    "Model": model_name,
                    "Actual": actual,
                    "Predicted": predicted
                })

    print(f"Completed repeat {repeat + 1}/{N_REPEATS}")

pred = pd.DataFrame(prediction_records)

# 2. Calculate average absolute error per participant
pred["Absolute_Error"] = np.abs(
    pred["Actual"] - pred["Predicted"]
)

participant_errors = (
    pred.groupby(["Model", "PATNO"])["Absolute_Error"]
    .mean()
    .unstack("Model")
)

baseline_error = participant_errors["Baseline Total"]

# 3. Participant-level paired bootstrap
rng = np.random.default_rng(2026)

comparison_results = []

for model_name in feature_sets:

    if model_name == "Baseline Total":
        continue

    differences = (
        participant_errors[model_name] - baseline_error
    ).dropna().to_numpy()

    bootstrap_means = np.empty(N_BOOTSTRAPS)

    for i in range(N_BOOTSTRAPS):

        sample = rng.choice(
            differences,
            size=len(differences),
            replace=True
        )

        bootstrap_means[i] = sample.mean()

    observed = differences.mean()

    lower, upper = np.percentile(
        bootstrap_means,
        [2.5, 97.5]
    )

    comparison_results.append({
        "Model": model_name,
        "Participant_MAE": participant_errors[model_name].mean(),
        "MAE_Difference": observed,
        "CI_Lower": lower,
        "CI_Upper": upper
    })

# 4. Display results
results = pd.DataFrame(comparison_results)

print("\nBASELINE PARTICIPANT MAE:")
print(f"{baseline_error.mean():.4f}")

print("\nFEATURE ABLATION RESULTS")
print(results.to_string(index=False))

# 5. Save outputs
pred.to_csv(
    f"{OUTPUT_DIR}/v2_feature_ablation_predictions.csv",
    index=False
)

participant_errors.to_csv(
    f"{OUTPUT_DIR}/v2_feature_ablation_participant_errors.csv"
)

results.to_csv(
    f"{OUTPUT_DIR}/v2_feature_ablation_results.csv",
    index=False
)

print("\nFEATURE ABLATION COMPLETE")
print("Results saved in:", OUTPUT_DIR)
