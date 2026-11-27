
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

DATA_PATH = "dataset/processed/neuravia_longitudinal_dataset_v2.csv"

N_REPEATS = 5
N_FOLDS = 5
N_BOOTSTRAPS = 5000

TARGET = "TARGET_NP3TOT"

df = pd.read_csv(DATA_PATH)
df = df[df["INTERVAL_MONTHS"] == 12].copy()
df["PATNO"] = df["PATNO"].astype(str)

motor_features = [
    c for c in df.columns
    if c.startswith("BASELINE_NP3")
    and c != "BASELINE_NP3TOT"
]

feature_sets = {
    "Baseline Total": ["BASELINE_NP3TOT"],
    "Motor Items": motor_features,
    "Expanded Clinical": motor_features + [
        "NP1RTOT",
        "NP1PTOT",
        "NP2PTOT",
        "NP4TOT",
        "ESS_TOTAL"
    ]
}

participants = df["PATNO"].unique()

# Store one out-of-fold prediction per participant and row,
# separately for each repeat.
prediction_records = []

for repeat in range(N_REPEATS):

    rng = np.random.default_rng(100 + repeat)
    shuffled = rng.permutation(participants)
    folds = np.array_split(shuffled, N_FOLDS)

    for fold_number, test_participants in enumerate(folds, 1):

        test_mask = df["PATNO"].isin(test_participants)

        train = df.loc[~test_mask]
        test = df.loc[test_mask]

        for model_name, features in feature_sets.items():

            model = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=10.0))
            ])

            model.fit(train[features], train[TARGET])
            predictions = model.predict(test[features])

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

pred = pd.DataFrame(prediction_records)

# Average each participant's absolute error across all
# their rows and all five repeats.
participant_errors = (
    pred.assign(
        Absolute_Error=lambda x: np.abs(
            x["Actual"] - x["Predicted"]
        )
    )
    .groupby(["Model", "PATNO"])["Absolute_Error"]
    .mean()
    .unstack("Model")
)

print("\nPARTICIPANT-LEVEL MAE")
print(participant_errors.mean().to_string())

# Paired participant bootstrap.
rng = np.random.default_rng(2026)

comparisons = [
    ("Expanded Clinical", "Baseline Total"),
    ("Motor Items", "Baseline Total")
]

print("\nPAIRED PARTICIPANT BOOTSTRAP")
print("Difference = comparison model MAE - baseline MAE")
print("Negative means comparison model is better.")

for comparison, baseline in comparisons:

    differences = (
        participant_errors[comparison]
        - participant_errors[baseline]
    ).dropna().to_numpy()

    n = len(differences)

    bootstrap_means = np.empty(N_BOOTSTRAPS)

    for i in range(N_BOOTSTRAPS):
        sample = rng.choice(
            differences,
            size=n,
            replace=True
        )
        bootstrap_means[i] = sample.mean()

    observed = differences.mean()

    lower, upper = np.percentile(
        bootstrap_means,
        [2.5, 97.5]
    )

    print(f"\n{comparison} vs {baseline}")
    print("Participants:", n)
    print(f"Mean MAE difference: {observed:.4f}")
    print(f"95% CI: [{lower:.4f}, {upper:.4f}]")

    if lower <= 0 <= upper:
        print("Interpretation: No clear difference established.")
    elif upper < 0:
        print("Interpretation: Comparison model performs better.")
    else:
        print("Interpretation: Baseline model performs better.")

print("\nBOOTSTRAP ANALYSIS COMPLETE")
