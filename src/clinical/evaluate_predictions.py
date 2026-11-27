
from pathlib import Path
import pandas as pd

predictions = pd.read_csv(
    "evaluation/test_predictions.csv"
)

dataset = pd.read_csv(
    "dataset/processed/neuravia_clinical_dataset.csv"
)

# Join predictions with original baseline features
df = predictions.merge(
    dataset[
        [
            "PATNO",
            "BASELINE_NP3TOT",
            "AGE_YEARS",
            "SEX",
            "NP1RTOT"
        ]
    ],
    on="PATNO",
    how="left",
    validate="one_to_one"
)

df["ERROR"] = (
    df["PREDICTED_SCORE"] - df["ACTUAL_SCORE"]
)

df["ABSOLUTE_ERROR"] = df["ERROR"].abs()

print("=" * 75)
print("NEURAVIA - DETAILED ERROR INVESTIGATION")
print("=" * 75)

print("\n1. WORST 10 PREDICTIONS")

worst = df.nlargest(10, "ABSOLUTE_ERROR")

columns = [
    "PATNO",
    "FOLLOWUP_MONTH",
    "BASELINE_NP3TOT",
    "AGE_YEARS",
    "SEX",
    "NP1RTOT",
    "ACTUAL_SCORE",
    "PREDICTED_SCORE",
    "ERROR",
    "BASELINE_SCORE"
]

print(
    worst[columns].round(2).to_string(index=False)
)

print("\n2. LARGEST UNDERPREDICTION")

worst_under = df.loc[df["ERROR"].idxmin()]

print(worst_under[columns].round(2).to_string())

print("\n3. BASELINE VS FUTURE SCORE")

print(
    df[
        [
            "BASELINE_NP3TOT",
            "ACTUAL_SCORE",
            "PREDICTED_SCORE"
        ]
    ].describe().round(2).to_string()
)

print("\n4. BASELINE SCORE CHANGE")

df["SCORE_CHANGE"] = (
    df["ACTUAL_SCORE"] - df["BASELINE_NP3TOT"]
)

print(
    df[
        [
            "BASELINE_NP3TOT",
            "ACTUAL_SCORE",
            "SCORE_CHANGE"
        ]
    ].describe().round(2).to_string()
)

print("\nINVESTIGATION COMPLETE")
