
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error

OUTPUT = Path("models/v2_benchmark")
INPUT = OUTPUT / "v2_temporal_predictions.csv"

df = pd.read_csv(INPUT)

# Use the primary 2019 temporal split.
df = df[df["CUTOFF_YEAR"].astype(str) == "2019"].copy()

models = {
    "Baseline Ridge": "PRED_BASELINE_TOTAL_RIDGE",
    "NP2PTOT Ridge": "PRED_BASELINE_+_NP2PTOT_RIDGE",
    "Persistence": "PRED_PERSISTENCE",
}

print("=" * 65)
print("NEURAVIA V2 - PREDICTION ERROR ANALYSIS")
print("=" * 65)

print("\nTEST RECORDS:", len(df))
print("TEST PARTICIPANTS:", df["PATNO"].nunique())

# ------------------------------------------------------------
# 1. ERROR METRICS
# ------------------------------------------------------------

summary = []

for name, column in models.items():
    actual = df["TARGET_NP3TOT"]
    predicted = df[column]

    errors = predicted - actual

    summary.append({
        "Model": name,
        "MAE": mean_absolute_error(actual, predicted),
        "Bias": errors.mean(),
        "Median_Error": errors.median(),
        "Underprediction_Rate": (errors < 0).mean() * 100,
        "Overprediction_Rate": (errors > 0).mean() * 100,
    })

summary_df = pd.DataFrame(summary)

print("\nOVERALL ERROR METRICS")
print(summary_df.round(4).to_string(index=False))

# ------------------------------------------------------------
# 2. ERROR BY ACTUAL SEVERITY
# ------------------------------------------------------------

df["SEVERITY_GROUP"] = pd.cut(
    df["TARGET_NP3TOT"],
    bins=[-1, 20, 40, 60, 80, 100],
    labels=[
        "0-20",
        "21-40",
        "41-60",
        "61-80",
        "81-100",
    ],
)

severity_results = []

for group, subset in df.groupby(
    "SEVERITY_GROUP",
    observed=True
):
    if len(subset) == 0:
        continue

    for name, column in models.items():
        severity_results.append({
            "Severity_Group": str(group),
            "Model": name,
            "Records": len(subset),
            "Participants": subset["PATNO"].nunique(),
            "MAE": mean_absolute_error(
                subset["TARGET_NP3TOT"],
                subset[column],
            ),
        })

severity_df = pd.DataFrame(severity_results)

print("\nERROR BY ACTUAL SEVERITY")
print(severity_df.round(4).to_string(index=False))

# ------------------------------------------------------------
# 3. ERROR BY PREDICTED SEVERITY
# ------------------------------------------------------------

prediction_results = []

for name, column in models.items():

    temp = df.copy()

    temp["PREDICTION_GROUP"] = pd.cut(
        temp[column],
        bins=[-1, 20, 40, 60, 80, 101],
        labels=[
            "0-20",
            "21-40",
            "41-60",
            "61-80",
            "81-100",
        ],
    )

    for group, subset in temp.groupby(
        "PREDICTION_GROUP",
        observed=True
    ):
        if len(subset) == 0:
            continue

        prediction_results.append({
            "Model": name,
            "Prediction_Group": str(group),
            "Records": len(subset),
            "Participants": subset["PATNO"].nunique(),
            "Mean_Actual": subset["TARGET_NP3TOT"].mean(),
            "Mean_Predicted": subset[column].mean(),
            "MAE": mean_absolute_error(
                subset["TARGET_NP3TOT"],
                subset[column],
            ),
        })

prediction_df = pd.DataFrame(prediction_results)

print("\nERROR BY PREDICTED SEVERITY")
print(prediction_df.round(4).to_string(index=False))

# ------------------------------------------------------------
# 4. LARGE PREDICTION ERRORS
# ------------------------------------------------------------

df["ABS_ERROR_NP2PTOT"] = np.abs(
    df["TARGET_NP3TOT"] -
    df["PRED_BASELINE_+_NP2PTOT_RIDGE"]
)

print("\nLARGEST 15 NP2PTOT MODEL ERRORS")

large_errors = df.sort_values(
    "ABS_ERROR_NP2PTOT",
    ascending=False
)[
    [
        "PATNO",
        "BASELINE_MONTH",
        "BASELINE_NP3TOT",
        "TARGET_NP3TOT",
        "PRED_BASELINE_+_NP2PTOT_RIDGE",
        "ABS_ERROR_NP2PTOT",
    ]
].head(15)

print(large_errors.round(3).to_string(index=False))

# ------------------------------------------------------------
# 5. SAVE RESULTS
# ------------------------------------------------------------

summary_df.to_csv(
    OUTPUT / "v2_error_summary.csv",
    index=False,
)

severity_df.to_csv(
    OUTPUT / "v2_error_by_actual_severity.csv",
    index=False,
)

prediction_df.to_csv(
    OUTPUT / "v2_error_by_predicted_severity.csv",
    index=False,
)

large_errors.to_csv(
    OUTPUT / "v2_largest_prediction_errors.csv",
    index=False,
)

print("\nERROR ANALYSIS COMPLETE")
print("Results saved in:", OUTPUT)
