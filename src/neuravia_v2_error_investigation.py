from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]

PREDICTIONS_FILE = (
    BASE_DIR / "models/v2_benchmark/v2_temporal_predictions.csv"
)

OUTPUT_DIR = BASE_DIR / "models/v2_benchmark"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(PREDICTIONS_FILE)

# Focus on the 2019 temporal test cohort
df = df[df["CUTOFF_YEAR"].astype(str) == "2019"].copy()

# Retrieve NP2PTOT from the original V2 dataset
V2_FILE = (
    BASE_DIR / "dataset/processed/neuravia_longitudinal_dataset_v2.csv"
)

v2 = pd.read_csv(V2_FILE)

v2["PATNO"] = v2["PATNO"].astype(str)
df["PATNO"] = df["PATNO"].astype(str)

v2["BASELINE_MONTH"] = pd.to_datetime(v2["BASELINE_MONTH"])
df["BASELINE_MONTH"] = pd.to_datetime(df["BASELINE_MONTH"])

df = df.merge(
    v2[["PATNO", "BASELINE_MONTH", "NP2PTOT"]],
    on=["PATNO", "BASELINE_MONTH"],
    how="left",
    validate="one_to_one"
)
print(
    "NP2PTOT missing values:",
    df["NP2PTOT"].isna().sum()
)

print(
    "NP2PTOT available values:",
    df["NP2PTOT"].notna().sum()
)

# Identify the NP2PTOT model prediction
prediction_col = "PRED_BASELINE_+_NP2PTOT_RIDGE"

required = [
    "PATNO",
    "BASELINE_MONTH",
    "BASELINE_NP3TOT",
    "TARGET_NP3TOT",
    "NP2PTOT",
    prediction_col,
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

# Calculate changes and errors
df["ACTUAL_SCORE_CHANGE"] = (
    df["TARGET_NP3TOT"] - df["BASELINE_NP3TOT"]
)

df["PREDICTED_SCORE_CHANGE"] = (
    df[prediction_col] - df["BASELINE_NP3TOT"]
)

df["PREDICTION_ERROR"] = (
    df[prediction_col] - df["TARGET_NP3TOT"]
)

df["ABS_ERROR"] = df["PREDICTION_ERROR"].abs()

# Categorize actual score changes
df["CHANGE_GROUP"] = pd.cut(
    df["ACTUAL_SCORE_CHANGE"],
    bins=[-np.inf, -10, -5, 5, 10, np.inf],
    labels=[
        "Large decrease",
        "Moderate decrease",
        "Relatively stable",
        "Moderate increase",
        "Large increase",
    ],
)

# Categorize baseline severity
df["BASELINE_GROUP"] = pd.cut(
    df["BASELINE_NP3TOT"],
    bins=[-np.inf, 20, 40, 60, 80, np.inf],
    labels=["0-20", "21-40", "41-60", "61-80", "81+"],
)

print("=" * 65)
print("NEURAVIA V2 - LARGEST ERROR INVESTIGATION")
print("=" * 65)

print("\n1. SCORE CHANGE DISTRIBUTION")
print(df["CHANGE_GROUP"].value_counts(sort=False).to_string())

print("\n2. ERROR BY ACTUAL SCORE CHANGE")
change_analysis = (
    df.groupby("CHANGE_GROUP", observed=False)
    .agg(
        Records=("ABS_ERROR", "size"),
        Mean_Actual_Change=("ACTUAL_SCORE_CHANGE", "mean"),
        Mean_Predicted_Change=("PREDICTED_SCORE_CHANGE", "mean"),
        MAE=("ABS_ERROR", "mean"),
    )
    .reset_index()
)

print(change_analysis.to_string(index=False))

print("\n3. ERROR BY BASELINE SEVERITY")
baseline_analysis = (
    df.groupby("BASELINE_GROUP", observed=False)
    .agg(
        Records=("ABS_ERROR", "size"),
        Mean_Actual=("TARGET_NP3TOT", "mean"),
        Mean_Predicted=(prediction_col, "mean"),
        MAE=("ABS_ERROR", "mean"),
    )
    .reset_index()
)

print(baseline_analysis.to_string(index=False))

print("\n4. NP2PTOT RELATIONSHIP")
print(
    df.groupby("CHANGE_GROUP", observed=False)["NP2PTOT"]
    .agg(["count", "mean", "median"])
    .to_string()
)

print("\n5. LARGEST 15 PREDICTION ERRORS")

largest_errors = df.nlargest(15, "ABS_ERROR")[
    [
        "BASELINE_MONTH",
        "BASELINE_NP3TOT",
        "NP2PTOT",
        "TARGET_NP3TOT",
        prediction_col,
        "ACTUAL_SCORE_CHANGE",
        "PREDICTED_SCORE_CHANGE",
        "PREDICTION_ERROR",
        "ABS_ERROR",
        "CHANGE_GROUP",
    ]
]

print(largest_errors.to_string(index=False))

# Save investigation outputs
change_analysis.to_csv(
    OUTPUT_DIR / "v2_error_by_score_change.csv",
    index=False,
)

baseline_analysis.to_csv(
    OUTPUT_DIR / "v2_error_by_baseline_severity.csv",
    index=False,
)

largest_errors.to_csv(
    OUTPUT_DIR / "v2_error_investigation_top15.csv",
    index=False,
)

print("\n" + "=" * 65)
print("INVESTIGATION COMPLETE")
print("Results saved in:", OUTPUT_DIR)
print("=" * 65)
