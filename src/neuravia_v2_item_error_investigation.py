
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]

PREDICTIONS_FILE = (
    BASE_DIR / "models/v2_benchmark/v2_temporal_predictions.csv"
)

V2_FILE = (
    BASE_DIR / "dataset/processed/neuravia_longitudinal_dataset_v2.csv"
)

OUTPUT_DIR = BASE_DIR / "models/v2_benchmark"

pred = pd.read_csv(PREDICTIONS_FILE)
v2 = pd.read_csv(V2_FILE)

pred = pred[pred["CUTOFF_YEAR"].astype(str) == "2019"].copy()

pred["PATNO"] = pred["PATNO"].astype(str)
v2["PATNO"] = v2["PATNO"].astype(str)

pred["BASELINE_MONTH"] = pd.to_datetime(pred["BASELINE_MONTH"])
v2["BASELINE_MONTH"] = pd.to_datetime(v2["BASELINE_MONTH"])

df = pred.merge(
    v2,
    on=["PATNO", "BASELINE_MONTH"],
    how="left",
    validate="one_to_one",
    suffixes=("", "_V2")
)

if df["BASELINE_NP3TOT_V2"].isna().any():
    raise ValueError("Baseline records could not be matched.")

item_columns = [
    col for col in df.columns
    if col.startswith("BASELINE_NP3")
    and col not in [
        "BASELINE_NP3TOT",
        "BASELINE_NP3TOT_V2"
    ]
]

print("=" * 65)
print("NEURAVIA V2 - MOTOR ITEM ERROR INVESTIGATION")
print("=" * 65)

print("\n1. MOTOR ITEM COLUMNS")
print("Number of identified motor items:", len(item_columns))
print(item_columns)

if len(item_columns) != 33:
    raise ValueError(
        f"Expected 33 motor items, found {len(item_columns)}. "
        "Check the source column names before continuing."
    )

print("\n2. BASELINE MOTOR ITEM DISTRIBUTION")

item_summary = df[item_columns].agg(
    ["mean", "std", "min", "max"]
).T

print(item_summary.to_string())

print("\n3. ITEM CORRELATION WITH ABSOLUTE PREDICTION ERROR")

df["ABS_ERROR"] = (
    df["PRED_BASELINE_+_NP2PTOT_RIDGE"]
    - df["TARGET_NP3TOT"]
).abs()

correlations = []

for col in item_columns:
    correlation = df[col].corr(df["ABS_ERROR"])

    correlations.append({
        "Motor_Item": col,
        "Correlation_With_Absolute_Error": correlation
    })

correlation_df = pd.DataFrame(correlations)

correlation_df["Absolute_Correlation"] = (
    correlation_df["Correlation_With_Absolute_Error"].abs()
)

correlation_df = correlation_df.sort_values(
    "Absolute_Correlation",
    ascending=False
)

print(correlation_df.to_string(index=False))

print("\n4. ITEM DISTRIBUTION BY ERROR GROUP")

df["ERROR_GROUP"] = pd.cut(
    df["ABS_ERROR"],
    bins=[-np.inf, 5, 10, 20, np.inf],
    labels=["Low error", "Moderate error", "High error", "Very high error"]
)

group_summary = df.groupby(
    "ERROR_GROUP",
    observed=False
)[item_columns].mean().T

print(group_summary.to_string())

item_summary.to_csv(
    OUTPUT_DIR / "v2_motor_item_distribution.csv"
)

correlation_df.to_csv(
    OUTPUT_DIR / "v2_motor_item_error_correlations.csv",
    index=False
)

group_summary.to_csv(
    OUTPUT_DIR / "v2_motor_item_by_error_group.csv"
)

print("\nINVESTIGATION COMPLETE")
print("Results saved in:", OUTPUT_DIR)
