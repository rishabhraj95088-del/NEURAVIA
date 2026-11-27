from pathlib import Path
import pandas as pd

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

pred = pred[
    pred["CUTOFF_YEAR"].astype(str) == "2019"
].copy()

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

if df["EVENT_TRANSITION"].isna().any():
    raise ValueError("Some visit transitions could not be matched.")

df["ACTUAL_CHANGE"] = (
    df["TARGET_NP3TOT"] - df["BASELINE_NP3TOT"]
)

df["PREDICTED_CHANGE"] = (
    df["PRED_BASELINE_+_NP2PTOT_RIDGE"]
    - df["BASELINE_NP3TOT"]
)

df["ABS_ERROR"] = (
    df["PRED_BASELINE_+_NP2PTOT_RIDGE"]
    - df["TARGET_NP3TOT"]
).abs()

df["CHANGE_CATEGORY"] = pd.cut(
    df["ACTUAL_CHANGE"],
    bins=[-float("inf"), -10, -5, 5, 10, float("inf")],
    labels=[
        "Large decrease",
        "Moderate decrease",
        "Stable",
        "Moderate increase",
        "Large increase"
    ]
)

print("=" * 65)
print("NEURAVIA V2 - VISIT TRANSITION INVESTIGATION")
print("=" * 65)

print("\n1. PERFORMANCE BY VISIT TRANSITION")

transition_results = (
    df.groupby("EVENT_TRANSITION", observed=True)
    .agg(
        Records=("ABS_ERROR", "size"),
        Mean_Actual_Change=("ACTUAL_CHANGE", "mean"),
        Mean_Predicted_Change=("PREDICTED_CHANGE", "mean"),
        MAE=("ABS_ERROR", "mean")
    )
    .sort_values("Records", ascending=False)
)

print(transition_results.to_string())

print("\n2. PERFORMANCE BY INTERVAL")

interval_results = (
    df.groupby("INTERVAL_MONTHS", observed=True)
    .agg(
        Records=("ABS_ERROR", "size"),
        MAE=("ABS_ERROR", "mean"),
        Mean_Actual_Change=("ACTUAL_CHANGE", "mean")
    )
    .sort_values("INTERVAL_MONTHS")
)

print(interval_results.to_string())

print("\n3. LARGEST 15 SCORE CHANGES")

largest = df.loc[
    df["ACTUAL_CHANGE"].abs().nlargest(15).index,
    [
        "BASELINE_MONTH",
        "BASELINE_EVENT_ID",
        "FOLLOWUP_EVENT_ID",
        "EVENT_TRANSITION",
        "INTERVAL_MONTHS",
        "BASELINE_NP3TOT",
        "TARGET_NP3TOT",
        "ACTUAL_CHANGE",
        "PREDICTED_CHANGE",
        "ABS_ERROR"
    ]
].sort_values(
    "ACTUAL_CHANGE",
    key=lambda x: x.abs(),
    ascending=False
)

print(largest.to_string(index=False))

transition_results.to_csv(
    OUTPUT_DIR / "v2_error_by_event_transition.csv"
)

interval_results.to_csv(
    OUTPUT_DIR / "v2_error_by_interval.csv"
)

largest.to_csv(
    OUTPUT_DIR / "v2_largest_actual_score_changes.csv",
    index=False
)

print("\nINVESTIGATION COMPLETE")
print("Results saved in:", OUTPUT_DIR)
