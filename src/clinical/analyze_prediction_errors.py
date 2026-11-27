from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path("dataset/processed/neuravia_clinical_dataset.csv")
PRED_PATH = Path("evaluation/unified_validation_participants.csv")

OUTPUT_DIR = Path("evaluation")
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)
pred = pd.read_csv(PRED_PATH)

results = df.merge(pred, on="PATNO", validate="one_to_one")

# Observed change
results["ACTUAL_CHANGE"] = (
    results["TARGET_NP3TOT"] - results["BASELINE_NP3TOT"]
)

# Prediction errors
for model in ["PERSISTENCE", "RIDGE_BASELINE", "RIDGE_CHANGE", "XGBOOST"]:
    predicted = results[f"{model}_MAE"]

    # MAE is stored per participant, not signed error.
    # Signed errors require out-of-fold predictions, so do not
    # reconstruct them from absolute errors.

    results[f"{model}_ABS_ERROR"] = predicted

# Baseline severity groups
results["SEVERITY_GROUP"] = pd.qcut(
    results["BASELINE_NP3TOT"],
    q=3,
    labels=["Low", "Moderate", "High"],
    duplicates="drop"
)

print("=" * 70)
print("NEURAVIA - PREDICTION ERROR ANALYSIS")
print("=" * 70)

print("\nBASELINE SEVERITY GROUPS")

severity = results.groupby(
    "SEVERITY_GROUP",
    observed=False
).agg(
    PARTICIPANTS=("PATNO", "count"),
    BASELINE_MEAN=("BASELINE_NP3TOT", "mean"),
    FOLLOWUP_MEAN=("TARGET_NP3TOT", "mean"),
    ACTUAL_CHANGE_MEAN=("ACTUAL_CHANGE", "mean"),
    PERSISTENCE_MAE=("PERSISTENCE_ABS_ERROR", "mean"),
    RIDGE_MAE=("RIDGE_BASELINE_ABS_ERROR", "mean"),
    XGBOOST_MAE=("XGBOOST_ABS_ERROR", "mean")
).round(3)

print(severity.to_string())

severity.to_csv(
    OUTPUT_DIR / "prediction_error_by_severity.csv"
)

print("\nOVERALL ERROR BY MODEL")

models = [
    "PERSISTENCE",
    "RIDGE_BASELINE",
    "RIDGE_CHANGE",
    "XGBOOST"
]

for model in models:
    print(
        f"{model}: "
        f"MAE={results[f'{model}_ABS_ERROR'].mean():.3f}"
    )

print("\nOBSERVED SCORE CHANGE")

print(
    results["ACTUAL_CHANGE"].describe().round(3).to_string()
)

print("\nLARGEST OBSERVED CHANGES")

columns = [
    "PATNO",
    "BASELINE_NP3TOT",
    "TARGET_NP3TOT",
    "ACTUAL_CHANGE",
    "PERSISTENCE_ABS_ERROR",
    "XGBOOST_ABS_ERROR"
]

print(
    results.reindex(
        results["ACTUAL_CHANGE"].abs()
        .sort_values(ascending=False).index
    )[columns].head(15).to_string(index=False)
)

results.to_csv(
    OUTPUT_DIR / "prediction_error_analysis.csv",
    index=False
)

print("\nSaved:")
print("evaluation/prediction_error_by_severity.csv")
print("evaluation/prediction_error_analysis.csv")

print("\nERROR ANALYSIS COMPLETE")
