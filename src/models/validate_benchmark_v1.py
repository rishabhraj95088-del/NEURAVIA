from pathlib import Path
import numpy as np
import pandas as pd

FILE = Path(
    "evaluation/longitudinal_benchmark_v1/out_of_fold_predictions_v1.csv"
)

OUT = Path(
    "evaluation/longitudinal_benchmark_v1"
)

df = pd.read_csv(FILE)

MODELS = [
    "RIDGE_TOTAL_ONLY",
    "RIDGE_33_MOTOR_ITEMS",
    "RANDOM_FOREST",
    "HIST_GRADIENT_BOOSTING"
]

print("========== VALIDATING PREDICTIONS ==========")

required = [
    "PATNO", "ACTUAL_SCORE", "PRED_PERSISTENCE",
    *[f"PRED_{m}" for m in MODELS]
]

missing = set(required) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df[required].isna().any().any():
    raise ValueError("Missing predictions detected.")

# Absolute error for each prediction.
for model in ["PERSISTENCE", *MODELS]:
    df[f"AE_{model}"] = (
        df["ACTUAL_SCORE"] - df[f"PRED_{model}"]
    ).abs()

# Average errors within each participant.
patient_errors = (
    df.groupby("PATNO")[
        [f"AE_{m}" for m in ["PERSISTENCE", *MODELS]]
    ].mean()
)

print("Assessment pairs:", len(df))
print("Unique participants:", len(patient_errors))

print("\n========== PAIRED PARTICIPANT BOOTSTRAP ==========")

rng = np.random.default_rng(42)
N_BOOTSTRAP = 10000
n_patients = len(patient_errors)

results = []

for model in MODELS:
    difference = (
        patient_errors[f"AE_{model}"]
        - patient_errors["AE_PERSISTENCE"]
    ).to_numpy()

    observed = difference.mean()

    bootstrap = np.empty(N_BOOTSTRAP)

    for i in range(N_BOOTSTRAP):
        sampled = rng.integers(0, n_patients, size=n_patients)
        bootstrap[i] = difference[sampled].mean()

    lower, upper = np.percentile(bootstrap, [2.5, 97.5])

    results.append({
        "MODEL": model,
        "MEAN_PATIENT_MAE": patient_errors[f"AE_{model}"].mean(),
        "MAE_DIFFERENCE_VS_PERSISTENCE": observed,
        "CI_95_LOWER": lower,
        "CI_95_UPPER": upper,
        "IMPROVEMENT_PERCENT": (
            -observed /
            patient_errors["AE_PERSISTENCE"].mean()
        ) * 100
    })

results_df = pd.DataFrame(results)

print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    OUT / "paired_bootstrap_validation_v1.csv",
    index=False
)

print("\n========== FOLD CONSISTENCY ==========")

fold_results = []

for fold, group in df.groupby("FOLD"):
    row = {"FOLD": fold}

    for model in ["PERSISTENCE", *MODELS]:
        row[model] = group[f"AE_{model}"].mean()

    fold_results.append(row)

fold_df = pd.DataFrame(fold_results)

print(fold_df.round(3).to_string(index=False))

fold_df.to_csv(
    OUT / "fold_consistency_v1.csv",
    index=False
)

print("\nResults saved:")
print(OUT / "paired_bootstrap_validation_v1.csv")
print(OUT / "fold_consistency_v1.csv")

print("\nValidation complete.")
