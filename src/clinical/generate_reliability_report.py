
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

OUTPUT = ROOT / "models" / "long_term" / "reliability"

OUTPUT.mkdir(parents=True, exist_ok=True)

FILES = {
    24: ROOT / "models/long_term/enriched/neuravia_24m_enriched_oof_predictions.csv",
    36: ROOT / "models/long_term/enriched/neuravia_36m_enriched_oof_predictions.csv",
}

summary = []
fold_results = []

for horizon, path in FILES.items():

    df = pd.read_csv(path)

    df = df[
        df["MODEL"] == "baseline_total"
    ].copy()

    df["ERROR"] = df["ACTUAL"] - df["PREDICTED"]
    df["ABS_ERROR"] = df["ERROR"].abs()

    summary.append({
        "HORIZON_MONTHS": horizon,
        "PARTICIPANTS": df["PATNO"].nunique(),
        "MAE": df["ABS_ERROR"].mean(),
        "RMSE": np.sqrt((df["ERROR"] ** 2).mean()),
        "MEAN_BIAS": df["ERROR"].mean(),
        "MEDIAN_ABS_ERROR": df["ABS_ERROR"].median(),
        "P80_ABS_ERROR": df["ABS_ERROR"].quantile(0.80),
        "P90_ABS_ERROR": df["ABS_ERROR"].quantile(0.90),
        "P95_ABS_ERROR": df["ABS_ERROR"].quantile(0.95),
    })

    for fold in sorted(df["FOLD"].unique()):

        calibration = df[df["FOLD"] != fold]
        test = df[df["FOLD"] == fold]

        record = {
            "HORIZON_MONTHS": horizon,
            "FOLD": fold,
            "CALIBRATION_N": len(calibration),
            "TEST_N": len(test),
        }

        for coverage in [0.80, 0.90]:

            k = min(
                len(calibration),
                int(np.ceil((len(calibration) + 1) * coverage))
            )

            radius = np.sort(
                calibration["ABS_ERROR"].values
            )[k - 1]

            observed = (
                test["ABS_ERROR"] <= radius
            ).mean()

            prefix = int(coverage * 100)

            record[f"RADIUS_{prefix}"] = radius
            record[f"OBSERVED_COVERAGE_{prefix}"] = observed

        fold_results.append(record)


summary_df = pd.DataFrame(summary)
fold_df = pd.DataFrame(fold_results)

summary_path = OUTPUT / "neuravia_model_reliability_summary.csv"
fold_path = OUTPUT / "neuravia_cross_fold_calibration.csv"

summary_df.to_csv(summary_path, index=False)
fold_df.to_csv(fold_path, index=False)

print("\nMODEL RELIABILITY SUMMARY")
print(summary_df.round(4).to_string(index=False))

print("\nCROSS-FOLD CALIBRATION")
print(fold_df.round(4).to_string(index=False))

print("\nSaved:")
print(summary_path)
print(fold_path)
