import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

FILE = Path(
    "evaluation/longitudinal_holdout_v1/test_predictions_v1.csv"
)

OUT = Path("evaluation/longitudinal_holdout_v1")

df = pd.read_csv(FILE)

actual = df["ACTUAL"]
predicted = df["RIDGE_PREDICTION"]

error = predicted - actual
absolute_error = error.abs()

print("\n========== PREDICTION CALIBRATION AUDIT ==========")

print("\n1. PREDICTION BIAS")
print("Mean signed error:", round(error.mean(), 4))
print("Positive = overprediction")
print("Negative = underprediction")

print("\n2. ERROR DISTRIBUTION")
print("MAE:", round(absolute_error.mean(), 4))
print("RMSE:", round(np.sqrt(np.mean(error ** 2)), 4))
print("Median absolute error:", round(absolute_error.median(), 4))
print("90th percentile absolute error:",
      round(absolute_error.quantile(0.90), 4))

print("\n3. PREDICTION RANGE")
print("Minimum prediction:", round(predicted.min(), 2))
print("Maximum prediction:", round(predicted.max(), 2))
print("Minimum actual:", actual.min())
print("Maximum actual:", actual.max())

print("\nPredictions below 0:", (predicted < 0).sum())
print("Predictions above 132:", (predicted > 132).sum())

print("\n4. PARTICIPANT-LEVEL PERFORMANCE")

patient_results = df.groupby("PATNO").agg(
    ACTUAL_MEAN=("ACTUAL", "mean"),
    PREDICTED_MEAN=("RIDGE_PREDICTION", "mean"),
    MAE=("RIDGE_ERROR", "mean")
)

print("Participants:", len(patient_results))
print("Mean participant MAE:",
      round(patient_results["MAE"].mean(), 4))
print("Participants with MAE below 5:",
      (patient_results["MAE"] < 5).sum())
print("Participants with MAE above 10:",
      (patient_results["MAE"] > 10).sum())

print("\n5. PARTICIPANT ERROR QUANTILES")
print(
    patient_results["MAE"]
    .quantile([0, 0.25, 0.50, 0.75, 0.90, 1])
    .round(3)
    .to_string()
)

patient_results.to_csv(
    OUT / "participant_calibration_audit_v1.csv"
)

print("\nCalibration audit saved.")
print("Original dataset unchanged.")
