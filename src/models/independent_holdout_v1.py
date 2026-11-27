from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA = Path("dataset/processed/neuravia_longitudinal_dataset_v1.csv")
OUT = Path("evaluation/longitudinal_holdout_v1")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)
df = df[df["INTERVAL_MONTHS"] == 12].copy().reset_index(drop=True)

features = [
    c for c in df.columns
    if c.startswith("BASELINE_NP3") and c != "BASELINE_NP3TOT"
]

X = df[["BASELINE_NP3TOT"]]
y = df["TARGET_NP3TOT"]
groups = df["PATNO"]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=2026
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

train_patients = set(groups.iloc[train_idx])
test_patients = set(groups.iloc[test_idx])

assert train_patients.isdisjoint(test_patients)

print("========== INDEPENDENT HOLDOUT ==========")
print("Training pairs:", len(train_idx))
print("Training participants:", len(train_patients))
print("Testing pairs:", len(test_idx))
print("Testing participants:", len(test_patients))

model = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=10.0))
])

model.fit(X.iloc[train_idx], y.iloc[train_idx])

actual = y.iloc[test_idx].to_numpy()

ridge_pred = model.predict(X.iloc[test_idx])
persistence_pred = X.iloc[test_idx]["BASELINE_NP3TOT"].to_numpy()

results = pd.DataFrame({
    "PATNO": groups.iloc[test_idx].to_numpy(),
    "ACTUAL": actual,
    "RIDGE_PREDICTION": ridge_pred,
    "PERSISTENCE_PREDICTION": persistence_pred
})

results["RIDGE_ERROR"] = (
    results["ACTUAL"] - results["RIDGE_PREDICTION"]
).abs()

results["PERSISTENCE_ERROR"] = (
    results["ACTUAL"] - results["PERSISTENCE_PREDICTION"]
).abs()

print("\n========== TEST PERFORMANCE ==========")

for name, prediction in [
    ("RIDGE", ridge_pred),
    ("PERSISTENCE", persistence_pred)
]:
    print(f"\n{name}")
    print("MAE:", round(mean_absolute_error(actual, prediction), 4))
    print("RMSE:", round(np.sqrt(mean_squared_error(actual, prediction)), 4))
    print("R2:", round(r2_score(actual, prediction), 4))

# Participant-level comparison.
patient_errors = results.groupby("PATNO")[
    ["RIDGE_ERROR", "PERSISTENCE_ERROR"]
].mean()

difference = (
    patient_errors["RIDGE_ERROR"]
    - patient_errors["PERSISTENCE_ERROR"]
).to_numpy()

rng = np.random.default_rng(42)
bootstrap = np.empty(10000)

for i in range(10000):
    sampled = rng.integers(
        0, len(difference), size=len(difference)
    )
    bootstrap[i] = difference[sampled].mean()

lower, upper = np.percentile(bootstrap, [2.5, 97.5])

print("\n========== PAIRED PARTICIPANT COMPARISON ==========")
print("Participants:", len(patient_errors))
print("Ridge participant MAE:", round(
    patient_errors["RIDGE_ERROR"].mean(), 4
))
print("Persistence participant MAE:", round(
    patient_errors["PERSISTENCE_ERROR"].mean(), 4
))
print("Ridge minus persistence:", round(difference.mean(), 4))
print("95% bootstrap CI:", round(lower, 4), "to", round(upper, 4))

results.to_csv(OUT / "test_predictions_v1.csv", index=False)

pd.DataFrame({
    "PATNO": list(train_patients),
    "SPLIT": "TRAIN"
}).to_csv(OUT / "training_participants_v1.csv", index=False)

pd.DataFrame({
    "PATNO": list(test_patients),
    "SPLIT": "TEST"
}).to_csv(OUT / "testing_participants_v1.csv", index=False)

print("\nResults saved in:", OUT)
print("Original dataset unchanged.")
