
import os
import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================================
# NEURAVIA V2 - MODEL BENCHMARKING
# Predict future MDS-UPDRS Part III total score
# ============================================================

DATA_PATH = "dataset/processed/neuravia_longitudinal_dataset_v2.csv"
OUTPUT_DIR = "models/v2_benchmark"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 65)
print("NEURAVIA V2 MODEL BENCHMARKING")
print("=" * 65)

# 1. Load dataset
df = pd.read_csv(DATA_PATH)

print("\nDataset shape:", df.shape)
print("Unique participants:", df["PATNO"].nunique())

# 2. Restrict to exact 12-month follow-up cohort
df = df[df["INTERVAL_MONTHS"] == 12].copy()

print("\n12-month cohort:")
print("Rows:", len(df))
print("Participants:", df["PATNO"].nunique())

# 3. Define target and feature groups
target = "TARGET_NP3TOT"

features_total = [
    "BASELINE_NP3TOT"
]

motor_features = [
    col for col in df.columns
    if col.startswith("BASELINE_NP3")
    and col != "BASELINE_NP3TOT"
]

expanded_features = motor_features + [
    "NP1RTOT",
    "NP1PTOT",
    "NP2PTOT",
    "NP4TOT",
    "ESS_TOTAL"
]

# 4. Convert participant IDs to strings
df["PATNO"] = df["PATNO"].astype(str)

# 5. Group-aware train/test split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(
        df,
        groups=df["PATNO"]
    )
)

train = df.iloc[train_idx].copy()
test = df.iloc[test_idx].copy()

print("\nTrain participants:", train["PATNO"].nunique())
print("Test participants:", test["PATNO"].nunique())

assert set(train["PATNO"]).isdisjoint(set(test["PATNO"]))

# 6. Define model
def create_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=10.0))
    ])

# 7. Evaluation function
def evaluate_model(name, features):

    model = create_model()

    X_train = train[features]
    y_train = train[target]

    X_test = test[features]
    y_test = test[target]

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print(f"\n{name}")
    print("-" * 45)
    print(f"Features: {len(features)}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")

    return {
        "Model": name,
        "Features": len(features),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

# 8. Run benchmarks
results = []

results.append(
    evaluate_model(
        "Baseline Total Ridge",
        features_total
    )
)

results.append(
    evaluate_model(
        "Motor Items Ridge",
        motor_features
    )
)

results.append(
    evaluate_model(
        "Expanded Clinical Ridge",
        expanded_features
    )
)

# 9. Save results
results_df = pd.DataFrame(results)

output_path = os.path.join(
    OUTPUT_DIR,
    "v2_benchmark_results.csv"
)

results_df.to_csv(output_path, index=False)

print("\n" + "=" * 65)
print("BENCHMARK RESULTS")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nResults saved to:", output_path)
print("\nV2 BENCHMARK COMPLETE")
