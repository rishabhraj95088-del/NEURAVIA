from pathlib import Path
import numpy as np
import pandas as pd
import sklearn

from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_FILE = Path("dataset/processed/neuravia_longitudinal_dataset_v1.csv")
OUTPUT_DIR = Path("evaluation/longitudinal_benchmark_v1")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5

print("Loading dataset...")
df = pd.read_csv(DATA_FILE)

df = df[df["INTERVAL_MONTHS"] == 12].copy()

motor_features = [
    c for c in df.columns
    if c.startswith("BASELINE_NP3") and c != "BASELINE_NP3TOT"
]

if len(motor_features) != 33:
    raise ValueError(f"Expected 33 features, found {len(motor_features)}")

X = df[motor_features].astype(float)
y = df["TARGET_NP3TOT"].astype(float)
groups = df["PATNO"]

if X.isna().any().any() or y.isna().any():
    raise ValueError("Missing values detected.")

print("\n========== DATASET ==========")
print("Pairs:", len(df))
print("Participants:", groups.nunique())
print("Features:", len(motor_features))
print("Scikit-learn:", sklearn.__version__)

models = {
    "RIDGE_TOTAL_ONLY": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=10.0))
    ]),
    "RIDGE_33_MOTOR_ITEMS": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=10.0))
    ]),
    "RANDOM_FOREST": RandomForestRegressor(
        n_estimators=400,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),
    "HIST_GRADIENT_BOOSTING": HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=RANDOM_STATE
    )
}

cv = GroupKFold(n_splits=N_SPLITS)

oof = pd.DataFrame({
    "PATNO": groups.to_numpy(),
    "ACTUAL_SCORE": y.to_numpy(),
    "BASELINE_SCORE": df["BASELINE_NP3TOT"].to_numpy()
})

oof["FOLD"] = -1

model_names = ["PERSISTENCE", *models.keys()]

for name in model_names:
    oof[f"PRED_{name}"] = np.nan

print("\n========== TRAINING ==========")

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y, groups), start=1
):
    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    assert train_groups.isdisjoint(test_groups), "Participant leakage!"

    print(f"\nFold {fold}/{N_SPLITS}")
    print("Training rows:", len(train_idx))
    print("Testing rows:", len(test_idx))
    print("Testing participants:", len(test_groups))

    oof.loc[test_idx, "FOLD"] = fold

    persistence = df["BASELINE_NP3TOT"].iloc[test_idx].to_numpy()
    oof.loc[test_idx, "PRED_PERSISTENCE"] = persistence

    for name, estimator in models.items():
        model = clone(estimator)

        if name == "RIDGE_TOTAL_ONLY":
            X_train = df[["BASELINE_NP3TOT"]].iloc[train_idx]
            X_test = df[["BASELINE_NP3TOT"]].iloc[test_idx]
        else:
            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]

        model.fit(X_train, y.iloc[train_idx])
        predictions = model.predict(X_test)

        oof.loc[test_idx, f"PRED_{name}"] = predictions

print("\n========== FINAL BENCHMARK ==========")

counts = oof["PATNO"].value_counts()
weights = oof["PATNO"].map(lambda p: 1 / counts[p]).to_numpy()

results = []

for name in model_names:
    predictions = oof[f"PRED_{name}"].to_numpy()
    actual = oof["ACTUAL_SCORE"].to_numpy()

    results.append({
        "MODEL": name,
        "MAE": mean_absolute_error(actual, predictions),
        "RMSE": np.sqrt(mean_squared_error(actual, predictions)),
        "R2": r2_score(actual, predictions),
        "PARTICIPANT_WEIGHTED_MAE": mean_absolute_error(
            actual, predictions, sample_weight=weights
        )
    })

results_df = pd.DataFrame(results).sort_values("MAE")
print(results_df.to_string(index=False))

results_df.to_csv(OUTPUT_DIR / "model_comparison_v1.csv", index=False)
oof.to_csv(OUTPUT_DIR / "out_of_fold_predictions_v1.csv", index=False)

print("\nResults saved in:", OUTPUT_DIR)
print("Benchmark completed.")
