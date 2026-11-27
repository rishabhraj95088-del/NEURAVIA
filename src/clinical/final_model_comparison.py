from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

from xgboost import XGBRegressor


DATA_PATH = Path("dataset/processed/neuravia_clinical_dataset.csv")
OUTPUT_DIR = Path("evaluation")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SPLITS = 5
REPEATS = 10

BASELINE = "BASELINE_NP3TOT"
TARGET = "TARGET_NP3TOT"

FEATURES = [
    BASELINE,
    "AGE_YEARS",
    "SEX",
    "NP1RTOT"
]


def build_ridge():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ])


def build_xgboost():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBRegressor(
            n_estimators=200,
            max_depth=2,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_lambda=5,
            objective="reg:squarederror",
            eval_metric="mae",
            random_state=RANDOM_STATE,
            n_jobs=1
        ))
    ])


df = pd.read_csv(DATA_PATH).reset_index(drop=True)

X = df[FEATURES]
y = df[TARGET]

print("=" * 70)
print("NEURAVIA - UNIFIED MODEL VALIDATION")
print("=" * 70)

print("Participants:", len(df))
print("Features:", FEATURES)

cv = RepeatedKFold(
    n_splits=SPLITS,
    n_repeats=REPEATS,
    random_state=RANDOM_STATE
)

models = [
    "PERSISTENCE",
    "RIDGE_BASELINE",
    "RIDGE_CHANGE",
    "XGBOOST"
]

participant_errors = {
    model: [[] for _ in range(len(df))]
    for model in models
}

fold_results = []
prediction_records = []

for fold, (train_idx, val_idx) in enumerate(cv.split(X), 1):

    repeat_number = (fold - 1) // SPLITS + 1

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]

    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]

    baseline_pred = X_val[BASELINE].to_numpy()

    # Ridge: predict future score directly.
    ridge_baseline = build_ridge()

    ridge_baseline.fit(
        X_train[[BASELINE]],
        y_train
    )

    ridge_baseline_pred = ridge_baseline.predict(
        X_val[[BASELINE]]
    )

    # Ridge: predict change from baseline.
    train_change = y_train - X_train[BASELINE]

    ridge_change = build_ridge()

    ridge_change.fit(
        X_train,
        train_change
    )

    ridge_change_pred = (
        X_val[BASELINE].to_numpy()
        + ridge_change.predict(X_val)
    )

    # XGBoost: predict future score directly.
    xgb = build_xgboost()

    xgb.fit(X_train, y_train)

    xgb_pred = xgb.predict(X_val)

    predictions = {
        "PERSISTENCE": baseline_pred,
        "RIDGE_BASELINE": ridge_baseline_pred,
        "RIDGE_CHANGE": ridge_change_pred,
        "XGBOOST": xgb_pred
    }

    # Save actual predictions and errors for every participant.
    for local_idx, participant_idx in enumerate(val_idx):

        actual = float(y_val.iloc[local_idx])

        record = {
            "PATNO": df.loc[participant_idx, "PATNO"],
            "FOLD": fold,
            "REPEAT": repeat_number,
            "BASELINE_NP3TOT": float(
                df.loc[participant_idx, BASELINE]
            ),
            "ACTUAL": actual,
            "ACTUAL_CHANGE": actual - float(
                df.loc[participant_idx, BASELINE]
            )
        }

        for name, pred in predictions.items():

            predicted = float(pred[local_idx])

            # Positive signed error = overprediction.
            # Negative signed error = underprediction.
            signed_error = predicted - actual

            record[f"{name}_PRED"] = predicted
            record[f"{name}_SIGNED_ERROR"] = signed_error
            record[f"{name}_ABS_ERROR"] = abs(signed_error)

            participant_errors[name][participant_idx].append(
                abs(signed_error)
            )

        prediction_records.append(record)

    for name, pred in predictions.items():

        fold_results.append({
            "FOLD": fold,
            "REPEAT": repeat_number,
            "MODEL": name,
            "MAE": mean_absolute_error(y_val, pred),
            "RMSE": np.sqrt(mean_squared_error(y_val, pred))
        })

    if fold % 10 == 0:
        print(f"Completed {fold}/{SPLITS * REPEATS} folds")


# ---------------------------------------------------------
# Save out-of-fold predictions
# ---------------------------------------------------------

predictions_df = pd.DataFrame(prediction_records)

predictions_df.to_csv(
    OUTPUT_DIR / "unified_validation_predictions.csv",
    index=False
)


# ---------------------------------------------------------
# Save fold metrics
# ---------------------------------------------------------

fold_df = pd.DataFrame(fold_results)

fold_df.to_csv(
    OUTPUT_DIR / "unified_validation_folds.csv",
    index=False
)


# ---------------------------------------------------------
# Participant-level average absolute errors
# ---------------------------------------------------------

participant_df = pd.DataFrame({
    "PATNO": df["PATNO"]
})

for name in models:

    participant_df[f"{name}_MAE"] = [
        np.mean(errors)
        for errors in participant_errors[name]
    ]

participant_df.to_csv(
    OUTPUT_DIR / "unified_validation_participants.csv",
    index=False
)


# ---------------------------------------------------------
# Overall model comparison
# ---------------------------------------------------------

rng = np.random.default_rng(RANDOM_STATE)

print("\n" + "=" * 70)
print("UNIFIED VALIDATION RESULTS")
print("=" * 70)

summary = []

for name in models:

    values = participant_df[f"{name}_MAE"].to_numpy()

    boot_indices = rng.integers(
        0,
        len(values),
        size=(5000, len(values))
    )

    bootstrap_means = values[boot_indices].mean(axis=1)

    low, high = np.percentile(
        bootstrap_means,
        [2.5, 97.5]
    )

    summary.append({
        "MODEL": name,
        "MEAN_PARTICIPANT_MAE": values.mean(),
        "BOOTSTRAP_CI_LOW": low,
        "BOOTSTRAP_CI_HIGH": high,
        "SD_PARTICIPANT_MAE": values.std(ddof=1)
    })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT_DIR / "unified_validation_summary.csv",
    index=False
)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)


# ---------------------------------------------------------
# Paired comparison against persistence
# ---------------------------------------------------------

print("\nPAIRED DIFFERENCES AGAINST PERSISTENCE")

baseline_errors = participant_df["PERSISTENCE_MAE"].to_numpy()

for name in models:

    if name == "PERSISTENCE":
        continue

    model_errors = participant_df[f"{name}_MAE"].to_numpy()

    differences = model_errors - baseline_errors

    indices = rng.integers(
        0,
        len(differences),
        size=(5000, len(differences))
    )

    boot_differences = differences[indices].mean(axis=1)

    low, high = np.percentile(
        boot_differences,
        [2.5, 97.5]
    )

    print(
        f"{name}: mean difference={differences.mean():.3f}, "
        f"95% bootstrap CI=({low:.3f}, {high:.3f})"
    )


# ---------------------------------------------------------
# Signed-error analysis
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("SIGNED PREDICTION ERROR ANALYSIS")
print("=" * 70)

signed_summary = []

for name in models:

    signed = predictions_df[
        f"{name}_SIGNED_ERROR"
    ]

    abs_error = predictions_df[
        f"{name}_ABS_ERROR"
    ]

    signed_summary.append({
        "MODEL": name,
        "MEAN_SIGNED_ERROR": signed.mean(),
        "MAE": abs_error.mean(),
        "RMSE": np.sqrt(np.mean(signed ** 2)),
        "OVERPREDICTION_PERCENT": (signed > 0).mean() * 100,
        "UNDERPREDICTION_PERCENT": (signed < 0).mean() * 100,
        "WITHIN_5_POINTS_PERCENT": (abs_error <= 5).mean() * 100,
        "WITHIN_10_POINTS_PERCENT": (abs_error <= 10).mean() * 100
    })

signed_df = pd.DataFrame(signed_summary)

signed_df.to_csv(
    OUTPUT_DIR / "signed_prediction_error_summary.csv",
    index=False
)

print(
    signed_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)


print("\nSaved files:")
print("evaluation/unified_validation_predictions.csv")
print("evaluation/unified_validation_folds.csv")
print("evaluation/unified_validation_participants.csv")
print("evaluation/unified_validation_summary.csv")
print("evaluation/signed_prediction_error_summary.csv")

print("\nUNIFIED VALIDATION COMPLETE")
