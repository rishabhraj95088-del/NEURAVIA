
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


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

ORIGINAL_PATH = Path(
    "dataset/processed/neuravia_clinical_dataset.csv"
)

EXPANDED_PATH = Path(
    "dataset/processed/neuravia_clinical_dataset_expanded_v1.csv"
)

OUTPUT_DIR = Path("evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SPLITS = 5
REPEATS = 10
BOOTSTRAPS = 5000

BASELINE = "BASELINE_NP3TOT"
TARGET = "TARGET_NP3TOT"
ID = "PATNO"

ORIGINAL_FEATURES = [
    BASELINE,
    "AGE_YEARS",
    "SEX",
    "NP1RTOT",
]

EXPANDED_FEATURES = ORIGINAL_FEATURES + [
    "PATIENT_NP1PTOT",
    "PART4_NP4TOT",
    "EPWORTH_TOTAL",
]


# ---------------------------------------------------------
# LOAD AND VALIDATE DATASETS
# ---------------------------------------------------------

original = pd.read_csv(ORIGINAL_PATH).reset_index(drop=True)
expanded = pd.read_csv(EXPANDED_PATH).reset_index(drop=True)

if len(original) != 154 or len(expanded) != 154:
    raise ValueError("Expected exactly 154 participants.")

if not original[ID].is_unique or not expanded[ID].is_unique:
    raise ValueError("Duplicate participant IDs detected.")

if not original[ID].equals(expanded[ID]):
    raise ValueError("Participant order differs between datasets.")

for column in original.columns:
    if column not in expanded.columns:
        raise ValueError(f"Missing original column: {column}")

    pd.testing.assert_series_equal(
        original[column],
        expanded[column],
        check_dtype=False,
        check_names=False,
    )

if not original[TARGET].equals(expanded[TARGET]):
    raise ValueError("Target values differ between datasets.")

if original[TARGET].isna().any():
    raise ValueError("Missing targets detected.")

# Convert original features in both datasets.
for column in ORIGINAL_FEATURES:
    original[column] = pd.to_numeric(
        original[column], errors="raise"
    )

    expanded[column] = pd.to_numeric(
        expanded[column], errors="raise"
    )

# Convert additional features only in expanded dataset.
for column in EXPANDED_FEATURES:
    expanded[column] = pd.to_numeric(
        expanded[column], errors="raise"
    )

X_original = original[ORIGINAL_FEATURES]
X_expanded = expanded[EXPANDED_FEATURES]
y = original[TARGET].astype(float)

print("=" * 72)
print("NEURAVIA - EXPANDED FEATURE EXPERIMENT")
print("=" * 72)

print("Participants:", len(original))
print("Original features:", len(ORIGINAL_FEATURES))
print("Expanded features:", len(EXPANDED_FEATURES))

print("\nExpanded feature missing values:")
print(expanded[EXPANDED_FEATURES].isna().sum().to_string())


# ---------------------------------------------------------
# MODEL BUILDERS
# ---------------------------------------------------------

def build_ridge():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0)),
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
            n_jobs=1,
            verbosity=0,
        )),
    ])


# ---------------------------------------------------------
# CROSS-VALIDATION
# ---------------------------------------------------------

cv = RepeatedKFold(
    n_splits=SPLITS,
    n_repeats=REPEATS,
    random_state=RANDOM_STATE,
)

# Generate splits once. Every model receives identical splits.
folds = list(cv.split(X_original))

model_names = [
    "PERSISTENCE",
    "RIDGE_ORIGINAL",
    "RIDGE_EXPANDED",
    "XGBOOST_ORIGINAL",
    "XGBOOST_EXPANDED",
]

participant_errors = {
    name: [[] for _ in range(len(original))]
    for name in model_names
}

fold_records = []
prediction_records = []

for fold_number, (train_idx, val_idx) in enumerate(folds, 1):

    repeat_number = (fold_number - 1) // SPLITS + 1

    Xo_train = X_original.iloc[train_idx]
    Xo_val = X_original.iloc[val_idx]

    Xe_train = X_expanded.iloc[train_idx]
    Xe_val = X_expanded.iloc[val_idx]

    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]

    predictions = {
        "PERSISTENCE": Xo_val[BASELINE].to_numpy()
    }

    # Original-feature Ridge
    ridge_original = build_ridge()
    ridge_original.fit(Xo_train, y_train)

    predictions["RIDGE_ORIGINAL"] = (
        ridge_original.predict(Xo_val)
    )

    # Expanded-feature Ridge
    ridge_expanded = build_ridge()
    ridge_expanded.fit(Xe_train, y_train)

    predictions["RIDGE_EXPANDED"] = (
        ridge_expanded.predict(Xe_val)
    )

    # Original-feature XGBoost
    xgb_original = build_xgboost()
    xgb_original.fit(Xo_train, y_train)

    predictions["XGBOOST_ORIGINAL"] = (
        xgb_original.predict(Xo_val)
    )

    # Expanded-feature XGBoost
    xgb_expanded = build_xgboost()
    xgb_expanded.fit(Xe_train, y_train)

    predictions["XGBOOST_EXPANDED"] = (
        xgb_expanded.predict(Xe_val)
    )

    # Save predictions and participant errors.
    for local_idx, participant_idx in enumerate(val_idx):

        actual = float(y_val.iloc[local_idx])

        record = {
            ID: original.loc[participant_idx, ID],
            "FOLD": fold_number,
            "REPEAT": repeat_number,
            "ACTUAL": actual,
            "BASELINE_NP3TOT": float(
                Xo_val[BASELINE].iloc[local_idx]
            ),
        }

        for name, pred in predictions.items():

            predicted = float(pred[local_idx])
            signed_error = predicted - actual
            absolute_error = abs(signed_error)

            record[f"{name}_PRED"] = predicted
            record[f"{name}_SIGNED_ERROR"] = signed_error
            record[f"{name}_ABS_ERROR"] = absolute_error

            participant_errors[name][participant_idx].append(
                absolute_error
            )

        prediction_records.append(record)

    # Fold-level metrics
    for name, pred in predictions.items():

        fold_records.append({
            "FOLD": fold_number,
            "REPEAT": repeat_number,
            "MODEL": name,
            "MAE": mean_absolute_error(y_val, pred),
            "RMSE": np.sqrt(mean_squared_error(y_val, pred)),
        })

    if fold_number % 10 == 0:
        print(
            f"Completed {fold_number}/{SPLITS * REPEATS} folds"
        )


# ---------------------------------------------------------
# SAVE OUT-OF-FOLD PREDICTIONS
# ---------------------------------------------------------

predictions_df = pd.DataFrame(prediction_records)

predictions_df.to_csv(
    OUTPUT_DIR / "expanded_feature_validation_predictions_v1.csv",
    index=False,
)

fold_df = pd.DataFrame(fold_records)

fold_df.to_csv(
    OUTPUT_DIR / "expanded_feature_validation_folds_v1.csv",
    index=False,
)


# ---------------------------------------------------------
# PARTICIPANT-LEVEL ERRORS
# ---------------------------------------------------------

participant_df = pd.DataFrame({
    ID: original[ID]
})

for name in model_names:

    participant_df[f"{name}_MAE"] = [
        np.mean(errors)
        for errors in participant_errors[name]
    ]

participant_df.to_csv(
    OUTPUT_DIR / "expanded_feature_validation_participants_v1.csv",
    index=False,
)


# ---------------------------------------------------------
# SUMMARY AND BOOTSTRAP INTERVALS
# ---------------------------------------------------------

rng = np.random.default_rng(RANDOM_STATE)

summary_records = []

for name in model_names:

    values = participant_df[f"{name}_MAE"].to_numpy()

    indices = rng.integers(
        0,
        len(values),
        size=(BOOTSTRAPS, len(values)),
    )

    bootstrap_means = values[indices].mean(axis=1)

    low, high = np.percentile(
        bootstrap_means,
        [2.5, 97.5],
    )

    fold_values = fold_df.loc[
        fold_df["MODEL"] == name, "MAE"
    ]

    summary_records.append({
        "MODEL": name,
        "MEAN_PARTICIPANT_MAE": values.mean(),
        "BOOTSTRAP_CI_LOW": low,
        "BOOTSTRAP_CI_HIGH": high,
        "SD_PARTICIPANT_MAE": values.std(ddof=1),
        "MEAN_FOLD_MAE": fold_values.mean(),
        "MEAN_FOLD_RMSE": fold_df.loc[
            fold_df["MODEL"] == name, "RMSE"
        ].mean(),
    })

summary_df = pd.DataFrame(summary_records)

summary_df.to_csv(
    OUTPUT_DIR / "expanded_feature_validation_summary_v1.csv",
    index=False,
)


# ---------------------------------------------------------
# PAIRED FEATURE-SET COMPARISON
# Negative difference favors expanded features.
# ---------------------------------------------------------

comparisons = [
    ("RIDGE", "RIDGE_ORIGINAL", "RIDGE_EXPANDED"),
    ("XGBOOST", "XGBOOST_ORIGINAL", "XGBOOST_EXPANDED"),
]

paired_records = []

for model_type, original_name, expanded_name in comparisons:

    original_errors = participant_df[
        f"{original_name}_MAE"
    ].to_numpy()

    expanded_errors = participant_df[
        f"{expanded_name}_MAE"
    ].to_numpy()

    differences = expanded_errors - original_errors

    indices = rng.integers(
        0,
        len(differences),
        size=(BOOTSTRAPS, len(differences)),
    )

    bootstrap_differences = differences[indices].mean(axis=1)

    low, high = np.percentile(
        bootstrap_differences,
        [2.5, 97.5],
    )

    paired_records.append({
        "MODEL": model_type,
        "ORIGINAL_MAE": original_errors.mean(),
        "EXPANDED_MAE": expanded_errors.mean(),
        "EXPANDED_MINUS_ORIGINAL_MAE": differences.mean(),
        "BOOTSTRAP_CI_LOW": low,
        "BOOTSTRAP_CI_HIGH": high,
    })

paired_df = pd.DataFrame(paired_records)

paired_df.to_csv(
    OUTPUT_DIR / "expanded_feature_paired_comparisons_v1.csv",
    index=False,
)


# ---------------------------------------------------------
# PRINT RESULTS
# ---------------------------------------------------------

print("\n" + "=" * 72)
print("MODEL VALIDATION SUMMARY")
print("=" * 72)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}",
    )
)

print("\n" + "=" * 72)
print("PAIRED FEATURE-SET COMPARISON")
print("=" * 72)

print(
    paired_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}",
    )
)

print("\nInterpretation:")
print("Negative paired difference = expanded features performed better.")
print("Positive paired difference = original features performed better.")
print("CI crossing zero = no clear difference demonstrated.")

print("\nIMPORTANT:")
print("These are internal research validation results, not clinical validation.")
print("Bootstrap intervals are exploratory and participant-level.")

print("\nSaved files:")
print("evaluation/expanded_feature_validation_predictions_v1.csv")
print("evaluation/expanded_feature_validation_folds_v1.csv")
print("evaluation/expanded_feature_validation_participants_v1.csv")
print("evaluation/expanded_feature_validation_summary_v1.csv")
print("evaluation/expanded_feature_paired_comparisons_v1.csv")

print("\nEXPERIMENT COMPLETED SUCCESSFULLY")
