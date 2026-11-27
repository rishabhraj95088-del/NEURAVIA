
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# NEURAVIA V2 - NESTED PARTICIPANT-LEVEL CROSS-VALIDATION
# ============================================================

SEED = 42
OUTER_FOLDS = 5
INNER_FOLDS = 4
BOOTSTRAP_REPEATS = 5000
RIDGE_ALPHA = 10

DATA_PATH = Path(
    "dataset/processed/neuravia_longitudinal_dataset_v2.csv"
)

OUTPUT_DIR = Path("models/v2_benchmark")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = {
    "Baseline Total": [
        "BASELINE_NP3TOT"
    ],
    "Baseline + NP1RTOT": [
        "BASELINE_NP3TOT", "NP1RTOT"
    ],
    "Baseline + NP1PTOT": [
        "BASELINE_NP3TOT", "NP1PTOT"
    ],
    "Baseline + NP2PTOT": [
        "BASELINE_NP3TOT", "NP2PTOT"
    ],
    "Baseline + NP4TOT": [
        "BASELINE_NP3TOT", "NP4TOT"
    ],
    "Baseline + ESS_TOTAL": [
        "BASELINE_NP3TOT", "ESS_TOTAL"
    ],
    "Baseline + All Clinical": [
        "BASELINE_NP3TOT",
        "NP1RTOT",
        "NP1PTOT",
        "NP2PTOT",
        "NP4TOT",
        "ESS_TOTAL",
    ],
}


def make_model():
    """Create preprocessing and Ridge regression pipeline."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=RIDGE_ALPHA)),
    ])


def participant_mae(frame):
    """Give each participant equal weight."""
    errors = frame.copy()
    errors["ABS_ERROR"] = np.abs(
        errors["ACTUAL"] - errors["PREDICTED"]
    )

    return (
        errors.groupby("PATNO")["ABS_ERROR"]
        .mean()
        .mean()
    )


def inner_cv_score(
    train_data,
    feature_columns,
    n_splits=INNER_FOLDS
):
    """
    Generate inner out-of-fold predictions.
    Participants never appear in both sides of an inner fold.
    """

    groups = train_data["PATNO"].to_numpy()
    splitter = GroupKFold(n_splits=n_splits)

    predictions = []

    for inner_fold, (train_idx, valid_idx) in enumerate(
        splitter.split(train_data, groups=groups),
        start=1
    ):
        inner_train = train_data.iloc[train_idx]
        inner_valid = train_data.iloc[valid_idx]

        model = make_model()

        model.fit(
            inner_train[feature_columns],
            inner_train["TARGET_NP3TOT"]
        )

        predicted = model.predict(
            inner_valid[feature_columns]
        )

        fold_predictions = pd.DataFrame({
            "PATNO": inner_valid["PATNO"].to_numpy(),
            "ACTUAL": inner_valid["TARGET_NP3TOT"].to_numpy(),
            "PREDICTED": predicted,
        })

        predictions.append(fold_predictions)

    combined = pd.concat(predictions, ignore_index=True)

    return participant_mae(combined)


def bootstrap_difference(
    selected_errors,
    baseline_errors,
    repeats=BOOTSTRAP_REPEATS
):
    """
    Paired participant-level bootstrap.

    Negative difference means the selected model has lower error.
    """

    paired = pd.concat(
        [
            selected_errors.rename("SELECTED"),
            baseline_errors.rename("BASELINE"),
        ],
        axis=1,
        join="inner"
    ).dropna()

    differences = (
        paired["SELECTED"] - paired["BASELINE"]
    ).to_numpy()

    rng = np.random.default_rng(SEED)
    sampled = rng.integers(
        0,
        len(differences),
        size=(repeats, len(differences))
    )

    bootstrap_means = differences[sampled].mean(axis=1)

    return (
        float(differences.mean()),
        float(np.percentile(bootstrap_means, 2.5)),
        float(np.percentile(bootstrap_means, 97.5)),
    )


# ============================================================
# LOAD AND PREPARE DATA
# ============================================================

print("=" * 68)
print("NEURAVIA V2 - NESTED GROUP CROSS-VALIDATION")
print("=" * 68)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

required_columns = {
    "PATNO",
    "INTERVAL_MONTHS",
    "BASELINE_NP3TOT",
    "TARGET_NP3TOT",
    "NP1RTOT",
    "NP1PTOT",
    "NP2PTOT",
    "NP4TOT",
    "ESS_TOTAL",
}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {sorted(missing_columns)}"
    )

# Same 10-14 month cohort used in previous V2 experiments.
df = df[
    df["INTERVAL_MONTHS"] == 12
].copy()

df["PATNO"] = df["PATNO"].astype(str)

df = df.replace([np.inf, -np.inf], np.nan)

# Target and participant ID must always be present.
df = df.dropna(
    subset=["PATNO", "BASELINE_NP3TOT", "TARGET_NP3TOT"]
).reset_index(drop=True)

participant_count = df["PATNO"].nunique()

if participant_count < OUTER_FOLDS:
    raise ValueError("Not enough participants for outer cross-validation.")

print(f"\nCohort rows: {len(df)}")
print(f"Unique participants: {participant_count}")
print(f"Outer folds: {OUTER_FOLDS}")
print(f"Inner folds: {INNER_FOLDS}")
print(f"Candidate feature sets: {len(FEATURES)}")


# ============================================================
# OUTER NESTED CROSS-VALIDATION
# ============================================================

outer_cv = GroupKFold(n_splits=OUTER_FOLDS)
groups = df["PATNO"].to_numpy()

all_predictions = []
outer_results = []

for outer_fold, (train_idx, test_idx) in enumerate(
    outer_cv.split(df, groups=groups),
    start=1
):

    print("\n" + "=" * 68)
    print(f"OUTER FOLD {outer_fold}/{OUTER_FOLDS}")
    print("=" * 68)

    outer_train = df.iloc[train_idx].copy()
    outer_test = df.iloc[test_idx].copy()

    train_participants = set(outer_train["PATNO"])
    test_participants = set(outer_test["PATNO"])

    assert train_participants.isdisjoint(test_participants)

    print(
        f"Training participants: {len(train_participants)}"
    )
    print(
        f"Testing participants: {len(test_participants)}"
    )

    # --------------------------------------------------------
    # INNER CV: SELECT FEATURE SET
    # --------------------------------------------------------

    inner_scores = {}

    for model_name, feature_columns in FEATURES.items():

        score = inner_cv_score(
            outer_train,
            feature_columns
        )

        inner_scores[model_name] = score

        print(f"{model_name}: inner participant MAE = {score:.4f}")

    selected_name = min(
        inner_scores,
        key=inner_scores.get
    )

    selected_features = FEATURES[selected_name]

    print(f"\nSelected feature set: {selected_name}")

    # --------------------------------------------------------
    # TRAIN SELECTED MODEL ON COMPLETE OUTER TRAINING SET
    # --------------------------------------------------------

    selected_model = make_model()

    selected_model.fit(
        outer_train[selected_features],
        outer_train["TARGET_NP3TOT"]
    )

    selected_predictions = selected_model.predict(
        outer_test[selected_features]
    )

    # --------------------------------------------------------
    # TRAIN BASELINE MODEL FOR COMPARISON
    # --------------------------------------------------------

    baseline_model = make_model()

    baseline_model.fit(
        outer_train[FEATURES["Baseline Total"]],
        outer_train["TARGET_NP3TOT"]
    )

    baseline_predictions = baseline_model.predict(
        outer_test[FEATURES["Baseline Total"]]
    )

    # Persistence predicts that the score stays unchanged.
    persistence_predictions = outer_test[
        "BASELINE_NP3TOT"
    ].to_numpy()

    # --------------------------------------------------------
    # SAVE OUTER TEST PREDICTIONS
    # --------------------------------------------------------

    fold_predictions = pd.DataFrame({
        "PATNO": outer_test["PATNO"].to_numpy(),
        "OUTER_FOLD": outer_fold,
        "ACTUAL": outer_test["TARGET_NP3TOT"].to_numpy(),
        "BASELINE_PREDICTION": baseline_predictions,
        "SELECTED_PREDICTION": selected_predictions,
        "PERSISTENCE_PREDICTION": persistence_predictions,
        "SELECTED_MODEL": selected_name,
    })

    all_predictions.append(fold_predictions)

    outer_results.append({
        "Outer_Fold": outer_fold,
        "Train_Participants": len(train_participants),
        "Test_Participants": len(test_participants),
        "Selected_Model": selected_name,
        "Selected_Inner_MAE": inner_scores[selected_name],
        "Baseline_Inner_MAE": inner_scores["Baseline Total"],
    })

    print("Outer fold completed.")


# ============================================================
# COMBINE OUTER TEST PREDICTIONS
# ============================================================

predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

outer_results_df = pd.DataFrame(outer_results)

predictions.to_csv(
    OUTPUT_DIR / "v2_nested_cv_predictions.csv",
    index=False
)

outer_results_df.to_csv(
    OUTPUT_DIR / "v2_nested_cv_fold_results.csv",
    index=False
)


# ============================================================
# FINAL PERFORMANCE METRICS
# ============================================================

def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted),
    }


actual = predictions["ACTUAL"]

model_columns = {
    "Nested Selected Model": "SELECTED_PREDICTION",
    "Baseline Total Ridge": "BASELINE_PREDICTION",
    "Persistence Baseline": "PERSISTENCE_PREDICTION",
}

metric_results = []

for model_name, prediction_column in model_columns.items():

    predicted = predictions[prediction_column]

    metrics = calculate_metrics(actual, predicted)

    participant_frame = pd.DataFrame({
        "PATNO": predictions["PATNO"],
        "ACTUAL": actual,
        "PREDICTED": predicted,
    })

    metrics["Participant_MAE"] = participant_mae(
        participant_frame
    )

    metrics["Model"] = model_name
    metric_results.append(metrics)

metrics_df = pd.DataFrame(metric_results)

metrics_df = metrics_df[
    [
        "Model",
        "MAE",
        "RMSE",
        "R2",
        "Participant_MAE",
    ]
]

metrics_df.to_csv(
    OUTPUT_DIR / "v2_nested_cv_metrics.csv",
    index=False
)


# ============================================================
# PAIRED PARTICIPANT-LEVEL BOOTSTRAP
# ============================================================

participant_errors = predictions.groupby("PATNO").apply(
    lambda group: pd.Series({
        "SELECTED_ERROR": np.mean(
            np.abs(
                group["ACTUAL"] -
                group["SELECTED_PREDICTION"]
            )
        ),
        "BASELINE_ERROR": np.mean(
            np.abs(
                group["ACTUAL"] -
                group["BASELINE_PREDICTION"]
            )
        ),
        "PERSISTENCE_ERROR": np.mean(
            np.abs(
                group["ACTUAL"] -
                group["PERSISTENCE_PREDICTION"]
            )
        ),
    }),
    include_groups=False
)

participant_errors.to_csv(
    OUTPUT_DIR / "v2_nested_cv_participant_errors.csv"
)

selected_diff = bootstrap_difference(
    participant_errors["SELECTED_ERROR"],
    participant_errors["BASELINE_ERROR"]
)

persistence_diff = bootstrap_difference(
    participant_errors["SELECTED_ERROR"],
    participant_errors["PERSISTENCE_ERROR"]
)

comparison_df = pd.DataFrame([
    {
        "Comparison": "Selected Model vs Baseline Total Ridge",
        "MAE_Difference": selected_diff[0],
        "CI_Lower": selected_diff[1],
        "CI_Upper": selected_diff[2],
    },
    {
        "Comparison": "Selected Model vs Persistence",
        "MAE_Difference": persistence_diff[0],
        "CI_Lower": persistence_diff[1],
        "CI_Upper": persistence_diff[2],
    },
])

comparison_df.to_csv(
    OUTPUT_DIR / "v2_nested_cv_bootstrap_comparison.csv",
    index=False
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 68)
print("NESTED CROSS-VALIDATION RESULTS")
print("=" * 68)

print("\nOVERALL PERFORMANCE:")
print(metrics_df.to_string(index=False))

print("\nFEATURE SET SELECTED IN EACH OUTER FOLD:")
print(
    outer_results_df[
        ["Outer_Fold", "Selected_Model", "Selected_Inner_MAE"]
    ].to_string(index=False)
)

print("\nPAIRED PARTICIPANT-LEVEL BOOTSTRAP:")
print(comparison_df.to_string(index=False))

print("\nINTERPRETATION:")
print(
    "Negative MAE difference means the nested selected model "
    "performed better."
)

print(
    "A confidence interval containing zero does not establish "
    "a clear difference."
)

print("\nFILES SAVED:")
print(OUTPUT_DIR / "v2_nested_cv_predictions.csv")
print(OUTPUT_DIR / "v2_nested_cv_fold_results.csv")
print(OUTPUT_DIR / "v2_nested_cv_metrics.csv")
print(OUTPUT_DIR / "v2_nested_cv_participant_errors.csv")
print(OUTPUT_DIR / "v2_nested_cv_bootstrap_comparison.csv")

print("\nNESTED CROSS-VALIDATION COMPLETE.")
