
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# NEURAVIA V2 - TEMPORAL VALIDATION
# ============================================================

SEED = 42
BOOTSTRAP_REPEATS = 10000
RIDGE_ALPHA = 10

DATA_PATH = Path(
    "dataset/processed/neuravia_longitudinal_dataset_v2.csv"
)

OUTPUT_DIR = Path("models/v2_benchmark")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CUTOFFS = [
    "2019-01-01",
    "2021-01-01",
    "2022-01-01",
]

FEATURE_SETS = {
    "Baseline Total Ridge": ["BASELINE_NP3TOT"],
    "Baseline + NP2PTOT Ridge": [
        "BASELINE_NP3TOT",
        "NP2PTOT",
    ],
}


def make_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=RIDGE_ALPHA)),
    ])


def participant_errors(frame, prediction_column):
    """Calculate mean absolute error for each participant."""

    errors = frame.copy()

    errors["ABS_ERROR"] = np.abs(
        errors["TARGET_NP3TOT"] - errors[prediction_column]
    )

    return errors.groupby("PATNO")["ABS_ERROR"].mean()


def paired_bootstrap(test_errors, reference_errors):
    """Paired bootstrap, resampling participants rather than rows."""

    paired = pd.concat(
        [
            test_errors.rename("MODEL"),
            reference_errors.rename("REFERENCE"),
        ],
        axis=1,
        join="inner",
    ).dropna()

    differences = (
        paired["MODEL"] - paired["REFERENCE"]
    ).to_numpy()

    rng = np.random.default_rng(SEED)

    indices = rng.integers(
        0,
        len(differences),
        size=(BOOTSTRAP_REPEATS, len(differences)),
    )

    bootstrap_means = differences[indices].mean(axis=1)

    return {
        "MAE_Difference": float(differences.mean()),
        "CI_Lower": float(np.percentile(bootstrap_means, 2.5)),
        "CI_Upper": float(np.percentile(bootstrap_means, 97.5)),
    }


def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted),
    }


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("NEURAVIA V2 - CHRONOLOGICAL TEMPORAL VALIDATION")
print("=" * 70)

if not DATA_PATH.exists():
    raise FileNotFoundError(DATA_PATH)

df = pd.read_csv(DATA_PATH)

required = [
    "PATNO",
    "BASELINE_MONTH",
    "INTERVAL_MONTHS",
    "BASELINE_NP3TOT",
    "TARGET_NP3TOT",
    "NP2PTOT",
]

missing = set(required) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

df = df[df["INTERVAL_MONTHS"] == 12].copy()

df["PATNO"] = df["PATNO"].astype(str)

df["BASELINE_MONTH"] = pd.to_datetime(
    df["BASELINE_MONTH"],
    errors="coerce",
)

df = df.replace([np.inf, -np.inf], np.nan)

df = df.dropna(
    subset=[
        "PATNO",
        "BASELINE_MONTH",
        "BASELINE_NP3TOT",
        "TARGET_NP3TOT",
    ]
).copy()

# First eligible baseline date for each participant.
first_dates = (
    df.groupby("PATNO")["BASELINE_MONTH"]
    .min()
)

print(f"\nCohort records: {len(df)}")
print(f"Unique participants: {df['PATNO'].nunique()}")


# ============================================================
# RUN TEMPORAL VALIDATION FOR EACH CUTOFF
# ============================================================

all_predictions = []
all_metrics = []
all_comparisons = []
all_split_details = []

for cutoff_string in CUTOFFS:

    cutoff = pd.Timestamp(cutoff_string)

    print("\n" + "=" * 70)
    print(f"TEMPORAL CUTOFF: {cutoff.date()}")
    print("=" * 70)

    # Participants are assigned using their FIRST eligible date.
    train_ids = set(
        first_dates[first_dates < cutoff].index
    )

    test_ids = set(
        first_dates[first_dates >= cutoff].index
    )

    # Training records must be before the cutoff.
    train = df[
        (df["PATNO"].isin(train_ids))
        & (df["BASELINE_MONTH"] < cutoff)
    ].copy()

    # Testing records belong exclusively to later entrants.
    test = df[
        (df["PATNO"].isin(test_ids))
        & (df["BASELINE_MONTH"] >= cutoff)
    ].copy()

    # Leakage protection.
    overlap = train_ids & test_ids

    assert len(overlap) == 0
    assert set(train["PATNO"]).isdisjoint(set(test["PATNO"]))

    if train.empty or test.empty:
        raise ValueError(f"Empty training or testing set: {cutoff}")

    print(f"Training participants: {len(train_ids)}")
    print(f"Training records: {len(train)}")
    print(f"Testing participants: {len(test_ids)}")
    print(f"Testing records: {len(test)}")
    print(f"Participant overlap: {len(overlap)}")

    split_name = cutoff.strftime("%Y")

    fold_predictions = test[
        [
            "PATNO",
            "BASELINE_MONTH",
            "BASELINE_NP3TOT",
            "TARGET_NP3TOT",
        ]
    ].copy()

    fold_predictions["CUTOFF_YEAR"] = split_name

    # --------------------------------------------------------
    # TRAIN AND TEST BOTH RIDGE MODELS
    # --------------------------------------------------------

    for model_name, features in FEATURE_SETS.items():

        model = make_model()

        model.fit(
            train[features],
            train["TARGET_NP3TOT"],
        )

        predictions = model.predict(
            test[features]
        )

        prediction_column = (
            "PRED_" + model_name.upper().replace(" ", "_")
        )

        fold_predictions[prediction_column] = predictions

    # --------------------------------------------------------
    # PERSISTENCE BASELINE
    # --------------------------------------------------------

    fold_predictions["PRED_PERSISTENCE"] = (
        fold_predictions["BASELINE_NP3TOT"]
    )

    # --------------------------------------------------------
    # EVALUATE MODELS
    # --------------------------------------------------------

    prediction_columns = {
        "Baseline Total Ridge": (
            "PRED_BASELINE_TOTAL_RIDGE"
        ),
        "Baseline + NP2PTOT Ridge": (
            "PRED_BASELINE_+_NP2PTOT_RIDGE"
        ),
        "Persistence": "PRED_PERSISTENCE",
    }

    # Confirm all expected prediction columns exist.
    for model_name, column in prediction_columns.items():
        if column not in fold_predictions.columns:
            raise RuntimeError(
                f"Prediction column missing: {column}"
            )

        metrics = calculate_metrics(
            fold_predictions["TARGET_NP3TOT"],
            fold_predictions[column],
        )

        errors = participant_errors(
            fold_predictions,
            column,
        )

        metrics["Participant_MAE"] = errors.mean()
        metrics["Model"] = model_name
        metrics["Cutoff_Year"] = split_name

        all_metrics.append(metrics)

    # --------------------------------------------------------
    # PAIRED PARTICIPANT-LEVEL BOOTSTRAP
    # --------------------------------------------------------

    baseline_errors = participant_errors(
        fold_predictions,
        "PRED_BASELINE_TOTAL_RIDGE",
    )

    persistence_errors = participant_errors(
        fold_predictions,
        "PRED_PERSISTENCE",
    )

    for model_name, column in [
        (
            "Baseline + NP2PTOT Ridge",
            "PRED_BASELINE_+_NP2PTOT_RIDGE",
        ),
        (
            "Baseline Total Ridge",
            "PRED_BASELINE_TOTAL_RIDGE",
        ),
    ]:

        model_errors = participant_errors(
            fold_predictions,
            column,
        )

        if model_name == "Baseline + NP2PTOT Ridge":
            comparison = paired_bootstrap(
                model_errors,
                baseline_errors,
            )

            comparison_name = (
                "NP2PTOT model vs Baseline Total Ridge"
            )

        else:
            comparison = paired_bootstrap(
                model_errors,
                persistence_errors,
            )

            comparison_name = (
                "Baseline Ridge vs Persistence"
            )

        comparison["Comparison"] = comparison_name
        comparison["Cutoff_Year"] = split_name

        all_comparisons.append(comparison)

    # --------------------------------------------------------
    # SAVE FOLD OUTPUT
    # --------------------------------------------------------

    all_predictions.append(fold_predictions)

    all_split_details.append({
        "Cutoff_Year": split_name,
        "Training_Participants": len(train_ids),
        "Training_Records": len(train),
        "Testing_Participants": len(test_ids),
        "Testing_Records": len(test),
        "Participant_Overlap": len(overlap),
    })

    print("\nPerformance:")
    print(
        pd.DataFrame([
            item for item in all_metrics
            if item["Cutoff_Year"] == split_name
        ])[
            ["Model", "MAE", "RMSE", "R2", "Participant_MAE"]
        ].to_string(index=False)
    )


# ============================================================
# SAVE ALL RESULTS
# ============================================================

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True,
)

metrics_df = pd.DataFrame(all_metrics)

comparisons_df = pd.DataFrame(all_comparisons)

split_df = pd.DataFrame(all_split_details)

predictions_df.to_csv(
    OUTPUT_DIR / "v2_temporal_predictions.csv",
    index=False,
)

metrics_df.to_csv(
    OUTPUT_DIR / "v2_temporal_metrics.csv",
    index=False,
)

comparisons_df.to_csv(
    OUTPUT_DIR / "v2_temporal_bootstrap_comparisons.csv",
    index=False,
)

split_df.to_csv(
    OUTPUT_DIR / "v2_temporal_split_details.csv",
    index=False,
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("TEMPORAL VALIDATION SUMMARY")
print("=" * 70)

print("\nSPLIT DETAILS:")
print(split_df.to_string(index=False))

print("\nMODEL PERFORMANCE:")
print(
    metrics_df[
        [
            "Cutoff_Year",
            "Model",
            "MAE",
            "RMSE",
            "R2",
            "Participant_MAE",
        ]
    ].to_string(index=False)
)

print("\nBOOTSTRAP COMPARISONS:")
print(comparisons_df.to_string(index=False))

print("\nOUTPUT FILES:")
print(OUTPUT_DIR / "v2_temporal_predictions.csv")
print(OUTPUT_DIR / "v2_temporal_metrics.csv")
print(OUTPUT_DIR / "v2_temporal_bootstrap_comparisons.csv")
print(OUTPUT_DIR / "v2_temporal_split_details.csv")

print("\nTEMPORAL VALIDATION COMPLETE.")
