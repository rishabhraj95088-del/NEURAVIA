
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# NEURAVIA ENRICHED LONG-TERM PARKINSON'S MODELS
# 24-month and 36-month progression prediction
# ============================================================

SEED = 42
OUTER_FOLDS = 5
INNER_FOLDS = 4

ALPHAS = [0.1, 1.0, 10.0, 50.0, 100.0]

BOOTSTRAP_REPEATS = 2000

DATASETS = {
    24: Path(
        "dataset/processed/"
        "neuravia_longitudinal_dataset_24m_enriched_v1.csv"
    ),
    36: Path(
        "dataset/processed/"
        "neuravia_longitudinal_dataset_36m_enriched_v1.csv"
    ),
}

OUTPUT_DIR = Path("models/long_term/enriched")
FINAL_DIR = Path("models/final/enriched")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FINAL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FEATURE DEFINITIONS
# ============================================================

CLINICAL_FEATURES = [
    "BASELINE_NP3TOT",
    "AGE_AT_VISIT",
    "DISEASE_DURATION_MONTHS",
    "NP1RTOT",
    "NP2PTOT",
    "NP4TOT",
    "MSEADLG",
]


def get_features(df):

    motor_items = [
        col for col in df.columns
        if col.startswith("BASELINE_NP3")
        and col != "BASELINE_NP3TOT"
    ]

    feature_sets = {
        "baseline_total": [
            "BASELINE_NP3TOT"
        ],

        "clinical_enriched": CLINICAL_FEATURES,

        "motor_items": motor_items,
    }

    for name, features in feature_sets.items():

        missing = set(features) - set(df.columns)

        if missing:
            raise ValueError(
                f"{name}: missing features {sorted(missing)}"
            )

        if not features:
            raise ValueError(
                f"No features available for {name}"
            )

    if len(motor_items) != 33:
        raise ValueError(
            f"Expected 33 individual motor items, "
            f"found {len(motor_items)}"
        )

    return feature_sets


# ============================================================
# MODEL PIPELINE
# ============================================================

def make_model(alpha):

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "scaler",
            StandardScaler(),
        ),
        (
            "model",
            Ridge(alpha=alpha),
        ),
    ])


# ============================================================
# INNER CROSS-VALIDATION
# SELECT OPTIMAL RIDGE ALPHA
# ============================================================

def tune_alpha(data, features):

    groups = data["PATNO"].to_numpy()

    splitter = GroupKFold(
        n_splits=INNER_FOLDS
    )

    scores = {}

    for alpha in ALPHAS:

        actual_all = []
        predicted_all = []

        for train_idx, valid_idx in splitter.split(
            data,
            groups=groups,
        ):

            train = data.iloc[train_idx]
            valid = data.iloc[valid_idx]

            model = make_model(alpha)

            model.fit(
                train[features],
                train["TARGET_NP3TOT"],
            )

            predicted = model.predict(
                valid[features]
            )

            actual_all.extend(
                valid["TARGET_NP3TOT"].to_numpy()
            )

            predicted_all.extend(predicted)

        scores[alpha] = mean_absolute_error(
            actual_all,
            predicted_all,
        )

    best_alpha = min(
        scores,
        key=scores.get,
    )

    return best_alpha


# ============================================================
# BOOTSTRAP CONFIDENCE INTERVAL
# ============================================================

def bootstrap_interval(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    if len(values) == 0:
        raise ValueError(
            "Cannot bootstrap empty values."
        )

    rng = np.random.default_rng(SEED)

    sampled = rng.choice(
        values,
        size=(
            BOOTSTRAP_REPEATS,
            len(values),
        ),
        replace=True,
    )

    means = sampled.mean(axis=1)

    return [
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    ]


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = np.abs(
        actual - predicted
    )

    ci = bootstrap_interval(errors)

    return {
        "PARTICIPANTS": len(actual),

        "MAE": float(
            mean_absolute_error(
                actual,
                predicted,
            )
        ),

        "MAE_CI_LOW": ci[0],
        "MAE_CI_HIGH": ci[1],

        "RMSE": float(
            np.sqrt(
                mean_squared_error(
                    actual,
                    predicted,
                )
            )
        ),

        "R2": float(
            r2_score(
                actual,
                predicted,
            )
        ),
    }


# ============================================================
# PAIRED PARTICIPANT-LEVEL MODEL COMPARISON
# ============================================================

def paired_comparison(
    predictions,
    reference,
    candidate,
):

    ref = predictions[
        predictions["MODEL"] == reference
    ][
        ["PATNO", "ACTUAL", "PREDICTED"]
    ].copy()

    cand = predictions[
        predictions["MODEL"] == candidate
    ][
        ["PATNO", "ACTUAL", "PREDICTED"]
    ].copy()

    merged = ref.merge(
        cand,
        on="PATNO",
        suffixes=(
            "_REFERENCE",
            "_CANDIDATE",
        ),
        validate="one_to_one",
    )

    if (
        len(merged) != len(ref)
        or len(merged) != len(cand)
    ):
        raise ValueError(
            "Participant mismatch in paired comparison."
        )

    if not np.allclose(
        merged["ACTUAL_REFERENCE"],
        merged["ACTUAL_CANDIDATE"],
    ):
        raise ValueError(
            "Actual target values do not match."
        )

    reference_errors = np.abs(
        merged["ACTUAL_REFERENCE"]
        - merged["PREDICTED_REFERENCE"]
    )

    candidate_errors = np.abs(
        merged["ACTUAL_CANDIDATE"]
        - merged["PREDICTED_CANDIDATE"]
    )

    # Negative difference means candidate is better.
    differences = (
        candidate_errors - reference_errors
    )

    ci = bootstrap_interval(differences)

    return {
        "REFERENCE_MODEL": reference,

        "CANDIDATE_MODEL": candidate,

        "PARTICIPANTS": len(merged),

        "REFERENCE_MAE": float(
            reference_errors.mean()
        ),

        "CANDIDATE_MAE": float(
            candidate_errors.mean()
        ),

        "MAE_DIFFERENCE": float(
            differences.mean()
        ),

        "DIFFERENCE_CI_LOW": ci[0],

        "DIFFERENCE_CI_HIGH": ci[1],
    }


# ============================================================
# HORIZON EVALUATION
# ============================================================

def evaluate_horizon(months, path):

    print("\n" + "=" * 70)
    print(
        f"NEURAVIA ENRICHED {months}-MONTH TRAINING"
    )
    print("=" * 70)

    df = pd.read_csv(path)

    df["PATNO"] = df["PATNO"].astype(str)

    required = [
        "PATNO",
        "BASELINE_NP3TOT",
        "TARGET_NP3TOT",
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    df = df.dropna(
        subset=required
    ).reset_index(drop=True)

    if df["PATNO"].duplicated().any():
        raise ValueError(
            "Duplicate participants detected."
        )

    for column in [
        "BASELINE_NP3TOT",
        "TARGET_NP3TOT",
    ]:

        if not df[column].between(0, 132).all():
            raise ValueError(
                f"Invalid MDS-UPDRS score: {column}"
            )

    feature_sets = get_features(df)

    participant_count = df["PATNO"].nunique()

    if participant_count < max(
        OUTER_FOLDS,
        INNER_FOLDS,
    ):
        raise ValueError(
            "Insufficient participants for cross-validation."
        )

    print("Dataset:", path)
    print("Participants:", participant_count)
    print("Outer folds:", OUTER_FOLDS)
    print("Inner folds:", INNER_FOLDS)

    print("\nFeature counts:")

    for name, features in feature_sets.items():
        print(
            f"  {name}: {len(features)}"
        )

    groups = df["PATNO"].to_numpy()

    outer_cv = GroupKFold(
        n_splits=OUTER_FOLDS
    )

    # Identical outer folds for every model.
    splits = list(
        outer_cv.split(
            df,
            groups=groups,
        )
    )

    all_predictions = []

    # --------------------------------------------------------
    # OUTER CROSS-VALIDATION
    # --------------------------------------------------------

    for model_name, features in feature_sets.items():

        print(
            f"\nEvaluating: {model_name}"
        )

        for fold, (
            train_idx,
            test_idx,
        ) in enumerate(
            splits,
            start=1,
        ):

            train = df.iloc[
                train_idx
            ].copy()

            test = df.iloc[
                test_idx
            ].copy()

            # Verify participant separation.
            assert set(
                train["PATNO"]
            ).isdisjoint(
                set(test["PATNO"])
            )

            # Hyperparameter selection uses training
            # participants only.
            alpha = tune_alpha(
                train,
                features,
            )

            model = make_model(alpha)

            model.fit(
                train[features],
                train["TARGET_NP3TOT"],
            )

            predicted = model.predict(
                test[features]
            )

            for i, (_, row) in enumerate(
                test.iterrows()
            ):

                all_predictions.append({

                    "HORIZON_MONTHS": months,

                    "MODEL": model_name,

                    "FOLD": fold,

                    "PATNO": row["PATNO"],

                    "ACTUAL": float(
                        row["TARGET_NP3TOT"]
                    ),

                    "PREDICTED": float(
                        predicted[i]
                    ),

                    "PERSISTENCE": float(
                        row["BASELINE_NP3TOT"]
                    ),

                    "ALPHA": float(alpha),
                })

            print(
                f"Fold {fold}: "
                f"alpha={alpha}, "
                f"participants={len(test)}"
            )

    predictions = pd.DataFrame(
        all_predictions
    )

    # --------------------------------------------------------
    # MODEL METRICS
    # --------------------------------------------------------

    results = []

    for model_name, group in predictions.groupby(
        "MODEL"
    ):

        actual = group["ACTUAL"].to_numpy()

        predicted = group["PREDICTED"].to_numpy()

        metrics = calculate_metrics(
            actual,
            predicted,
        )

        results.append({

            "HORIZON_MONTHS": months,

            "MODEL": model_name,

            **metrics,
        })

    # --------------------------------------------------------
    # PERSISTENCE BASELINE
    # --------------------------------------------------------

    baseline_predictions = predictions[
        predictions["MODEL"] == "baseline_total"
    ].copy()

    persistence_metrics = calculate_metrics(
        baseline_predictions["ACTUAL"].to_numpy(),

        baseline_predictions["PERSISTENCE"].to_numpy(),
    )

    results.append({

        "HORIZON_MONTHS": months,

        "MODEL": "persistence_baseline",

        **persistence_metrics,
    })

    result_df = pd.DataFrame(results)

    # --------------------------------------------------------
    # PAIRED COMPARISONS
    # --------------------------------------------------------

    comparisons = []

    for candidate in [
        "clinical_enriched",
        "motor_items",
    ]:

        comparison = paired_comparison(
            predictions,
            "baseline_total",
            candidate,
        )

        comparisons.append(comparison)

    comparison_df = pd.DataFrame(
        comparisons
    )

    # --------------------------------------------------------
    # SAVE EVALUATION RESULTS
    # --------------------------------------------------------

    predictions.to_csv(
        OUTPUT_DIR
        / f"neuravia_{months}m_enriched_oof_predictions.csv",
        index=False,
    )

    result_df.to_csv(
        OUTPUT_DIR
        / f"neuravia_{months}m_enriched_metrics.csv",
        index=False,
    )

    comparison_df.to_csv(
        OUTPUT_DIR
        / f"neuravia_{months}m_paired_comparisons.csv",
        index=False,
    )

    # --------------------------------------------------------
    # FINAL MODELS
    # Train using all available participants.
    # These are deployment candidates, not evaluation models.
    # --------------------------------------------------------

    final_metadata = {}

    for model_name, features in feature_sets.items():

        alpha = tune_alpha(
            df,
            features,
        )

        model = make_model(alpha)

        model.fit(
            df[features],
            df["TARGET_NP3TOT"],
        )

        final_path = (
            FINAL_DIR
            / f"neuravia_{months}m_{model_name}.joblib"
        )

        joblib.dump(
            model,
            final_path,
        )

        final_metadata[model_name] = {

            "features": features,

            "alpha": float(alpha),

            "participants": int(
                participant_count
            ),

            "horizon_months": months,

            "target": "TARGET_NP3TOT",

            "algorithm": "Ridge Regression",

            "path": str(final_path),
        }

    metadata_path = (
        OUTPUT_DIR
        / f"neuravia_{months}m_enriched_metadata.json"
    )

    with open(
        metadata_path,
        "w",
    ) as file:

        json.dump(
            final_metadata,
            file,
            indent=2,
        )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("MODEL PERFORMANCE")
    print("-" * 70)

    print(
        result_df.round(4).to_string(
            index=False
        )
    )

    print("\n" + "-" * 70)
    print("PAIRED MODEL COMPARISONS")
    print("-" * 70)

    print(
        comparison_df.round(4).to_string(
            index=False
        )
    )

    print("\nSaved files:")
    print(
        OUTPUT_DIR
        / f"neuravia_{months}m_enriched_oof_predictions.csv"
    )

    print(
        OUTPUT_DIR
        / f"neuravia_{months}m_enriched_metrics.csv"
    )

    print(
        OUTPUT_DIR
        / f"neuravia_{months}m_paired_comparisons.csv"
    )

    print("Final models saved:", FINAL_DIR)


# ============================================================
# MAIN
# ============================================================

def main():

    for months, path in DATASETS.items():

        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        evaluate_horizon(
            months,
            path,
        )

    print("\n" + "=" * 70)
    print("NEURAVIA ENRICHED TRAINING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
