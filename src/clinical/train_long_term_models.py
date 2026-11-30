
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
# NEURAVIA LONG-TERM PARKINSON'S PROGRESSION MODELS
# 24-month and 36-month prediction
# ============================================================

SEED = 42
OUTER_FOLDS = 5
INNER_FOLDS = 4
ALPHAS = [0.1, 1.0, 10.0, 50.0, 100.0]
BOOTSTRAP_REPEATS = 2000

DATASETS = {
    24: Path(
        "dataset/processed/neuravia_longitudinal_dataset_24m_v1.csv"
    ),
    36: Path(
        "dataset/processed/neuravia_longitudinal_dataset_36m_v1.csv"
    ),
}

OUTPUT_DIR = Path("models/long_term")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FINAL_DIR = Path("models/final")
FINAL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# MODEL
# ============================================================

def make_model(alpha):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=alpha)),
    ])


def get_features(df):
    motor_items = [
        col for col in df.columns
        if col.startswith("BASELINE_NP3")
        and col != "BASELINE_NP3TOT"
    ]

    return {
        "baseline_total": [
            "BASELINE_NP3TOT"
        ],
        "motor_items": motor_items,
    }


# ============================================================
# INNER CROSS-VALIDATION
# ============================================================

def tune_alpha(data, features):

    groups = data["PATNO"].to_numpy()

    splitter = GroupKFold(
        n_splits=INNER_FOLDS
    )

    scores = {}

    for alpha in ALPHAS:

        predictions = []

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

            predictions.extend(
                zip(
                    valid["PATNO"].astype(str),
                    valid["TARGET_NP3TOT"],
                    predicted,
                )
            )

        pred_df = pd.DataFrame(
            predictions,
            columns=[
                "PATNO",
                "ACTUAL",
                "PREDICTED",
            ],
        )

        scores[alpha] = mean_absolute_error(
            pred_df["ACTUAL"],
            pred_df["PREDICTED"],
        )

    best_alpha = min(
        scores,
        key=scores.get,
    )

    return best_alpha


# ============================================================
# BOOTSTRAP CONFIDENCE INTERVAL FOR MAE
# ============================================================

def bootstrap_mae(errors):

    errors = np.asarray(errors, dtype=float)

    if len(errors) == 0:
        raise ValueError("Cannot bootstrap empty errors.")

    rng = np.random.default_rng(SEED)

    sampled = rng.choice(
        errors,
        size=(
            BOOTSTRAP_REPEATS,
            len(errors),
        ),
        replace=True,
    )

    means = sampled.mean(axis=1)

    return [
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    ]


# ============================================================
# HORIZON EVALUATION
# ============================================================

def evaluate_horizon(months, path):

    print("\n" + "=" * 65)
    print(f"NEURAVIA {months}-MONTH MODEL")
    print("=" * 65)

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

    participant_count = df["PATNO"].nunique()

    if participant_count < max(OUTER_FOLDS, INNER_FOLDS):
        raise ValueError(
            "Insufficient participants for cross-validation."
        )

    for column in [
        "BASELINE_NP3TOT",
        "TARGET_NP3TOT",
    ]:
        if not df[column].between(0, 132).all():
            raise ValueError(
                f"Invalid MDS-UPDRS score in {column}."
            )

    feature_sets = get_features(df)

    for name, features in feature_sets.items():
        if not features:
            raise ValueError(
                f"No features available for {name}."
            )

    print("Dataset rows:", len(df))
    print("Unique participants:", participant_count)
    print("Outer folds:", OUTER_FOLDS)
    print("Inner folds:", INNER_FOLDS)

    outer_cv = GroupKFold(
        n_splits=OUTER_FOLDS
    )

    groups = df["PATNO"].to_numpy()

    all_predictions = []

    # --------------------------------------------------------
    # OUTER CROSS-VALIDATION
    # --------------------------------------------------------

    for model_name, features in feature_sets.items():

        print(f"\nEvaluating: {model_name}")

        for fold, (train_idx, test_idx) in enumerate(
            outer_cv.split(df, groups=groups),
            start=1,
        ):

            train = df.iloc[train_idx].copy()
            test = df.iloc[test_idx].copy()

            assert set(
                train["PATNO"]
            ).isdisjoint(
                set(test["PATNO"])
            )

            # Tune alpha using training participants only.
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

            for i in range(len(test)):

                row = test.iloc[i]

                all_predictions.append({
                    "HORIZON_MONTHS": months,
                    "MODEL": model_name,
                    "FOLD": fold,
                    "PATNO": row["PATNO"],
                    "ACTUAL": row["TARGET_NP3TOT"],
                    "PREDICTED": predicted[i],
                    "PERSISTENCE": row["BASELINE_NP3TOT"],
                    "ALPHA": alpha,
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

    for model_name, group in predictions.groupby("MODEL"):

        actual = group["ACTUAL"].to_numpy()
        predicted = group["PREDICTED"].to_numpy()

        errors = np.abs(
            actual - predicted
        )

        ci = bootstrap_mae(errors)

        results.append({
            "HORIZON_MONTHS": months,
            "MODEL": model_name,
            "PARTICIPANTS": group["PATNO"].nunique(),
            "MAE": mean_absolute_error(
                actual,
                predicted,
            ),
            "MAE_CI_LOW": ci[0],
            "MAE_CI_HIGH": ci[1],
            "RMSE": np.sqrt(
                mean_squared_error(
                    actual,
                    predicted,
                )
            ),
            "R2": r2_score(
                actual,
                predicted,
            ),
        })

    # --------------------------------------------------------
    # PERSISTENCE BASELINE
    # Use one copy of each participant, not both model groups.
    # --------------------------------------------------------

    persistence_predictions = predictions[
        predictions["MODEL"] == "baseline_total"
    ].copy()

    persistence_actual = (
        persistence_predictions["ACTUAL"].to_numpy()
    )

    persistence_predicted = (
        persistence_predictions["PERSISTENCE"].to_numpy()
    )

    persistence_errors = np.abs(
        persistence_actual - persistence_predicted
    )

    persistence_ci = bootstrap_mae(
        persistence_errors
    )

    results.append({
        "HORIZON_MONTHS": months,
        "MODEL": "persistence_baseline",
        "PARTICIPANTS": persistence_predictions["PATNO"].nunique(),
        "MAE": mean_absolute_error(
            persistence_actual,
            persistence_predicted,
        ),
        "MAE_CI_LOW": persistence_ci[0],
        "MAE_CI_HIGH": persistence_ci[1],
        "RMSE": np.sqrt(
            mean_squared_error(
                persistence_actual,
                persistence_predicted,
            )
        ),
        "R2": r2_score(
            persistence_actual,
            persistence_predicted,
        ),
    })

    result_df = pd.DataFrame(results)

    # --------------------------------------------------------
    # SAVE OUT-OF-FOLD PREDICTIONS AND METRICS
    # --------------------------------------------------------

    predictions.to_csv(
        OUTPUT_DIR / f"neuravia_{months}m_oof_predictions.csv",
        index=False,
    )

    result_df.to_csv(
        OUTPUT_DIR / f"neuravia_{months}m_metrics.csv",
        index=False,
    )

    # --------------------------------------------------------
    # FINAL CANDIDATE MODELS
    # Train using all available participants after evaluation.
    # --------------------------------------------------------

    final_models = {}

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

        final_models[model_name] = {
            "features": features,
            "alpha": alpha,
            "path": str(final_path),
        }

    metadata_path = (
        OUTPUT_DIR
        / f"neuravia_{months}m_model_metadata.json"
    )

    with open(metadata_path, "w") as f:
        json.dump(
            final_models,
            f,
            indent=2,
        )

    print("\nRESULTS:")
    print(
        result_df.to_string(index=False)
    )

    print("\nSaved predictions and metrics.")
    print("Saved final candidate models.")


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

    print("\n" + "=" * 65)
    print("NEURAVIA LONG-TERM TRAINING COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    main()
