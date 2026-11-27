
from pathlib import Path

import numpy as np
import pandas as pd

from xgboost import XGBRegressor

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, RepeatedKFold
from sklearn.metrics import mean_absolute_error


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = Path("dataset/processed/neuravia_clinical_dataset.csv")
OUTPUT_PATH = Path("evaluation/repeated_cv_results.csv")

FEATURES = [
    "BASELINE_NP3TOT",
    "AGE_YEARS",
    "SEX",
    "NP1RTOT"
]

TARGET = "TARGET_NP3TOT"

RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 10


# --------------------------------------------------
# MODEL
# --------------------------------------------------

def build_model():

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),

        ("regressor", XGBRegressor(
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


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 65)
print("NEURAVIA - REPEATED CROSS VALIDATION")
print("=" * 65)

df = pd.read_csv(DATA_PATH)

X = df[FEATURES]
y = df[TARGET]

print("\nTotal participants:", len(df))


# --------------------------------------------------
# REPRODUCE ORIGINAL TRAIN / TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)

print("Training participants:", len(X_train))
print("Held-out test participants:", len(X_test))

print("\nThe held-out test set will NOT be used in CV.")


# --------------------------------------------------
# REPEATED CROSS VALIDATION
# --------------------------------------------------

cv = RepeatedKFold(
    n_splits=N_SPLITS,
    n_repeats=N_REPEATS,
    random_state=RANDOM_STATE
)

results = []

print("\nRunning repeated cross-validation...")

for fold_number, (train_idx, val_idx) in enumerate(
    cv.split(X_train),
    start=1
):

    X_fold_train = X_train.iloc[train_idx]
    X_fold_val = X_train.iloc[val_idx]

    y_fold_train = y_train.iloc[train_idx]
    y_fold_val = y_train.iloc[val_idx]

    # XGBoost
    model = build_model()

    model.fit(X_fold_train, y_fold_train)

    xgb_predictions = model.predict(X_fold_val)

    xgb_mae = mean_absolute_error(
        y_fold_val,
        xgb_predictions
    )

    # Persistence baseline
    persistence_predictions = (
        X_fold_val["BASELINE_NP3TOT"]
    )

    persistence_mae = mean_absolute_error(
        y_fold_val,
        persistence_predictions
    )

    # Training-fold mean baseline
    mean_predictions = np.full(
        len(y_fold_val),
        y_fold_train.mean()
    )

    mean_mae = mean_absolute_error(
        y_fold_val,
        mean_predictions
    )

    results.append({
        "FOLD": fold_number,
        "XGBOOST_MAE": xgb_mae,
        "PERSISTENCE_MAE": persistence_mae,
        "MEAN_BASELINE_MAE": mean_mae
    })

    if fold_number % 5 == 0:
        print(
            f"Completed {fold_number}/"
            f"{N_SPLITS * N_REPEATS} folds"
        )


# --------------------------------------------------
# RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("REPEATED CROSS VALIDATION RESULTS")
print("=" * 65)

for column in [
    "XGBOOST_MAE",
    "PERSISTENCE_MAE",
    "MEAN_BASELINE_MAE"
]:

    print(f"\n{column}")

    print(
        "Mean:",
        round(results_df[column].mean(), 3)
    )

    print(
        "Standard deviation:",
        round(results_df[column].std(), 3)
    )

    print(
        "Median:",
        round(results_df[column].median(), 3)
    )


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

xgb_wins = (
    results_df["XGBOOST_MAE"]
    < results_df["PERSISTENCE_MAE"]
).sum()

print("\n" + "=" * 65)
print("MODEL COMPARISON")
print("=" * 65)

print(
    "XGBoost beat persistence baseline:",
    f"{xgb_wins}/{len(results_df)} folds"
)

print(
    "Average XGBoost MAE improvement:",
    round(
        results_df["PERSISTENCE_MAE"].mean()
        - results_df["XGBOOST_MAE"].mean(),
        3
    )
)

print(
    "Average XGBoost MAE improvement (%):",
    round(
        100 * (
            results_df["PERSISTENCE_MAE"].mean()
            - results_df["XGBOOST_MAE"].mean()
        ) / results_df["PERSISTENCE_MAE"].mean(),
        2
    )
)


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nSaved:", OUTPUT_PATH)

print("\nVALIDATION COMPLETE")
