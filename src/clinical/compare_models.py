
from pathlib import Path

import numpy as np
import pandas as pd

from xgboost import XGBRegressor

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, RepeatedKFold
from sklearn.metrics import mean_absolute_error


DATA_PATH = Path("dataset/processed/neuravia_clinical_dataset.csv")
OUTPUT_PATH = Path("evaluation/model_comparison_cv.csv")

FEATURES = [
    "BASELINE_NP3TOT",
    "AGE_YEARS",
    "SEX",
    "NP1RTOT"
]

TARGET = "TARGET_NP3TOT"

RANDOM_STATE = 42


def build_xgboost():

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


def build_ridge():

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("regressor", Ridge(alpha=1.0))
    ])


# Load dataset
df = pd.read_csv(DATA_PATH)

X = df[FEATURES].copy()
y = df[TARGET].copy()

# Reproduce original split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)

print("=" * 65)
print("NEURAVIA - MODEL COMPARISON")
print("=" * 65)

print("Total participants:", len(df))
print("Training participants:", len(X_train))
print("Held-out test participants:", len(X_test))
print("Test set remains untouched.")


# Repeated CV
cv = RepeatedKFold(
    n_splits=5,
    n_repeats=10,
    random_state=RANDOM_STATE
)

results = []

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X_train),
    start=1
):

    X_tr = X_train.iloc[train_idx]
    X_val = X_train.iloc[val_idx]

    y_tr = y_train.iloc[train_idx]
    y_val = y_train.iloc[val_idx]

    # 1. Persistence benchmark
    persistence_pred = X_val["BASELINE_NP3TOT"]

    persistence_mae = mean_absolute_error(
        y_val,
        persistence_pred
    )

    # 2. Mean benchmark
    mean_pred = np.full(len(y_val), y_tr.mean())

    mean_mae = mean_absolute_error(y_val, mean_pred)

    # 3. XGBoost direct prediction
    xgb = build_xgboost()
    xgb.fit(X_tr, y_tr)

    xgb_pred = xgb.predict(X_val)

    xgb_mae = mean_absolute_error(y_val, xgb_pred)

    # 4. Ridge direct prediction
    ridge_direct = build_ridge()
    ridge_direct.fit(X_tr, y_tr)

    ridge_direct_pred = ridge_direct.predict(X_val)

    ridge_direct_mae = mean_absolute_error(
        y_val,
        ridge_direct_pred
    )

    # 5. Ridge predicts change from baseline
    y_tr_change = (
        y_tr - X_tr["BASELINE_NP3TOT"]
    )

    ridge_change = build_ridge()

    ridge_change.fit(X_tr, y_tr_change)

    predicted_change = ridge_change.predict(X_val)

    ridge_change_pred = (
        X_val["BASELINE_NP3TOT"] + predicted_change
    )

    ridge_change_mae = mean_absolute_error(
        y_val,
        ridge_change_pred
    )

    results.append({
        "FOLD": fold,
        "PERSISTENCE_MAE": persistence_mae,
        "MEAN_MAE": mean_mae,
        "XGBOOST_DIRECT_MAE": xgb_mae,
        "RIDGE_DIRECT_MAE": ridge_direct_mae,
        "RIDGE_CHANGE_MAE": ridge_change_mae
    })

    if fold % 5 == 0:
        print(f"Completed {fold}/50 folds")


# Results
results_df = pd.DataFrame(results)

models = [
    "PERSISTENCE_MAE",
    "MEAN_MAE",
    "XGBOOST_DIRECT_MAE",
    "RIDGE_DIRECT_MAE",
    "RIDGE_CHANGE_MAE"
]

print("\n" + "=" * 65)
print("MODEL PERFORMANCE")
print("=" * 65)

for model_name in models:

    print("\n", model_name)

    print(
        "Mean MAE:",
        round(results_df[model_name].mean(), 3)
    )

    print(
        "Std MAE:",
        round(results_df[model_name].std(), 3)
    )

    print(
        "Median MAE:",
        round(results_df[model_name].median(), 3)
    )

print("\n" + "=" * 65)
print("COMPARISON AGAINST PERSISTENCE")
print("=" * 65)

for model_name in models[1:]:

    wins = (
        results_df[model_name]
        < results_df["PERSISTENCE_MAE"]
    ).sum()

    improvement = (
        results_df["PERSISTENCE_MAE"].mean()
        - results_df[model_name].mean()
    )

    print(
        f"{model_name}: "
        f"{wins}/50 wins, "
        f"MAE improvement = {improvement:.3f}"

    )


OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(OUTPUT_PATH, index=False)

print("\nSaved:", OUTPUT_PATH)
print("MODEL COMPARISON COMPLETE")
