
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = Path("dataset/processed/neuravia_clinical_dataset.csv")

MODEL_DIR = Path("models")
EVALUATION_DIR = Path("evaluation")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "BASELINE_NP3TOT",
    "AGE_YEARS",
    "SEX",
    "NP1RTOT"
]

TARGET = "TARGET_NP3TOT"

RANDOM_STATE = 42


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

print("=" * 65)
print("NEURAVIA - XGBOOST MODEL TRAINING")
print("=" * 65)

df = pd.read_csv(DATA_PATH)

X = df[FEATURES].copy()
y = df[TARGET].copy()

print("\nDataset participants:", len(df))
print("Features:", FEATURES)


# --------------------------------------------------
# 2. TRAIN / TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)

print("\nTRAIN / TEST SPLIT")
print("Training participants:", len(X_train))
print("Testing participants:", len(X_test))


# --------------------------------------------------
# 3. BUILD XGBOOST PIPELINE
# --------------------------------------------------

model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "regressor",
        XGBRegressor(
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
        )
    )
])


# --------------------------------------------------
# 4. FIVE-FOLD CROSS VALIDATION
# --------------------------------------------------

print("\nRUNNING FIVE-FOLD CROSS VALIDATION...")

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

cv_mae = -cross_val_score(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring="neg_mean_absolute_error",
    n_jobs=1
)

print("\nCROSS-VALIDATION RESULTS")
print("Fold MAE:", np.round(cv_mae, 3))
print("Mean CV MAE:", round(cv_mae.mean(), 3))
print("CV MAE standard deviation:", round(cv_mae.std(), 3))


# --------------------------------------------------
# 5. TRAIN FINAL MODEL
# --------------------------------------------------

print("\nTRAINING FINAL MODEL...")

model.fit(X_train, y_train)

print("Training completed.")


# --------------------------------------------------
# 6. TEST SET EVALUATION
# --------------------------------------------------

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n" + "=" * 65)
print("HELD-OUT TEST RESULTS")
print("=" * 65)

print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))
print("R2:", round(r2, 3))


# --------------------------------------------------
# 7. BASELINE PREDICTION BENCHMARK
# --------------------------------------------------

baseline_predictions = X_test["BASELINE_NP3TOT"]

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)

print("\nBASELINE-ONLY BENCHMARK")
print("MAE:", round(baseline_mae, 3))
print("RMSE:", round(baseline_rmse, 3))


# --------------------------------------------------
# 8. SAVE TEST PREDICTIONS
# --------------------------------------------------

results = pd.DataFrame({
    "PATNO": df.loc[X_test.index, "PATNO"].values,
    "FOLLOWUP_MONTH": df.loc[X_test.index, "FOLLOWUP_MONTH"].values,
    "ACTUAL_SCORE": y_test.values,
    "PREDICTED_SCORE": predictions,
    "BASELINE_SCORE": baseline_predictions.values
})

results.to_csv(
    EVALUATION_DIR / "test_predictions.csv",
    index=False
)


# --------------------------------------------------
# 9. SAVE MODEL
# --------------------------------------------------

model_path = MODEL_DIR / "neuravia_xgboost.joblib"

joblib.dump(model, model_path)


# --------------------------------------------------
# 10. SAVE METRICS
# --------------------------------------------------

metrics = {
    "model": "XGBoost Regressor",
    "dataset_size": len(df),
    "training_size": len(X_train),
    "test_size": len(X_test),
    "features": FEATURES,
    "cross_validation_mae_mean": float(cv_mae.mean()),
    "cross_validation_mae_std": float(cv_mae.std()),
    "test_mae": float(mae),
    "test_rmse": float(rmse),
    "test_r2": float(r2),
    "baseline_mae": float(baseline_mae),
    "baseline_rmse": float(baseline_rmse)
}

with open(EVALUATION_DIR / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)


# --------------------------------------------------
# COMPLETE
# --------------------------------------------------

print("\n" + "=" * 65)
print("NEURAVIA MODEL TRAINING COMPLETE")
print("=" * 65)

print("Saved model:", model_path)
print("Saved metrics: evaluation/metrics.json")
print("Saved predictions: evaluation/test_predictions.csv")
