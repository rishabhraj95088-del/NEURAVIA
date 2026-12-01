
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ============================================================
# NEURAVIA PREDICTION ENGINE
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models" / "final" / "enriched"

SUPPORTED_HORIZONS = (12, 24, 36)

# Default deployment configuration.
DEFAULT_MODEL = "baseline_total"

# Evaluated alternatives retained for experimentation.
MODEL_CONFIG = {
    12: {
        "baseline_total": {
            "path": PROJECT_ROOT / "models" / "final" / "neuravia_final_model.joblib",
            "features": [
                "BASELINE_NP3TOT",
                "NP2PTOT",
            ],
            "evaluation_mae": 7.343667,
            "participants": 448,
        },
    },

    24: {
        "baseline_total": {
            "path": MODEL_DIR / "neuravia_24m_baseline_total.joblib",
            "features": ["BASELINE_NP3TOT"],
            "evaluation_mae": 8.8290,
            "participants": 106,
        },
        "clinical_enriched": {
            "path": MODEL_DIR / "neuravia_24m_clinical_enriched.joblib",
            "features": [
                "BASELINE_NP3TOT",
                "AGE_AT_VISIT",
                "DISEASE_DURATION_MONTHS",
                "NP1RTOT",
                "NP2PTOT",
                "NP4TOT",
                "MSEADLG",
            ],
            "evaluation_mae": 8.9572,
            "participants": 106,
        },
    },

    36: {
        "baseline_total": {
            "path": MODEL_DIR / "neuravia_36m_baseline_total.joblib",
            "features": ["BASELINE_NP3TOT"],
            "evaluation_mae": 9.1260,
            "participants": 86,
        },
        "clinical_enriched": {
            "path": MODEL_DIR / "neuravia_36m_clinical_enriched.joblib",
            "features": [
                "BASELINE_NP3TOT",
                "AGE_AT_VISIT",
                "DISEASE_DURATION_MONTHS",
                "NP1RTOT",
                "NP2PTOT",
                "NP4TOT",
                "MSEADLG",
            ],
            "evaluation_mae": 9.0287,
            "participants": 86,
        },
    },
}

# Cache loaded models within the running Python process.
_MODEL_CACHE = {}


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(horizon, model_variant=DEFAULT_MODEL):

    if horizon not in SUPPORTED_HORIZONS:
        raise ValueError(
            f"Unsupported prediction horizon: {horizon}"
        )

    if model_variant not in MODEL_CONFIG[horizon]:
        raise ValueError(
            f"Unknown model variant: {model_variant}"
        )

    config = MODEL_CONFIG[horizon][model_variant]
    model_path = config["path"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    cache_key = (horizon, model_variant)

    if cache_key not in _MODEL_CACHE:
        _MODEL_CACHE[cache_key] = joblib.load(model_path)

    return _MODEL_CACHE[cache_key]


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_patient_data(patient_data):

    if not isinstance(patient_data, dict):
        raise TypeError(
            "Patient data must be provided as a dictionary."
        )

    if "BASELINE_NP3TOT" not in patient_data:
        raise ValueError(
            "BASELINE_NP3TOT is required."
        )

    baseline = patient_data["BASELINE_NP3TOT"]

    try:
        baseline = float(baseline)
    except (TypeError, ValueError):
        raise ValueError(
            "BASELINE_NP3TOT must be numeric."
        )

    if not np.isfinite(baseline):
        raise ValueError(
            "BASELINE_NP3TOT must be finite."
        )

    if not 0 <= baseline <= 132:
        raise ValueError(
            "MDS-UPDRS Part III total must be between 0 and 132."
        )

    patient_data = dict(patient_data)
    patient_data["BASELINE_NP3TOT"] = baseline

    return patient_data


# ============================================================
# PREDICTION
# ============================================================

def predict_horizon(
    patient_data,
    horizon,
    model_variant=DEFAULT_MODEL,
):

    patient_data = validate_patient_data(patient_data)

    config = MODEL_CONFIG[horizon][model_variant]

    model = load_model(
        horizon,
        model_variant,
    )

    # Preserve the exact feature order used during training.
    row = {}

    for feature in config["features"]:

        value = patient_data.get(feature)

        if value is None:
            value = np.nan

        if feature == "BASELINE_NP3TOT":
            row[feature] = patient_data[feature]
            continue

        if pd.isna(value):
            row[feature] = np.nan
            continue

        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"{feature} must be numeric or None."
            )

        if not np.isfinite(value):
            raise ValueError(
                f"{feature} must be finite or None."
            )

        row[feature] = value

    input_df = pd.DataFrame(
        [row],
        columns=config["features"],
    )

    prediction = float(
        model.predict(input_df)[0]
    )

    return {
        "horizon_months": horizon,
        "predicted_score": round(prediction, 2),
        "baseline_score": patient_data["BASELINE_NP3TOT"],
        "predicted_change": round(
            prediction - patient_data["BASELINE_NP3TOT"],
            2,
        ),
        "model": model_variant,
        "algorithm": "Ridge Regression",
        "evaluation_mae": config["evaluation_mae"],
        "training_participants": config["participants"],
        "score_scale": "MDS-UPDRS Part III (0-132)",
        "prediction_within_scale": 0 <= prediction <= 132,
        "clinical_validation": "Not externally validated",
    }


# ============================================================
# COMPLETE PROGRESSION PREDICTION
# ============================================================

def predict_progression(
    patient_data,
    model_variants=None,
):

    patient_data = validate_patient_data(patient_data)

    if model_variants is None:
        model_variants = {
            12: DEFAULT_MODEL,
            24: DEFAULT_MODEL,
            36: DEFAULT_MODEL,
        }

    results = {
        "project": "NEURAVIA",
        "target": "Future MDS-UPDRS Part III total score",
        "baseline_score": patient_data["BASELINE_NP3TOT"],
        "predictions": {},
        "disclaimer": (
            "Research predictions only. "
            "Not a diagnosis or clinically validated prognosis."
        ),
    }

    for horizon in SUPPORTED_HORIZONS:

        variant = model_variants.get(
            horizon,
            DEFAULT_MODEL,
        )

        results["predictions"][f"{horizon}_months"] = (
            predict_horizon(
                patient_data,
                horizon,
                variant,
            )
        )

    return results


# ============================================================
# QUICK TEST
# ============================================================

def main():

    # Synthetic demonstration input.
    # Replace with actual baseline assessment values
    # when integrating with the application.

    sample_patient = {
        "BASELINE_NP3TOT": 25,
    }

    results = predict_progression(
        sample_patient
    )

    print("\n" + "=" * 60)
    print("NEURAVIA PREDICTION ENGINE")
    print("=" * 60)

    print(
        pd.Series(results["predictions"])
        .to_string()
    )

    print("\nFULL OUTPUT:")

    import json

    print(
        json.dumps(
            results,
            indent=4,
        )
    )


if __name__ == "__main__":
    main()
