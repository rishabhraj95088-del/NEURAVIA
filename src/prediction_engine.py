from pathlib import Path

import joblib
from functools import lru_cache
import numpy as np
import pandas as pd


# Resolve model path relative to the project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "final" / "neuravia_final_model.joblib"

FEATURES = ["BASELINE_NP3TOT", "NP2PTOT"]


@lru_cache(maxsize=1)
def load_model():
    """Load the trained NEURAVIA clinical prediction model."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    return joblib.load(MODEL_PATH)


def predict_future_score(baseline_np3tot, np2ptot=None):
    """
    Predict approximately 12-month future MDS-UPDRS Part III score.

    NP2PTOT may be None when unavailable. The trained pipeline
    handles missing values using its fitted median imputer.
    """

    # Validate baseline score
    try:
        baseline = float(baseline_np3tot)
    except (TypeError, ValueError):
        raise ValueError("Baseline Part III score must be numeric.")

    if not np.isfinite(baseline):
        raise ValueError("Baseline Part III score must be finite.")

    if not 0 <= baseline <= 132:
        raise ValueError("Baseline Part III score must be between 0 and 132.")

    # Validate optional Part II score
    if np2ptot is None:
        part_ii = np.nan
    else:
        try:
            part_ii = float(np2ptot)
        except (TypeError, ValueError):
            raise ValueError("Part II score must be numeric or None.")

        if not np.isfinite(part_ii):
            raise ValueError("Part II score must be finite or None.")

        if not 0 <= part_ii <= 52:
            raise ValueError("Part II score must be between 0 and 52.")

    # Preserve the exact training feature names and order
    input_data = pd.DataFrame(
        [[baseline, part_ii]],
        columns=FEATURES
    )

    model = load_model()
    prediction = float(model.predict(input_data)[0])

    return {
        "baseline_np3tot": baseline,
        "np2ptot": None if np.isnan(part_ii) else part_ii,
        "predicted_future_np3tot": prediction,
        "estimated_score_difference": prediction - baseline,
        "prediction_horizon": "Approximately 12 months",
        "model_version": "1.0"
    }


if __name__ == "__main__":
    result = predict_future_score(
        baseline_np3tot=36,
        np2ptot=6
    )

    print("\nNEURAVIA PREDICTION ENGINE TEST")
    print("--------------------------------")
    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nPrediction engine working successfully!")
