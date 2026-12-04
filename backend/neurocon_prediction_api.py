
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional
import json
import math

import joblib
import pandas as pd

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field
from sqlalchemy import select, desc
from sqlalchemy.orm import Session

from backend.auth import require_roles
from backend.database import get_db
from backend.models import NeuroConPrediction, User
from backend.patient_api import get_authorized_patient


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "neurocon"

METADATA_PATH = MODEL_DIR / "metadata.json"

router = APIRouter(
    prefix="/neurocon",
    tags=["NeuroCon Prediction"],
)


# --------------------------------------------------
# LOAD MODEL METADATA
# --------------------------------------------------

if not METADATA_PATH.exists():
    raise FileNotFoundError(
        f"NeuroCon metadata not found: {METADATA_PATH}"
    )

with open(METADATA_PATH, "r") as file:
    METADATA = json.load(file)

MRI_FEATURES = METADATA["mri_features"]

if len(MRI_FEATURES) != 32:
    raise RuntimeError("Expected exactly 32 MRI features.")


# --------------------------------------------------
# REQUEST SCHEMA
# --------------------------------------------------

class NeuroConPredictionInput(BaseModel):

    patient_id: int = Field(gt=0)

    model_type: Literal["combined", "mri_only"] = "combined"

    age: Optional[float] = Field(
        default=None,
        gt=0,
        le=120,
    )

    sex: Optional[Literal["M", "F"]] = None

    mri_features: dict[str, float]

    class Config:
        extra = "forbid"


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@lru_cache(maxsize=2)
def load_neurocon_model(model_type: str):

    filenames = {
        "combined": "neurocon_combined.joblib",
        "mri_only": "neurocon_mri_only.joblib",
    }

    if model_type not in filenames:
        raise ValueError("Unsupported NeuroCon model.")

    model_path = MODEL_DIR / filenames[model_type]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact missing: {model_path}"
        )

    return joblib.load(model_path)


# --------------------------------------------------
# PREDICTION ENDPOINT
# --------------------------------------------------

@router.post("/predict")
def predict_neurocon(
    data: NeuroConPredictionInput,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("admin", "doctor")),
):

    # Verify patient access before processing the prediction.
    get_authorized_patient(data.patient_id, current_user, db)

    # Validate MRI feature names.
    received_features = set(data.mri_features.keys())
    expected_features = set(MRI_FEATURES)

    missing = expected_features - received_features
    extra = received_features - expected_features

    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "MRI feature names do not match training schema.",
                "missing_features": sorted(missing),
                "unexpected_features": sorted(extra),
            },
        )

    # Validate numeric values.
    for feature, value in data.mri_features.items():

        if not math.isfinite(value):
            raise HTTPException(
                status_code=422,
                detail=f"Invalid numeric value for {feature}",
            )

    # Load the requested model.
    try:
        model = load_neurocon_model(data.model_type)

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not load NeuroCon model: {exc}",
        )

    # Construct input in the exact training feature order.
    ordered_mri = {
        feature: data.mri_features[feature]
        for feature in MRI_FEATURES
    }

    if data.model_type == "combined":

        if data.age is None or data.sex is None:
            raise HTTPException(
                status_code=422,
                detail=(
                    "The combined model requires both age and sex."
                ),
            )

        input_data = {
            "age": [data.age],
            "sex_M": [1 if data.sex == "M" else 0],
            **{
                feature: [value]
                for feature, value in ordered_mri.items()
            },
        }

        X = pd.DataFrame(input_data)

    else:

        X = pd.DataFrame({
            feature: [value]
            for feature, value in ordered_mri.items()
        })

    # Generate prediction.
    try:
        probabilities = model.predict_proba(X)[0]
        predicted_class = int(model.predict(X)[0])

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {exc}",
        )

    class_probabilities = {
        int(class_label): float(probability)
        for class_label, probability in zip(
            model.classes_,
            probabilities,
        )
    }

    pd_probability = class_probabilities.get(1, 0.0)
    control_probability = class_probabilities.get(0, 0.0)

    predicted_label = (
        "Parkinson's disease"
        if predicted_class == 1
        else "Control"
    )

    saved_prediction = NeuroConPrediction(
        patient_id=data.patient_id,
        requested_by=current_user.id,
        model_type=data.model_type,
        age=data.age if data.model_type == "combined" else None,
        sex=data.sex if data.model_type == "combined" else None,
        mri_features=ordered_mri,
        predicted_class=predicted_class,
        predicted_label=predicted_label,
        pd_probability=float(pd_probability),
        control_probability=float(control_probability),
    )

    db.add(saved_prediction)
    db.commit()
    db.refresh(saved_prediction)

    return {
        "success": True,
        "project": "NEURAVIA",
        "dataset": "NeuroCon",
        "patient_id": data.patient_id,
        "prediction_id": saved_prediction.id,
        "created_at": saved_prediction.created_at.isoformat(),
        "model_type": data.model_type,
        "task": "Cross-sectional PD versus control classification",
        "prediction": {
            "class": predicted_class,
            "label": predicted_label,
            "pd_probability": round(pd_probability, 4),
            "control_probability": round(control_probability, 4),
        },
        "input_summary": {
            "mri_features_received": len(MRI_FEATURES),
            "demographics_used": data.model_type == "combined",
        },
        "research_notice": {
            "research_only": True,
            "externally_validated": False,
            "clinical_diagnosis": False,
            "probabilities_are_calibrated_risks": False,
            "warning": (
                "Experimental cross-sectional classification. "
                "Not intended for clinical diagnosis or treatment decisions."
            ),
        },
    }


# --------------------------------------------------
# PATIENT-SPECIFIC PREDICTION HISTORY
# --------------------------------------------------

@router.get("/patients/{patient_id}/predictions")
def get_patient_neurocon_predictions(
    patient_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("admin", "doctor")),
):
    get_authorized_patient(patient_id, current_user, db)

    predictions = db.scalars(
        select(NeuroConPrediction)
        .where(NeuroConPrediction.patient_id == patient_id)
        .order_by(desc(NeuroConPrediction.created_at))
    ).all()

    return {
        "success": True,
        "patient_id": patient_id,
        "count": len(predictions),
        "predictions": [
            {
                "id": item.id,
                "model_type": item.model_type,
                "predicted_class": item.predicted_class,
                "predicted_label": item.predicted_label,
                "pd_probability": item.pd_probability,
                "control_probability": item.control_probability,
                "created_at": (
                    item.created_at.isoformat()
                    if item.created_at else None
                ),
            }
            for item in predictions
        ],
    }


# --------------------------------------------------
# MODEL INFORMATION ENDPOINT
# --------------------------------------------------

@router.get("/model-info")
def neurocon_model_info():

    return {
        "project": "NEURAVIA",
        "dataset": METADATA["dataset"],
        "task": METADATA["task"],
        "participants": METADATA["participants"],
        "pd_participants": METADATA["pd"],
        "control_participants": METADATA["controls"],
        "mri_feature_count": len(MRI_FEATURES),
        "mri_features": MRI_FEATURES,
        "available_models": [
            "mri_only",
            "combined",
        ],
        "external_validation": False,
        "clinical_use": False,
        "limitations": METADATA["limitations"],
    }
