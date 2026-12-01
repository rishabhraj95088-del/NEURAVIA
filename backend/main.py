
from fastapi import FastAPI, HTTPException
from backend.auth import router as auth_router
from backend.patient_api import router as patient_router
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict
from typing import Optional
from backend.mri_scan_api import router as mri_scan_router
import os

from backend.database import Base, engine
import backend.models  # Register SQLAlchemy models

from backend.mri_api import router as mri_router
from backend.mri_upload import router as mri_upload_router
from backend.mri_process_api import router as mri_process_router
from backend.neurocon_prediction_api import (
    router as neurocon_prediction_router
)

from src.clinical.prediction_engine import (
    predict_progression,
    load_model,
    SUPPORTED_HORIZONS,
    DEFAULT_MODEL,
)


# ============================================================
# APPLICATION
# ============================================================

app = FastAPI(
    title="NEURAVIA API",
    description=(
        "Longitudinal Parkinson's research prediction API. "
        "Research use only."
    ),
    version="2.0.0",
)

# CORS configuration
# ============================================================
# CORS CONFIGURATION
# ============================================================

production_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv("NEURAVIA_CORS_ORIGINS", "").split(",")
    if origin.strip()
]

allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    *production_origins,
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "Authorization"],
)
# ============================================================
# DATABASE INITIALIZATION
# ============================================================

@app.on_event("startup")
def initialize_database():
    Base.metadata.create_all(bind=engine)

# Register authentication and patient management endpoints
app.include_router(auth_router)
app.include_router(patient_router)

# Register MRI research endpoints
app.include_router(mri_router)
app.include_router(mri_upload_router)
app.include_router(mri_scan_router)
app.include_router(mri_process_router)
app.include_router(neurocon_prediction_router)


# ============================================================
# INPUT SCHEMA
# ============================================================

class PatientInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline_np3tot: float = Field(
        ge=0,
        le=132,
        description="Baseline MDS-UPDRS Part III total score",
    )

    age_at_visit: Optional[float] = Field(
        default=None,
        ge=18,
        le=120,
    )

    disease_duration_months: Optional[float] = Field(
        default=None,
        ge=0,
        le=1200,
    )

    np1rtot: Optional[float] = Field(
        default=None,
        ge=0,
        le=52,
    )

    np2ptot: Optional[float] = Field(
        default=None,
        ge=0,
        le=52,
    )

    np4tot: Optional[float] = Field(
        default=None,
        ge=0,
        le=24,
    )

    mseadlg: Optional[float] = Field(
        default=None,
        ge=0,
        le=100,
    )


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/")
def root():
    return {
        "project": "NEURAVIA",
        "status": "running",
        "version": "2.0.0",
    }


@app.get("/health")
def health():
    try:
        for horizon in SUPPORTED_HORIZONS:
            load_model(horizon, DEFAULT_MODEL)

        return {
            "status": "healthy",
            "model_loaded": True,
            "supported_horizons": list(SUPPORTED_HORIZONS),
            "default_model": DEFAULT_MODEL,
            "version": "2.0.0",
        }

    except Exception:
        return {
            "status": "unhealthy",
            "model_loaded": False,
        }


# ============================================================
# MODEL INFORMATION
# ============================================================

@app.get("/model-info")
def model_info():
    return {
        "project": "NEURAVIA",
        "dataset": "PPMI",
        "algorithm": "Ridge Regression",
        "version": "2.0.0",
        "default_model": DEFAULT_MODEL,
        "prediction_target": (
            "Future MDS-UPDRS Part III motor examination score"
        ),
        "prediction_horizons": {
            "12_months": {
                "training_participants": 448,
                "training_records": 749,
                "mae": 7.343667,
                "rmse": 9.527638,
                "r2": 0.581413,
                "evaluation_note": (
                    "Historical participant-level cross-validation "
                    "metrics; not external validation."
                ),
            },
            "24_months": {
                "training_participants": 106,
                "mae": 8.8290,
                "rmse": 11.0042,
                "r2": 0.2644,
            },
            "36_months": {
                "training_participants": 86,
                "mae": 9.1260,
                "rmse": 11.7029,
                "r2": 0.2686,
            },
        },
        "validation": {
            "method": "Participant-level GroupKFold",
            "outer_folds": 5,
            "inner_folds": 4,
            "independent_external_validation": False,
        },
        "clinical_status": (
            "Research prototype. Not externally validated "
            "or intended for clinical decisions."
        ),
    }


# ============================================================
# PREDICTION ENDPOINT
# ============================================================


@app.post("/predict")
def predict(patient: PatientInput):

    patient_data = {
        "BASELINE_NP3TOT": patient.baseline_np3tot,
        "AGE_AT_VISIT": patient.age_at_visit,
        "DISEASE_DURATION_MONTHS": patient.disease_duration_months,
        "NP1RTOT": patient.np1rtot,
        "NP2PTOT": patient.np2ptot,
        "NP4TOT": patient.np4tot,
        "MSEADLG": patient.mseadlg,
    }

    try:
        # Primary baseline predictions at all three horizons.
        result = predict_progression(patient_data)

        # Experimental enriched predictions at 24 and 36 months.
        enriched_result = predict_progression(
            patient_data,
            model_variants={
                24: "clinical_enriched",
                36: "clinical_enriched",
            },
        )

        enriched_predictions = {
            "24_months": enriched_result["predictions"]["24_months"],
            "36_months": enriched_result["predictions"]["36_months"],
        }

        all_predictions = (
            list(result["predictions"].values())
            + list(enriched_predictions.values())
        )

        for prediction in all_predictions:
            if not prediction["prediction_within_scale"]:
                raise HTTPException(
                    status_code=500,
                    detail="A model produced a prediction outside the MDS-UPDRS Part III score range.",
                )

        return {
            "status": "success",
            **result,
            "clinical_enriched_predictions": enriched_predictions,
            "clinical_inputs": patient_data,
            "limitations": [
                "Research prototype, not a diagnostic tool.",
                "Predictions are not guaranteed individual outcomes.",
                "Not intended for treatment decisions.",
                "Not externally validated.",
                "Prediction horizons are approximate.",
                "Model MAE describes cohort-level validation error, not an individual confidence interval.",
                "Clinical-enriched predictions are experimental comparisons.",
            ],
        }

    except HTTPException:
        raise

    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=422, detail=str(error))

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check backend logs.",
        )
