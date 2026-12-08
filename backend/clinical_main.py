
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict
from typing import Optional
from backend.database import Base, engine
from backend.auth import router as auth_router
from backend.patient_api import router as patient_router
import backend.models  # Register SQLAlchemy models

from src.clinical.prediction_engine import (
    predict_progression,
    load_model,
    SUPPORTED_HORIZONS,
    DEFAULT_MODEL,
)

# NeuroCon classifier API
from backend.neurocon_prediction_api import (
    router as neurocon_prediction_router,
)

# MRI upload, processing, results, and worker APIs
from backend.mri_upload import router as mri_upload_router
from backend.mri_process_api import router as mri_process_router
from backend.mri_scan_api import router as mri_scan_router
from backend.mri_worker_api import router as mri_worker_router


app = FastAPI(
    title="NEURAVIA Clinical Prediction API",
    description="Research-only Parkinson's progression prediction API.",
    version="2.1.0",
)
@app.on_event("startup")
def initialize_database():
    Base.metadata.create_all(bind=engine)


# --------------------------------------------------
# CORS CONFIGURATION
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://neauravia.netlify.app",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)


# --------------------------------------------------
# REGISTER API ROUTERS
# --------------------------------------------------

app.include_router(auth_router)
app.include_router(patient_router)
app.include_router(neurocon_prediction_router)
app.include_router(mri_upload_router)
app.include_router(mri_process_router)
app.include_router(mri_scan_router)
app.include_router(mri_worker_router)


# --------------------------------------------------
# CLINICAL PROGRESSION REQUEST SCHEMA
# --------------------------------------------------

class PatientInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline_np3tot: float = Field(ge=0, le=132)
    age_at_visit: Optional[float] = Field(default=None, ge=18, le=120)
    disease_duration_months: Optional[float] = Field(default=None, ge=0, le=1200)
    np1rtot: Optional[float] = Field(default=None, ge=0, le=52)
    np2ptot: Optional[float] = Field(default=None, ge=0, le=52)
    np4tot: Optional[float] = Field(default=None, ge=0, le=24)
    mseadlg: Optional[float] = Field(default=None, ge=0, le=100)


# --------------------------------------------------
# ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "project": "NEURAVIA",
        "status": "running",
        "version": "2.1.0",
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health():
    try:
        for horizon in SUPPORTED_HORIZONS:
            load_model(horizon, DEFAULT_MODEL)

        return {
            "status": "healthy",
            "model_loaded": True,
            "supported_horizons": list(SUPPORTED_HORIZONS),
        }

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Models unavailable",
        )


# --------------------------------------------------
# CLINICAL MODEL INFORMATION
# --------------------------------------------------

@app.get("/model-info")
def model_info():
    return {
        "project": "NEURAVIA",
        "algorithm": "Ridge Regression",
        "prediction_horizons": [24, 36],
        "validation": "Participant-level GroupKFold",
        "external_validation": False,
        "clinical_status": "Research prototype, not for clinical decisions.",
    }


# --------------------------------------------------
# CLINICAL PROGRESSION PREDICTION
# --------------------------------------------------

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
        result = predict_progression(patient_data)

        for item in result["predictions"].values():
            if not item["prediction_within_scale"]:
                raise HTTPException(
                    status_code=500,
                    detail="Prediction outside valid score range.",
                )

        return {
            "status": "success",
            **result,
            "limitations": [
                "Research prototype, not a diagnostic tool.",
                "Not externally validated.",
                "Predictions are not guaranteed individual outcomes.",
                "MAE is not an individual confidence interval.",
            ],
        }

    except HTTPException:
        raise

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        )
