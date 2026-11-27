
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional

from src.prediction_engine import predict_future_score, load_model


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

app = FastAPI(
    title="NEURAVIA API",
    description="Clinical Parkinson's research prediction API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# --------------------------------------------------
# INPUT SCHEMA
# --------------------------------------------------

class PatientInput(BaseModel):
    baseline_np3tot: float = Field(
        ge=0,
        le=132,
        description="Baseline MDS-UPDRS Part III score"
    )

    np2ptot: Optional[float] = Field(
        default=None,
        ge=0,
        le=52,
        description="Baseline MDS-UPDRS Part II score; optional"
    )


# --------------------------------------------------
# ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "project": "NEURAVIA",
        "status": "running",
        "version": "1.0.0"
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health():
    try:
        load_model()

        return {
            "status": "healthy",
            "model_loaded": True,
            "model_version": "1.0"
        }

    except Exception:
        return {
            "status": "unhealthy",
            "model_loaded": False
        }


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

@app.get("/model-info")
def model_info():
    return {
        "project": "NEURAVIA",
        "dataset": "PPMI",
        "training_records": 749,
        "training_participants": 448,
        "algorithm": "Ridge Regression",
        "model_version": "1.0",
        "features": [
            "BASELINE_NP3TOT",
            "NP2PTOT"
        ],
        "prediction_target": "Future MDS-UPDRS Part III score",
        "prediction_horizon": "Approximately 12 months",
        "validation": {
            "method": "Nested participant-level cross-validation",
            "outer_folds": 5,
            "participant_mae": 7.343667,
            "pooled_mae": 7.305881,
            "rmse": 9.527638,
            "r2": 0.581413
        },
        "clinical_status": (
            "Research prototype; not clinically validated "
            "for individual clinical decisions."
        )
    }


# --------------------------------------------------
# CLINICAL PREDICTION
# --------------------------------------------------

@app.post("/predict")
def predict(patient: PatientInput):

    try:
        result = predict_future_score(
            baseline_np3tot=patient.baseline_np3tot,
            np2ptot=patient.np2ptot
        )

        return {
            "status": "success",
            **result,
            "limitations": [
                "Research prototype, not a diagnostic tool.",
                "Predictions are not guaranteed individual outcomes.",
                "Not intended for treatment decisions.",
                "Performance varies across individuals."
            ]
        }

    except ValueError as error:
        from fastapi import HTTPException
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception:
        from fastapi import HTTPException
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check the backend logs."
        )
