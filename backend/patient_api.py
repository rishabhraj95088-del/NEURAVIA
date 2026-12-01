from datetime import date, datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.auth import get_current_user, require_roles
from backend.database import get_db
from backend.models import (
    PatientProfile,
    ClinicalAssessment,
    User,
    AuditLog,
)

from src.clinical.prediction_engine import predict_progression


router = APIRouter(prefix="/patients", tags=["Patient Management"])


class PatientCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    full_name: str = Field(min_length=2, max_length=150)
    date_of_birth: date | None = None
    age: float | None = Field(default=None, ge=18, le=120)
    gender: str | None = Field(default=None, max_length=40)
    occupation: str | None = Field(default=None, max_length=150)
    contact_number: str | None = Field(default=None, max_length=30)
    assigned_doctor_id: int | None = Field(default=None, gt=0)


def calculate_age(dob: date) -> int:
    today = date.today()
    return today.year - dob.year - (
        (today.month, today.day) < (dob.month, dob.day)
    )


def patient_response(patient: PatientProfile):
    return {
        "id": patient.id,
        "patient_code": patient.patient_code,
        "full_name": patient.full_name,
        "user_id": patient.user_id,
        "date_of_birth": (
            patient.date_of_birth.isoformat()
            if patient.date_of_birth else None
        ),
        "age_at_registration": patient.age_at_registration,
        "gender": patient.gender,
        "occupation": patient.occupation,
        "contact_number": patient.contact_number,
        "assigned_doctor_id": patient.assigned_doctor_id,
        "created_at": (
            patient.created_at.isoformat()
            if patient.created_at else None
        ),
    }


@router.post("", status_code=status.HTTP_201_CREATED)
def create_patient(
    data: PatientCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("admin", "doctor")),
):
    full_name = data.full_name.strip()

    if len(full_name) < 2:
        raise HTTPException(
            status_code=422,
            detail="Patient name must contain at least 2 characters.",
        )

    if data.date_of_birth and data.date_of_birth > date.today():
        raise HTTPException(
            status_code=422,
            detail="Date of birth cannot be in the future.",
        )

    if data.date_of_birth:
        age = calculate_age(data.date_of_birth)

        if age < 18:
            raise HTTPException(
                status_code=422,
                detail="Patient must be at least 18 years old.",
            )
    else:
        age = data.age

    if current_user.role == "doctor":
        assigned_doctor_id = current_user.id
    else:
        assigned_doctor_id = data.assigned_doctor_id

        if assigned_doctor_id is not None:
            doctor = db.get(User, assigned_doctor_id)

            if (
                doctor is None
                or doctor.role != "doctor"
                or not doctor.is_active
                or doctor.account_status != "active"
            ):
                raise HTTPException(
                    status_code=422,
                    detail="Selected doctor does not have an active doctor account.",
                )

    patient = PatientProfile(
        full_name=full_name,
        patient_code=f"NVR-{date.today():%Y%m%d}-{uuid4().hex[:8].upper()}",
        user_id=None,
        date_of_birth=data.date_of_birth,
        age_at_registration=age,
        gender=data.gender.strip() if data.gender else None,
        occupation=data.occupation.strip() if data.occupation else None,
        contact_number=(
            data.contact_number.strip() if data.contact_number else None
        ),
        assigned_doctor_id=assigned_doctor_id,
    )

    try:
        db.add(patient)
        db.flush()

        db.add(
            AuditLog(
                user_id=current_user.id,
                action="patient_registered",
                resource_type="patient",
                resource_id=str(patient.id),
            )
        )

        db.commit()
        db.refresh(patient)

        return {
            "status": "success",
            "message": "Patient registered successfully.",
            "patient": patient_response(patient),
        }

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Patient registration failed. Check backend logs.",
        )


@router.get("")
def list_patients(
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("admin", "doctor")),
):
    statement = select(PatientProfile)

    if current_user.role == "doctor":
        statement = statement.where(
            PatientProfile.assigned_doctor_id == current_user.id
        )

    statement = (
        statement.order_by(PatientProfile.created_at.desc())
        .offset(offset)
        .limit(limit)
    )

    patients = db.scalars(statement).all()

    return {
        "status": "success",
        "count": len(patients),
        "patients": [patient_response(p) for p in patients],
    }


@router.get("/{patient_id}")
def get_patient(
    patient_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("admin", "doctor")),
):
    patient = db.get(PatientProfile, patient_id)

    if patient is None:
        raise HTTPException(
            status_code=404,
            detail="Patient not found.",
        )

    if (
        current_user.role == "doctor"
        and patient.assigned_doctor_id != current_user.id
    ):
        raise HTTPException(
            status_code=403,
            detail="You are not authorized to access this patient.",
        )

    return {
        "status": "success",
        "patient": patient_response(patient),
    }
# ============================================================
# CLINICAL ASSESSMENT API
# ============================================================

class ClinicalAssessmentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mds_updrs_part_1: float | None = Field(default=None, ge=0, le=52)
    mds_updrs_part_2: float | None = Field(default=None, ge=0, le=52)
    mds_updrs_part_3: float | None = Field(default=None, ge=0, le=132)
    mds_updrs_part_4: float | None = Field(default=None, ge=0, le=24)

    hoehn_yahr_stage: float | None = Field(default=None, ge=0, le=5)

    disease_duration_months: float | None = Field(
        default=None,
        ge=0,
        le=1200,
    )

    motor_observations: str | None = Field(
        default=None,
        max_length=5000,
    )


def get_authorized_patient(patient_id: int, current_user: User, db: Session):
    patient = db.get(PatientProfile, patient_id)

    if patient is None:
        raise HTTPException(
            status_code=404,
            detail="Patient not found.",
        )

    if (
        current_user.role == "doctor"
        and patient.assigned_doctor_id != current_user.id
    ):
        raise HTTPException(
            status_code=403,
            detail="You are not authorized to access this patient.",
        )

    return patient


def assessment_response(assessment: ClinicalAssessment):
    additional_data = assessment.additional_data or {}

    return {
        "id": assessment.id,
        "patient_id": assessment.patient_id,
        "assessor_id": assessment.assessor_id,
        "assessment_date": (
            assessment.assessment_date.isoformat()
            if assessment.assessment_date else None
        ),
        "mds_updrs_part_1": assessment.mds_updrs_part_1,
        "mds_updrs_part_2": assessment.mds_updrs_part_2,
        "mds_updrs_part_3": assessment.mds_updrs_part_3,
        "mds_updrs_part_4": assessment.mds_updrs_part_4,
        "hoehn_yahr_stage": assessment.hoehn_yahr_stage,
        "disease_duration_months": assessment.disease_duration_months,
        "motor_observations": assessment.motor_observations,
        "prediction": additional_data.get("progression_prediction"),
    }


@router.post(
    "/{patient_id}/assessments",
    status_code=status.HTTP_201_CREATED,
)
def create_clinical_assessment(
    patient_id: int,
    data: ClinicalAssessmentCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("admin", "doctor")),
):
    get_authorized_patient(patient_id, current_user, db)

    prediction_result = None

    # Generate predictions only when Part III is available.
    if data.mds_updrs_part_3 is not None:
        try:
            prediction_result = predict_progression({
                "BASELINE_NP3TOT": data.mds_updrs_part_3,
            })

            for horizon_result in prediction_result["predictions"].values():
                if not horizon_result["prediction_within_scale"]:
                    raise HTTPException(
                        status_code=500,
                        detail="The model produced a score outside the supported scale.",
                    )

        except HTTPException:
            raise

        except (ValueError, TypeError) as error:
            raise HTTPException(
                status_code=422,
                detail=str(error),
            )

        except FileNotFoundError:
            raise HTTPException(
                status_code=503,
                detail="Prediction model files are unavailable.",
            )

        except Exception:
            raise HTTPException(
                status_code=500,
                detail="Prediction failed. Check backend logs.",
            )

    additional_data = {}

    if prediction_result is not None:
        additional_data["progression_prediction"] = prediction_result
        additional_data["prediction_generated_at"] = (
            datetime.now(timezone.utc).isoformat()
        )

    assessment = ClinicalAssessment(
        patient_id=patient_id,
        assessor_id=current_user.id,
        mds_updrs_part_1=data.mds_updrs_part_1,
        mds_updrs_part_2=data.mds_updrs_part_2,
        mds_updrs_part_3=data.mds_updrs_part_3,
        mds_updrs_part_4=data.mds_updrs_part_4,
        hoehn_yahr_stage=data.hoehn_yahr_stage,
        disease_duration_months=data.disease_duration_months,
        motor_observations=(
            data.motor_observations.strip()
            if data.motor_observations else None
        ),
        additional_data=additional_data,
    )

    try:
        db.add(assessment)
        db.flush()

        db.add(
            AuditLog(
                user_id=current_user.id,
                action="clinical_assessment_created",
                resource_type="clinical_assessment",
                resource_id=str(assessment.id),
            )
        )

        db.commit()
        db.refresh(assessment)

        return {
            "status": "success",
            "message": "Clinical assessment saved successfully.",
            "assessment": assessment_response(assessment),
        }

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Assessment could not be saved. Check backend logs.",
        )


@router.get("/{patient_id}/assessments")
def get_clinical_assessments(
    patient_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("admin", "doctor")),
):
    get_authorized_patient(patient_id, current_user, db)

    statement = (
        select(ClinicalAssessment)
        .where(ClinicalAssessment.patient_id == patient_id)
        .order_by(
            ClinicalAssessment.assessment_date.desc(),
            ClinicalAssessment.id.desc(),
        )
    )

    assessments = db.scalars(statement).all()

    return {
        "status": "success",
        "count": len(assessments),
        "assessments": [
            assessment_response(item)
            for item in assessments
        ],
    }
