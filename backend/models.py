from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base


def utc_now():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)

    email: Mapped[str] = mapped_column(
        String(255), unique=True, index=True, nullable=False
    )

    full_name: Mapped[str] = mapped_column(String(150), nullable=False)

    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)

    role: Mapped[str] = mapped_column(
        String(20), nullable=False, default="patient"
    )

    account_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="active"
    )

    is_active: Mapped[bool] = mapped_column(Boolean, default=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )

    patient_profile = relationship(
        "PatientProfile",
        back_populates="user",
        foreign_keys="PatientProfile.user_id",
        uselist=False,
    )


class PatientProfile(Base):
    __tablename__ = "patient_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)

    full_name: Mapped[str] = mapped_column(
        String(150), nullable=False
    )

    patient_code: Mapped[str] = mapped_column(
        String(40), unique=True, index=True, nullable=False
    )

    user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id"), unique=True, nullable=True
    )

    date_of_birth: Mapped[datetime | None] = mapped_column(Date, nullable=True)

    age_at_registration: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )

    gender: Mapped[str | None] = mapped_column(String(40), nullable=True)

    occupation: Mapped[str | None] = mapped_column(String(150), nullable=True)

    contact_number: Mapped[str | None] = mapped_column(
        String(30), nullable=True
    )

    assigned_doctor_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id"), nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )

    user = relationship(
        "User",
        back_populates="patient_profile",
        foreign_keys=[user_id],
    )


class ClinicalAssessment(Base):
    __tablename__ = "clinical_assessments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)

    patient_id: Mapped[int] = mapped_column(
        ForeignKey("patient_profiles.id"), nullable=False, index=True
    )

    assessor_id: Mapped[int] = mapped_column(
        ForeignKey("users.id"), nullable=False
    )

    assessment_date: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )

    mds_updrs_part_1: Mapped[float | None] = mapped_column(Float, nullable=True)
    mds_updrs_part_2: Mapped[float | None] = mapped_column(Float, nullable=True)
    mds_updrs_part_3: Mapped[float | None] = mapped_column(Float, nullable=True)
    mds_updrs_part_4: Mapped[float | None] = mapped_column(Float, nullable=True)

    hoehn_yahr_stage: Mapped[float | None] = mapped_column(Float, nullable=True)

    disease_duration_months: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )

    motor_observations: Mapped[str | None] = mapped_column(Text, nullable=True)

    additional_data: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class TreatmentRecord(Base):
    __tablename__ = "treatment_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    patient_id: Mapped[int] = mapped_column(
        ForeignKey("patient_profiles.id"), nullable=False, index=True
    )

    medication_name: Mapped[str] = mapped_column(String(150), nullable=False)

    dosage: Mapped[str | None] = mapped_column(String(100), nullable=True)

    frequency: Mapped[str | None] = mapped_column(String(100), nullable=True)

    start_date: Mapped[datetime | None] = mapped_column(Date, nullable=True)

    end_date: Mapped[datetime | None] = mapped_column(Date, nullable=True)

    response_notes: Mapped[str | None] = mapped_column(Text, nullable=True)


class SensorRecord(Base):
    __tablename__ = "sensor_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    patient_id: Mapped[int] = mapped_column(
        ForeignKey("patient_profiles.id"), nullable=False, index=True
    )

    sensor_type: Mapped[str] = mapped_column(String(80), nullable=False)

    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )

    file_reference: Mapped[str | None] = mapped_column(
        String(500), nullable=True
    )

    summary: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id"), nullable=True
    )

    action: Mapped[str] = mapped_column(String(100), nullable=False)

    resource_type: Mapped[str | None] = mapped_column(String(80), nullable=True)

    resource_id: Mapped[str | None] = mapped_column(String(100), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )

class MRIScan(Base):
    """Database ownership and metadata for an uploaded MRI scan."""

    __tablename__ = "mri_scans"

    scan_id: Mapped[str] = mapped_column(
        String(36), primary_key=True
    )

    patient_id: Mapped[int] = mapped_column(
        ForeignKey("patient_profiles.id"),
        nullable=False,
        index=True,
    )

    uploaded_by: Mapped[int] = mapped_column(
        ForeignKey("users.id"),
        nullable=False,
        index=True,
    )

    filename: Mapped[str] = mapped_column(
        String(255), nullable=False
    )

    file_path: Mapped[str] = mapped_column(
        String(500), nullable=False
    )

    file_size_bytes: Mapped[int] = mapped_column(
        Integer, nullable=False
    )

    status: Mapped[str] = mapped_column(
        String(40),
        nullable=False,
        default="uploaded_not_analyzed",
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )


class NeuroConPrediction(Base):
    """Research-only NeuroCon prediction linked to a patient."""

    __tablename__ = "neurocon_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)

    patient_id: Mapped[int] = mapped_column(
        ForeignKey("patient_profiles.id"),
        nullable=False,
        index=True,
    )

    requested_by: Mapped[int] = mapped_column(
        ForeignKey("users.id"),
        nullable=False,
        index=True,
    )

    model_type: Mapped[str] = mapped_column(String(20), nullable=False)

    age: Mapped[float | None] = mapped_column(Float, nullable=True)

    sex: Mapped[str | None] = mapped_column(String(1), nullable=True)

    mri_features: Mapped[dict] = mapped_column(JSON, nullable=False)

    predicted_class: Mapped[int] = mapped_column(Integer, nullable=False)

    predicted_label: Mapped[str] = mapped_column(String(80), nullable=False)

    pd_probability: Mapped[float] = mapped_column(Float, nullable=False)

    control_probability: Mapped[float] = mapped_column(Float, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )


class MRIProcessingJob(Base):
    """Persistent job queue for distributed MRI processing."""

    __tablename__ = "mri_processing_jobs"

    job_id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
    )

    scan_id: Mapped[str] = mapped_column(
        ForeignKey("mri_scans.scan_id"),
        nullable=False,
        unique=True,
        index=True,
    )

    status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="queued",
        index=True,
    )

    attempt_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    max_attempts: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=3,
    )

    locked_by: Mapped[str | None] = mapped_column(
        String(120),
        nullable=True,
    )

    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    lease_token: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )

    output_prefix: Mapped[str] = mapped_column(
        String(500),
        nullable=False,
    )

    next_retry_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    result_prefix: Mapped[str | None] = mapped_column(
        String(500),
        nullable=True,
    )

    last_error: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    finished_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
