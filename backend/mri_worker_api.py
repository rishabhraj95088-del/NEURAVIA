import json
import os
import secrets
import tempfile

from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import MRIProcessingJob, MRIScan
from backend.storage import download_file, object_exists


router = APIRouter(prefix="/mri/worker", tags=["MRI Worker"])

LEASE_MINUTES = 15

ALLOWED_OUTPUTS = {
    "processing_report.json",
    "volumes.csv",
    "qc.csv",
    "synthseg.nii.gz",
    "t1w_n4.nii.gz",
    "n4_biasfield.nii.gz",
}

REQUIRED_OUTPUTS = {
    "processing_report.json",
    "volumes.csv",
    "qc.csv",
}


class WorkerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    worker_id: str = Field(
        min_length=3,
        max_length=120,
        pattern=r"^[A-Za-z0-9._-]+$",
    )


class LeaseRequest(WorkerRequest):
    lease_token: str = Field(min_length=40, max_length=64)


class CompleteRequest(LeaseRequest):
    outputs: list[str] = Field(min_length=3, max_length=6)


class FailRequest(LeaseRequest):
    error: str = Field(min_length=1, max_length=3000)


def require_worker(
    token: str | None = Header(
        default=None,
        alias="X-MRI-Worker-Token",
    ),
):
    expected = os.getenv("MRI_WORKER_TOKEN")

    if not expected or len(expected) < 32:
        raise HTTPException(
            status_code=503,
            detail="MRI worker authentication is not configured.",
        )

    if token is None or not secrets.compare_digest(token, expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid worker authentication.",
        )


def utc_now():
    return datetime.now(timezone.utc)


def normalize_datetime(value):
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def get_owned_job(db, job_id, worker_id, lease_token):
    job = db.scalar(
        select(MRIProcessingJob)
        .where(MRIProcessingJob.job_id == job_id)
        .with_for_update()
    )

    if (
        job is None
        or job.status != "running"
        or job.locked_by != worker_id
        or job.lease_token is None
        or not secrets.compare_digest(job.lease_token, lease_token)
        or job.lease_expires_at is None
    ):
        raise HTTPException(
            status_code=409,
            detail="Job is not owned by this worker.",
        )

    if normalize_datetime(job.lease_expires_at) < utc_now():
        raise HTTPException(
            status_code=409,
            detail="Worker lease expired. Job must be reclaimed.",
        )

    return job


def attempt_prefix(job):
    return f"{job.output_prefix.rstrip('/')}/attempt-{job.attempt_count}"


def clear_lease(job):
    job.locked_by = None
    job.lease_expires_at = None
    job.lease_token = None


def validate_output_manifest(outputs, prefix):
    if len(set(outputs)) != len(outputs):
        raise HTTPException(
            status_code=422,
            detail="Duplicate output paths are not allowed.",
        )

    expected_prefix = prefix.rstrip("/") + "/"
    supplied = set(outputs)

    if any(not isinstance(key, str) for key in outputs):
        raise HTTPException(
            status_code=422,
            detail="Invalid output path.",
        )

    if not REQUIRED_OUTPUTS.issubset(
        {key[len(expected_prefix):] for key in supplied
         if key.startswith(expected_prefix)}
    ):
        raise HTTPException(
            status_code=422,
            detail="Required MRI outputs are missing.",
        )

    allowed = {
        expected_prefix + filename
        for filename in ALLOWED_OUTPUTS
    }

    if not supplied.issubset(allowed):
        raise HTTPException(
            status_code=422,
            detail="Output manifest contains an invalid path.",
        )


def validate_processing_report(report_path, scan_id):
    try:
        with open(report_path, "r", encoding="utf-8") as file:
            report = json.load(file)
    except (OSError, json.JSONDecodeError):
        raise HTTPException(
            status_code=422,
            detail="Processing report is missing or invalid.",
        )

    if (
        report.get("scan_id") != scan_id
        or report.get("status") != "success"
        or report.get("analysis_status")
        != "segmentation_completed_not_clinically_interpreted"
    ):
        raise HTTPException(
            status_code=422,
            detail="Processing report does not confirm successful processing.",
        )

    outputs = report.get("outputs")

    if not isinstance(outputs, dict):
        raise HTTPException(
            status_code=422,
            detail="Processing report has an invalid output manifest.",
        )

    if (
        outputs.get("volumes") != "volumes.csv"
        or outputs.get("quality_control") != "qc.csv"
        or outputs.get("segmentation") != "synthseg.nii.gz"
    ):
        raise HTTPException(
            status_code=422,
            detail="Processing report output references are invalid.",
        )

    return report


@router.post("/claim")
def claim_job(
    data: WorkerRequest,
    db: Session = Depends(get_db),
    _: None = Depends(require_worker),
):
    now = utc_now()

    try:
        # Mark expired jobs as failed if all attempts are exhausted.
        exhausted = db.scalars(
            select(MRIProcessingJob)
            .where(
                MRIProcessingJob.status == "running",
                MRIProcessingJob.attempt_count
                >= MRIProcessingJob.max_attempts,
                or_(
                    MRIProcessingJob.lease_expires_at.is_(None),
                    MRIProcessingJob.lease_expires_at < now,
                ),
            )
            .with_for_update(skip_locked=True)
        ).all()

        for old_job in exhausted:
            old_job.status = "failed"
            old_job.finished_at = now
            old_job.updated_at = now
            old_job.next_retry_at = None
            clear_lease(old_job)

            scan = db.get(MRIScan, old_job.scan_id)
            if scan is not None:
                scan.status = "processing_failed"

        # Select one queued or expired job atomically.
        job = db.scalar(
            select(MRIProcessingJob)
            .where(
                MRIProcessingJob.attempt_count
                < MRIProcessingJob.max_attempts,
                or_(
                    and_(
                        MRIProcessingJob.status == "queued",
                        or_(
                            MRIProcessingJob.next_retry_at.is_(None),
                            MRIProcessingJob.next_retry_at <= now,
                        ),
                    ),
                    and_(
                        MRIProcessingJob.status == "running",
                        or_(
                            MRIProcessingJob.lease_expires_at.is_(None),
                            MRIProcessingJob.lease_expires_at < now,
                        ),
                    ),
                ),
            )
            .order_by(MRIProcessingJob.created_at.asc())
            .limit(1)
            .with_for_update(skip_locked=True)
        )

        if job is None:
            db.commit()
            return {"status": "idle", "job": None}

        scan = db.get(MRIScan, job.scan_id)

        if scan is None:
            job.status = "failed"
            job.last_error = "Associated MRI scan record is missing."
            job.finished_at = now
            job.updated_at = now
            clear_lease(job)
            db.commit()
            return {"status": "idle", "job": None}

        job.status = "running"
        job.attempt_count += 1
        job.locked_by = data.worker_id
        job.lease_token = secrets.token_urlsafe(32)
        job.lease_expires_at = now + timedelta(minutes=LEASE_MINUTES)
        job.next_retry_at = None
        job.started_at = job.started_at or now
        job.updated_at = now

        scan.status = "processing"

        db.commit()
        db.refresh(job)

        return {
            "status": "claimed",
            "job": {
                "job_id": job.job_id,
                "scan_id": job.scan_id,
                "input_key": scan.file_path,
                "output_prefix": attempt_prefix(job),
                "attempt": job.attempt_count,
                "lease_token": job.lease_token,
                "lease_expires_at": job.lease_expires_at.isoformat(),
            },
        }

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Unable to claim MRI processing job.",
        )


@router.post("/jobs/{job_id}/heartbeat")
def heartbeat(
    job_id: str,
    data: LeaseRequest,
    db: Session = Depends(get_db),
    _: None = Depends(require_worker),
):
    try:
        safe_id = str(UUID(job_id))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid job ID.")

    try:
        job = get_owned_job(
            db, safe_id, data.worker_id, data.lease_token
        )

        job.lease_expires_at = utc_now() + timedelta(
            minutes=LEASE_MINUTES
        )
        job.updated_at = utc_now()

        db.commit()

        return {
            "status": "renewed",
            "lease_expires_at": job.lease_expires_at.isoformat(),
        }

    except HTTPException:
        db.rollback()
        raise
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Unable to renew MRI worker lease.",
        )



@router.post("/jobs/{job_id}/complete")
def complete_job(
    job_id: str,
    data: CompleteRequest,
    db: Session = Depends(get_db),
    _: None = Depends(require_worker),
):
    try:
        safe_id = str(UUID(job_id))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid job ID.")

    # Phase 1: Validate ownership and capture immutable job details.
    try:
        # Validate ownership and require the original active lease.
        job = get_owned_job(
            db, safe_id, data.worker_id, data.lease_token
        )

        prefix = attempt_prefix(job)
        scan_id = job.scan_id
        attempt = job.attempt_count

        validate_output_manifest(data.outputs, prefix)

        # Release the database lock before network requests.
        db.rollback()

    except HTTPException:
        db.rollback()
        raise
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Unable to validate MRI job ownership.",
        )


    # Phase 2: Validate B2 artifacts without holding a database lock.
    try:
        for object_key in data.outputs:
            if not object_exists(object_key):
                raise HTTPException(
                    status_code=422,
                    detail="One or more declared MRI artifacts are missing.",
                )

        report_key = f"{prefix}/processing_report.json"

        with tempfile.TemporaryDirectory(
            prefix="neuravia-report-"
        ) as temp:
            report_path = Path(temp) / "processing_report.json"
            download_file(report_key, report_path)
            validate_processing_report(report_path, scan_id)

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=502,
            detail="Unable to validate MRI artifacts in storage.",
        )

    # Phase 3: Reacquire the lock and revalidate the lease.
    try:
        job = get_owned_job(
            db, safe_id, data.worker_id, data.lease_token
        )

        if (
            job.scan_id != scan_id
            or job.attempt_count != attempt
            or attempt_prefix(job) != prefix
        ):
            raise HTTPException(
                status_code=409,
                detail="MRI job attempt changed during validation.",
            )

        scan = db.get(MRIScan, scan_id)

        if scan is None:
            raise HTTPException(
                status_code=404,
                detail="Associated MRI scan not found.",
            )

        now = utc_now()

        job.status = "succeeded"
        job.result_prefix = prefix
        job.finished_at = now
        job.updated_at = now
        job.last_error = None
        job.next_retry_at = None
        clear_lease(job)

        scan.status = "success"

        db.commit()

        return {
            "status": "success",
            "job_id": job.job_id,
            "scan_id": job.scan_id,
            "result_prefix": prefix,
            "analysis_status": (
                "segmentation_completed_not_clinically_interpreted"
            ),
        }

    except HTTPException:
        db.rollback()
        raise
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Unable to finalize MRI processing job.",
        )



@router.post("/jobs/{job_id}/fail")
def fail_job(
    job_id: str,
    data: FailRequest,
    db: Session = Depends(get_db),
    _: None = Depends(require_worker),
):
    try:
        safe_id = str(UUID(job_id))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid job ID.")

    try:
        job = get_owned_job(
            db, safe_id, data.worker_id, data.lease_token
        )

        now = utc_now()
        retry = job.attempt_count < job.max_attempts

        scan = db.get(MRIScan, job.scan_id)

        job.status = "queued" if retry else "failed"
        job.last_error = data.error[:3000]
        job.next_retry_at = (
            now + timedelta(
                seconds=min(60 * (2 ** job.attempt_count), 1800)
            )
            if retry
            else None
        )
        job.finished_at = None if retry else now
        job.updated_at = now
        clear_lease(job)

        if scan is not None:
            scan.status = (
                "uploaded_not_analyzed"
                if retry
                else "processing_failed"
            )

        db.commit()

        return {
            "status": "retry_scheduled" if retry else "failed",
            "job_id": job.job_id,
            "attempt": job.attempt_count,
            "max_attempts": job.max_attempts,
            "next_retry_at": (
                job.next_retry_at.isoformat()
                if job.next_retry_at
                else None
            ),
        }

    except HTTPException:
        db.rollback()
        raise
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Unable to record MRI processing failure.",
        )
