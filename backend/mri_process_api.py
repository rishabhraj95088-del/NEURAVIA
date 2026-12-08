from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.auth import require_roles
from backend.database import get_db
from backend.models import MRIProcessingJob, MRIScan
from backend.patient_api import get_authorized_patient
from backend.storage import object_exists


router = APIRouter(prefix="/mri", tags=["MRI Processing"])


@router.post("/process/{scan_id}", status_code=202)
def start_mri_processing(
    scan_id: str,
    db: Session = Depends(get_db),
    current_user=Depends(require_roles("admin", "doctor")),
):
    # Validate scan identifier.
    try:
        safe_scan_id = str(UUID(scan_id))
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid scan ID.",
        )

    # Find MRI record.
    scan = db.get(MRIScan, safe_scan_id)

    if scan is None:
        raise HTTPException(
            status_code=404,
            detail="MRI scan not found.",
        )

    # Preserve existing patient authorization.
    get_authorized_patient(
        scan.patient_id,
        current_user,
        db,
    )

    # Validate the expected private B2 object key.
    allowed_keys = {
        f"mri/uploads/{safe_scan_id}.nii",
        f"mri/uploads/{safe_scan_id}.nii.gz",
    }

    if scan.file_path not in allowed_keys:
        raise HTTPException(
            status_code=422,
            detail="MRI storage reference is invalid.",
        )

    # Verify that the original MRI exists in B2.
    try:
        if not object_exists(scan.file_path):
            raise HTTPException(
                status_code=404,
                detail="Uploaded MRI object not found in storage.",
            )

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="MRI storage is temporarily unavailable.",
        )

    try:
        # Lock the scan record while checking/creating its job.
        locked_scan = db.scalar(
            select(MRIScan)
            .where(MRIScan.scan_id == safe_scan_id)
            .with_for_update()
        )

        if locked_scan is None:
            raise HTTPException(
                status_code=404,
                detail="MRI scan not found.",
            )

        existing_job = db.scalar(
            select(MRIProcessingJob)
            .where(MRIProcessingJob.scan_id == safe_scan_id)
        )

        if existing_job is not None:
            if existing_job.status in ("queued", "running"):
                raise HTTPException(
                    status_code=409,
                    detail="MRI processing is already queued or running.",
                )

            if existing_job.status == "succeeded":
                raise HTTPException(
                    status_code=409,
                    detail="MRI processing has already completed.",
                )

            if existing_job.status == "failed":
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "MRI processing exhausted its retries. "
                        "Manual retry administration is required."
                    ),
                )

            raise HTTPException(
                status_code=409,
                detail="MRI job has an unsupported state.",
            )

        if locked_scan.status == "success":
            raise HTTPException(
                status_code=409,
                detail="MRI processing has already completed.",
            )

        job_id = str(uuid4())

        job = MRIProcessingJob(
            job_id=job_id,
            scan_id=safe_scan_id,
            status="queued",
            attempt_count=0,
            max_attempts=3,
            output_prefix=f"mri/results/{safe_scan_id}",
        )

        db.add(job)
        locked_scan.status = "queued"

        db.commit()

        return {
            "status": "accepted",
            "job_id": job_id,
            "scan_id": safe_scan_id,
            "analysis_status": "queued",
            "message": (
                "MRI processing has been added to the durable queue. "
                "A registered worker will process it."
            ),
        }

    except HTTPException:
        db.rollback()
        raise

    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="An MRI processing job already exists.",
        )

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Unable to queue MRI processing.",
        )
