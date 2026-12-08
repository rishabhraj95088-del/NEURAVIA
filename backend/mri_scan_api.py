from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID
import csv
import json
import math

from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.auth import require_roles
from backend.database import get_db
from backend.models import MRIScan, MRIProcessingJob
from backend.patient_api import get_authorized_patient
from backend.storage import download_file

from src.imaging.extract_uploaded_mri_features import extract_features


router = APIRouter(prefix="/mri", tags=["MRI Scan Results"])


def read_single_csv_row(path: Path) -> dict:
    if not path.is_file():
        raise ValueError("Required result file is missing.")

    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 1:
        raise ValueError("Invalid result structure.")

    result = {}

    for key, value in rows[0].items():
        if key == "subject":
            continue

        number = float(value)

        if not math.isfinite(number):
            raise ValueError("Invalid numeric measurement.")

        result[key.strip()] = number

    return result


@router.get("/scans/{scan_id}")
def get_scan_results(
    scan_id: str,
    db: Session = Depends(get_db),
    current_user=Depends(require_roles("admin", "doctor")),
):
    # Validate scan identifier.
    try:
        safe_id = str(UUID(scan_id))
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid scan ID.",
        )

    # Find scan and verify patient access.
    scan = db.get(MRIScan, safe_id)

    if scan is None:
        raise HTTPException(
            status_code=404,
            detail="MRI scan not found.",
        )

    get_authorized_patient(
        scan.patient_id,
        current_user,
        db,
    )

    # Find persistent processing job.
    job = db.scalar(
        select(MRIProcessingJob)
        .where(MRIProcessingJob.scan_id == safe_id)
    )

    if job is None:
        return {
            "status": "success",
            "scan_id": safe_id,
            "analysis_status": "uploaded_not_analyzed",
            "message": "MRI processing has not started.",
        }

    if job.status == "queued":
        return {
            "status": "success",
            "scan_id": safe_id,
            "analysis_status": "queued",
            "message": "MRI processing is waiting for an available worker.",
        }

    if job.status == "running":
        return {
            "status": "success",
            "scan_id": safe_id,
            "analysis_status": "processing",
            "message": "MRI processing is underway.",
        }

    if job.status == "failed":
        return {
            "status": "success",
            "scan_id": safe_id,
            "analysis_status": "processing_failed",
            "message": "MRI processing failed. Please check the processing status.",
        }

    if job.status != "succeeded":
        raise HTTPException(
            status_code=409,
            detail="MRI processing has an unsupported status.",
        )

    # Validate the base path and successful attempt path.
    expected_base = f"mri/results/{safe_id}"
    expected_result_prefix = (
        f"{expected_base}/attempt-{job.attempt_count}"
    )

    if (
        job.output_prefix.rstrip("/") != expected_base
        or job.result_prefix != expected_result_prefix
        or job.attempt_count < 1
    ):
        raise HTTPException(
            status_code=500,
            detail="MRI result storage reference is invalid.",
        )

    # Download only the three required result artifacts.
    with TemporaryDirectory(prefix="neuravia_results_") as temporary_dir:
        result_dir = Path(temporary_dir)

        report_path = result_dir / "processing_report.json"
        qc_path = result_dir / "qc.csv"
        volumes_path = result_dir / "volumes.csv"

        try:
            download_file(
                f"{expected_result_prefix}/processing_report.json",
                report_path,
            )
            download_file(
                f"{expected_result_prefix}/qc.csv",
                qc_path,
            )
            download_file(
                f"{expected_result_prefix}/volumes.csv",
                volumes_path,
            )
        except Exception:
            raise HTTPException(
                status_code=503,
                detail="MRI result storage is temporarily unavailable.",
            )

        try:
            report = json.loads(
                report_path.read_text(encoding="utf-8")
            )

            if not isinstance(report, dict):
                raise ValueError("Invalid processing report.")

            if report.get("scan_id") != safe_id:
                raise ValueError("Scan ID mismatch.")

            if report.get("status") != "success":
                raise ValueError("Processing report is not successful.")

            if report.get("analysis_status") != (
                "segmentation_completed_not_clinically_interpreted"
            ):
                raise ValueError("Unexpected analysis status.")

            report_outputs = report.get("outputs")
            if not isinstance(report_outputs, dict):
                raise ValueError("Invalid report outputs.")

            if (
                report_outputs.get("volumes") != "volumes.csv"
                or report_outputs.get("quality_control") != "qc.csv"
                or report_outputs.get("segmentation") != "synthseg.nii.gz"
            ):
                raise ValueError("Invalid report output references.")

            qc = read_single_csv_row(qc_path)
            volumes = read_single_csv_row(volumes_path)

            # Preserve the exact 32-feature extraction logic.
            mri_features = extract_features(volumes_path)

            if len(mri_features) != 32:
                raise ValueError(
                    "Expected exactly 32 normalized MRI features."
                )

            required_report_fields = [
                "analysis_status",
                "pipeline",
                "image_shape",
                "voxel_spacing_mm",
            ]

            for field in required_report_fields:
                if field not in report:
                    raise ValueError(
                        f"Missing report field: {field}"
                    )

            return {
                "status": "success",
                "scan_id": safe_id,
                "analysis_status": report["analysis_status"],
                "pipeline": report["pipeline"],
                "image": {
                    "shape": report["image_shape"],
                    "voxel_spacing_mm": report["voxel_spacing_mm"],
                },
                "quality_control": qc,
                "regional_volumes": volumes,
                "regional_volume_count": len(volumes),
                "mri_features": mri_features,
                "mri_feature_count": len(mri_features),
                "limitations": report.get("limitations", []),
                "finished_at": report.get("finished_at"),
            }

        except (
            ValueError,
            KeyError,
            TypeError,
            OSError,
            json.JSONDecodeError,
        ):
            raise HTTPException(
                status_code=500,
                detail="MRI processing results are invalid or incomplete.",
            )
