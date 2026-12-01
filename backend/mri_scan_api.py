from pathlib import Path
from uuid import UUID
import csv
import json
import math

from fastapi import APIRouter, HTTPException

from src.imaging.extract_uploaded_mri_features import extract_features

router = APIRouter(prefix="/mri", tags=["MRI Scan Results"])

ROOT_DIR = Path(__file__).resolve().parents[1]

UPLOAD_DIR = ROOT_DIR / "dataset" / "uploads" / "mri"

RESULTS_DIR = (
    ROOT_DIR
    / "dataset"
    / "processed"
    / "imaging"
    / "mri"
    / "patient_uploads"
)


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
def get_scan_results(scan_id: str):
    try:
        safe_id = str(UUID(scan_id))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid scan ID.")

    scan_exists = any(
        (UPLOAD_DIR / f"{safe_id}{extension}").is_file()
        for extension in (".nii", ".nii.gz")
    )

    result_dir = RESULTS_DIR / safe_id

    if not scan_exists and not result_dir.is_dir():
        raise HTTPException(status_code=404, detail="MRI scan not found.")

    report_path = result_dir / "processing_report.json"

    if not report_path.is_file():
        return {
            "status": "success",
            "scan_id": safe_id,
            "analysis_status": "uploaded_not_analyzed",
            "message": "MRI processing has not started.",
        }

    try:
        report = json.loads(
            report_path.read_text(encoding="utf-8")
        )

        if report.get("scan_id") != safe_id:
            raise ValueError("Scan ID mismatch.")

        job_status = report.get("status")

        if job_status == "processing":
            return {
                "status": "success",
                "scan_id": safe_id,
                "analysis_status": "processing",
                "message": "MRI processing is underway.",
            }

        if job_status == "failed":
            return {
                "status": "success",
                "scan_id": safe_id,
                "analysis_status": "processing_failed",
                "message": "MRI processing failed. Please check the scan and retry.",
            }

        if job_status != "success":
            raise ValueError("Unknown processing status.")

        qc = read_single_csv_row(result_dir / "qc.csv")
        volumes = read_single_csv_row(result_dir / "volumes.csv")

        # Extract the exact 32 normalized features used during model training.
        mri_features = extract_features(result_dir / "volumes.csv")

        if len(mri_features) != 32:
            raise ValueError("Expected exactly 32 normalized MRI features.")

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

    except (ValueError, KeyError, TypeError, OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to read valid MRI processing results: {exc}",
        )
