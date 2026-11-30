from pathlib import Path
from uuid import UUID
from threading import Lock
import json
import subprocess
import sys
from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, HTTPException

router = APIRouter(prefix="/mri", tags=["MRI Processing"])

ROOT_DIR = Path(__file__).resolve().parents[1]
UPLOAD_DIR = ROOT_DIR / "dataset/uploads/mri"
RESULTS_DIR = (
    ROOT_DIR / "dataset/processed/imaging/mri/patient_uploads"
)
PROCESSING_SCRIPT = ROOT_DIR / "src/imaging/process_uploaded_mri.py"

active_scans = set()
scan_lock = Lock()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def write_report(path: Path, report: dict):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(path)


def run_mri_processing(scan_id: str):
    output_dir = RESULTS_DIR / scan_id
    report_path = output_dir / "processing_report.json"

    try:
        output_dir.mkdir(parents=True, exist_ok=True)

        write_report(report_path, {
            "scan_id": scan_id,
            "status": "processing",
            "analysis_status": "processing",
            "started_at": timestamp(),
            "pipeline": "N4 + FreeSurfer SynthSeg",
        })

        result = subprocess.run(
            [
                sys.executable,
                str(PROCESSING_SCRIPT),
                "--scan-id",
                scan_id,
            ],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            timeout=7200,
            check=False,
        )

        if result.returncode != 0:
            existing = {}

            if report_path.is_file():
                try:
                    existing = json.loads(
                        report_path.read_text(encoding="utf-8")
                    )
                except (ValueError, OSError):
                    pass

            if existing.get("status") != "failed":
                write_report(report_path, {
                    "scan_id": scan_id,
                    "status": "failed",
                    "analysis_status": "processing_failed",
                    "error": (
                        result.stderr[-3000:]
                        or result.stdout[-3000:]
                        or "MRI processing failed."
                    ),
                    "finished_at": timestamp(),
                })

            return

        report = json.loads(report_path.read_text(encoding="utf-8"))

        if report.get("status") != "success":
            raise RuntimeError("Processing finished without a success report.")

    except Exception as exc:
        write_report(report_path, {
            "scan_id": scan_id,
            "status": "failed",
            "analysis_status": "processing_failed",
            "error": str(exc)[:3000],
            "finished_at": timestamp(),
        })

    finally:
        with scan_lock:
            active_scans.discard(scan_id)


@router.post("/process/{scan_id}", status_code=202)
def start_mri_processing(
    scan_id: str,
    background_tasks: BackgroundTasks,
):
    try:
        scan_id = str(UUID(scan_id))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid scan ID.")

    candidates = [
        UPLOAD_DIR / f"{scan_id}.nii",
        UPLOAD_DIR / f"{scan_id}.nii.gz",
    ]

    if sum(path.is_file() for path in candidates) != 1:
        raise HTTPException(
            status_code=404,
            detail="Uploaded MRI scan not found.",
        )

    output_dir = RESULTS_DIR / scan_id
    report_path = output_dir / "processing_report.json"

    with scan_lock:
        if scan_id in active_scans:
            raise HTTPException(
                status_code=409,
                detail="MRI processing is already running.",
            )

        if report_path.is_file():
            try:
                existing = json.loads(
                    report_path.read_text(encoding="utf-8")
                )
            except (ValueError, OSError):
                existing = {}

            if existing.get("status") == "success":
                raise HTTPException(
                    status_code=409,
                    detail="MRI processing has already completed.",
                )

            if existing.get("status") == "processing":
                raise HTTPException(
                    status_code=409,
                    detail="MRI processing is already in progress.",
                )

        active_scans.add(scan_id)

        background_tasks.add_task(
            run_mri_processing,
            scan_id,
        )

    return {
        "status": "accepted",
        "scan_id": scan_id,
        "analysis_status": "queued",
        "message": "MRI processing has been queued.",
    }
