
from pathlib import Path
from uuid import uuid4
import gzip
import tempfile

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Form,
    HTTPException,
    Depends,
)
from sqlalchemy.orm import Session

from backend.auth import require_roles
from backend.database import get_db
from backend.models import MRIScan
from backend.patient_api import get_authorized_patient
from backend.storage import upload_file

router = APIRouter(prefix="/mri", tags=["MRI Upload"])

MAX_FILE_SIZE = 100 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024


def validate_nifti(path: Path, compressed: bool):
    try:
        if compressed:
            with gzip.open(path, "rb") as scan:
                header = scan.read(4)
        else:
            with path.open("rb") as scan:
                header = scan.read(4)

        if len(header) != 4:
            raise ValueError("MRI file is incomplete.")

        little_endian = int.from_bytes(header, "little")
        big_endian = int.from_bytes(header, "big")

        if little_endian not in (348, 540) and big_endian not in (348, 540):
            raise ValueError("Invalid NIfTI header.")

    except (gzip.BadGzipFile, EOFError, OSError):
        raise ValueError("Invalid or corrupted MRI file.")


@router.post("/upload")
async def upload_mri(
    patient_id: int = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user=Depends(require_roles("admin", "doctor")),
):
    get_authorized_patient(patient_id, current_user, db)

    original_name = Path(file.filename or "").name
    lower_name = original_name.lower()

    if lower_name.endswith(".nii.gz"):
        extension = ".nii.gz"
        compressed = True
    elif lower_name.endswith(".nii"):
        extension = ".nii"
        compressed = False
    else:
        raise HTTPException(
            status_code=415,
            detail="Only .nii and .nii.gz MRI files are accepted.",
        )

    scan_id = str(uuid4())
    filename = f"{scan_id}{extension}"
    object_key = f"mri/uploads/{filename}"

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=extension,
            prefix=f"neuravia_{scan_id}_",
            delete=False,
        ) as output:
            temporary_path = Path(output.name)

            total_size = 0

            while True:
                chunk = await file.read(CHUNK_SIZE)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="MRI file exceeds the 100 MB upload limit.",
                    )

                output.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded MRI file is empty.",
            )

        validate_nifti(temporary_path, compressed)

        # Upload the validated MRI to private Backblaze B2 storage.
        upload_file(temporary_path, object_key)

        scan = MRIScan(
            scan_id=scan_id,
            patient_id=patient_id,
            uploaded_by=current_user.id,
            filename=filename,
            file_path=object_key,
            file_size_bytes=total_size,
            status="uploaded_not_analyzed",
        )

        db.add(scan)
        db.commit()

        return {
            "status": "success",
            "scan_id": scan_id,
            "patient_id": patient_id,
            "filename": filename,
            "file_size_bytes": total_size,
            "format": extension,
            "analysis_status": "uploaded_not_analyzed",
            "message": (
                "MRI scan uploaded, validated and stored securely. "
                "No clinical analysis or progression prediction "
                "has been performed."
            ),
        }

    except HTTPException:
        db.rollback()
        raise

    except ValueError as error:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(error))

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="MRI upload failed. Check backend logs.",
        )

    finally:
        await file.close()

        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
