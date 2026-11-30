from pathlib import Path
from uuid import uuid4
import gzip
import os

from fastapi import APIRouter, UploadFile, File, HTTPException

router = APIRouter(prefix="/mri", tags=["MRI Upload"])

ROOT_DIR = Path(__file__).resolve().parents[1]
UPLOAD_DIR = ROOT_DIR / "dataset" / "uploads" / "mri"

MAX_FILE_SIZE = 100 * 1024 * 1024  # 100 MB
CHUNK_SIZE = 1024 * 1024  # 1 MB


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
async def upload_mri(file: UploadFile = File(...)):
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

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    scan_id = str(uuid4())
    destination = UPLOAD_DIR / f"{scan_id}{extension}"
    temporary = UPLOAD_DIR / f"{scan_id}.part"

    total_size = 0

    try:
        with temporary.open("wb") as output:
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

        validate_nifti(temporary, compressed)

        os.replace(temporary, destination)

        return {
            "status": "success",
            "scan_id": scan_id,
            "filename": destination.name,
            "file_size_bytes": total_size,
            "format": extension,
            "analysis_status": "uploaded_not_analyzed",
            "message": (
                "MRI scan uploaded and passed basic NIfTI validation. "
                "No clinical analysis or progression prediction has "
                "been performed."
            ),
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="MRI upload failed. Check backend logs.",
        )

    finally:
        await file.close()
        if temporary.exists():
            temporary.unlink()
