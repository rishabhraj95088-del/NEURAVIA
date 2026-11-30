
from __future__ import annotations

import csv
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_ROOT
    / "dataset/raw/imaging/mri/neurocon/neurocon"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "dataset/processed/imaging/mri/neurocon_n4"
)

CORRECTED_DIR = OUTPUT_DIR / "corrected"
BIASFIELD_DIR = OUTPUT_DIR / "biasfields"

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_FILE = REPORT_DIR / "neurocon_n4_processing.csv"

# N4 parameters validated in our initial experiments.
DIMENSION = "3"
SHRINK_FACTOR = "4"
BSPLINE = "[180]"
CONVERGENCE = "[50x50x30x20,0.0000001]"

# Set to True to skip outputs that already pass validation.
SKIP_VALID_OUTPUTS = True


# ============================================================
# FIND N4 EXECUTABLE
# ============================================================

N4_EXECUTABLE = (
    shutil.which("N4BiasFieldCorrection")
    or "/usr/lib/ants/N4BiasFieldCorrection"
)


# ============================================================
# DIRECTORY SETUP
# ============================================================

for directory in (
    CORRECTED_DIR,
    BIASFIELD_DIR,
    REPORT_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# IMAGE VALIDATION
# ============================================================

def validate_image(
    path: Path,
    reference_path: Path | None = None,
) -> tuple[bool, str]:

    if not path.exists():
        return False, "File does not exist"

    try:
        image = nib.load(str(path))

        if len(image.shape) != 3:
            return False, f"Expected 3D image, got {image.shape}"

        data = image.get_fdata(dtype=np.float32)

        if not np.isfinite(data).all():
            return False, "Image contains NaN or infinite values"

        if not np.any(data != 0):
            return False, "Image contains only zero values"

        if reference_path is not None:
            reference = nib.load(str(reference_path))

            if image.shape != reference.shape:
                return False, "Image dimensions do not match original"

            if not np.allclose(
                image.header.get_zooms()[:3],
                reference.header.get_zooms()[:3],
                rtol=0,
                atol=1e-5,
            ):
                return False, "Voxel spacing does not match original"

        return True, "PASS"

    except Exception as exc:
        return False, f"Validation error: {exc}"


# ============================================================
# CSV REPORT
# ============================================================

FIELDNAMES = [
    "subject",
    "input_file",
    "corrected_file",
    "biasfield_file",
    "status",
    "message",
    "shape",
    "voxel_spacing",
    "corrected_mean",
    "corrected_std",
    "started_at",
    "finished_at",
]


def save_report(rows: list[dict]) -> None:

    temporary_report = REPORT_FILE.with_suffix(".tmp")

    with temporary_report.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES,
        )

        writer.writeheader()
        writer.writerows(rows)

    temporary_report.replace(REPORT_FILE)


# ============================================================
# PROCESS ONE MRI
# ============================================================

def process_scan(input_path: Path) -> dict:

    subject = input_path.name.replace("_T1w.nii.gz", "")

    corrected_path = (
        CORRECTED_DIR / f"{subject}_T1w_n4.nii.gz"
    )

    biasfield_path = (
        BIASFIELD_DIR / f"{subject}_biasfield.nii.gz"
    )

    temp_corrected = (
        CORRECTED_DIR / f"{subject}_T1w_n4.tmp.nii.gz"
    )

    temp_biasfield = (
        BIASFIELD_DIR / f"{subject}_biasfield.tmp.nii.gz"
    )

    started_at = datetime.now(timezone.utc).isoformat()

    result = {
        "subject": subject,
        "input_file": str(input_path.relative_to(PROJECT_ROOT)),
        "corrected_file": str(corrected_path.relative_to(PROJECT_ROOT)),
        "biasfield_file": str(biasfield_path.relative_to(PROJECT_ROOT)),
        "status": "FAILED",
        "message": "",
        "shape": "",
        "voxel_spacing": "",
        "corrected_mean": "",
        "corrected_std": "",
        "started_at": started_at,
        "finished_at": "",
    }

    try:

        # Skip only if both outputs pass validation.
        if SKIP_VALID_OUTPUTS:

            corrected_ok, _ = validate_image(
                corrected_path,
                input_path,
            )

            bias_ok, _ = validate_image(
                biasfield_path,
                input_path,
            )

            if corrected_ok and bias_ok:
                result["status"] = "SKIPPED_VALID"
                result["message"] = "Existing outputs passed validation"
                return result

        # Remove incomplete temporary files from previous runs.
        temp_corrected.unlink(missing_ok=True)
        temp_biasfield.unlink(missing_ok=True)

        command = [
            N4_EXECUTABLE,
            "-d", DIMENSION,
            "-i", str(input_path),
            "-o", f"[{temp_corrected},{temp_biasfield}]",
            "-s", SHRINK_FACTOR,
            "-b", BSPLINE,
            "-c", CONVERGENCE,
        ]

        print(f"\nProcessing: {subject}", flush=True)

        process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )

        if process.returncode != 0:
            raise RuntimeError(
                f"N4 exited with code {process.returncode}: "
                f"{process.stderr[-3000:]}"
            )

        # Validate temporary outputs before publishing them.
        corrected_ok, corrected_message = validate_image(
            temp_corrected,
            input_path,
        )

        if not corrected_ok:
            raise RuntimeError(
                f"Corrected MRI failed validation: {corrected_message}"
            )

        bias_ok, bias_message = validate_image(
            temp_biasfield,
            input_path,
        )

        if not bias_ok:
            raise RuntimeError(
                f"Bias field failed validation: {bias_message}"
            )

        # Atomically move validated outputs to final locations.
        temp_corrected.replace(corrected_path)
        temp_biasfield.replace(biasfield_path)

        # Record output metrics.
        image = nib.load(str(corrected_path))
        data = image.get_fdata(dtype=np.float32)

        result["shape"] = str(image.shape)
        result["voxel_spacing"] = str(
            image.header.get_zooms()[:3]
        )
        result["corrected_mean"] = float(np.mean(data))
        result["corrected_std"] = float(np.std(data))

        result["status"] = "SUCCESS"
        result["message"] = "N4 completed; outputs passed validation"

        print(f"SUCCESS: {subject}", flush=True)

    except subprocess.TimeoutExpired:
        result["message"] = "N4 timed out after 30 minutes"

    except Exception as exc:
        result["message"] = str(exc)

    finally:
        temp_corrected.unlink(missing_ok=True)
        temp_biasfield.unlink(missing_ok=True)

        result["finished_at"] = datetime.now(
            timezone.utc
        ).isoformat()

    if result["status"] == "FAILED":
        print(
            f"FAILED: {subject} - {result['message']}",
            flush=True,
        )

    return result


# ============================================================
# MAIN PIPELINE
# ============================================================

def main() -> None:

    if not Path(N4_EXECUTABLE).is_file():
        print("ERROR: N4BiasFieldCorrection executable not found.")
        sys.exit(1)

    if not INPUT_DIR.exists():
        print(f"ERROR: Input directory not found: {INPUT_DIR}")
        sys.exit(1)

    scans = sorted(
        INPUT_DIR.glob("sub-*/anat/*_T1w.nii.gz")
    )

    if not scans:
        print("ERROR: No T1 MRI scans found.")
        sys.exit(1)

    print("=" * 65)
    print("NEURAVIA - NEUROCON N4 PREPROCESSING")
    print("=" * 65)

    print(f"Input scans: {len(scans)}")
    print(f"N4 executable: {N4_EXECUTABLE}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Report: {REPORT_FILE}")

    print("\nStarting preprocessing...\n")

    rows = []

    for index, scan in enumerate(scans, start=1):

        print(
            f"\n[{index}/{len(scans)}]",
            flush=True,
        )

        result = process_scan(scan)
        rows.append(result)

        # Save report after every participant.
        save_report(rows)

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    success = sum(
        row["status"] == "SUCCESS"
        for row in rows
    )

    skipped = sum(
        row["status"] == "SKIPPED_VALID"
        for row in rows
    )

    failed = sum(
        row["status"] == "FAILED"
        for row in rows
    )

    print("\n" + "=" * 65)
    print("PREPROCESSING SUMMARY")
    print("=" * 65)

    print(f"Total scans: {len(scans)}")
    print(f"Successful: {success}")
    print(f"Already validated: {skipped}")
    print(f"Failed: {failed}")

    print(f"\nCSV report: {REPORT_FILE}")

    if failed:
        print("\nWARNING: Some scans failed. Inspect the CSV report.")
        sys.exit(1)

    print("\nAll scans have valid preprocessing outputs.")


if __name__ == "__main__":
    main()
