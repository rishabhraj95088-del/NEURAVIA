
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import time
import traceback

import nibabel as nib
import numpy as np
import pandas as pd


# ============================================================
# NEURAVIA - AFFINE MRI REGISTRATION PIPELINE
# ============================================================

ROOT = Path("dataset")

MRI_DIR = ROOT / "processed/imaging/mri/neurocon_synthstrip/brain"
MASK_DIR = ROOT / "processed/imaging/mri/neurocon_synthstrip/masks"

TEMPLATE_DIR = ROOT / "external/templates/MNI152NLin2009cAsym"

FIXED = TEMPLATE_DIR / "MNI152_T1w_brain.nii.gz"
FIXED_MASK = TEMPLATE_DIR / "MNI152_brain_mask.nii.gz"

# Separate output directory: existing full-SyN results are untouched.
OUTPUT_DIR = ROOT / "processed/imaging/mri/neurocon_mni_affine"

REPORT = Path("reports/neurocon_mni_affine_registration.csv")
LOG_DIR = Path("reports/neurocon_mni_affine_logs")

ANTS_QUICK = "/usr/lib/ants/antsRegistrationSyNQuick.sh"
ANTS_APPLY = "/usr/lib/ants/antsApplyTransforms"

THREADS = 4
TIMEOUT = 900

REPORT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

ENV = os.environ.copy()
ENV["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(THREADS)

REPORT_COLUMNS = [
    "subject",
    "method",
    "status",
    "message",
    "duration_seconds",
    "mask_coverage_percent",
    "mri_template_match",
    "mask_template_match",
    "mri_finite",
    "mask_finite",
    "mask_binary",
    "qc_pass",
]


# ============================================================
# OUTPUT PATHS
# ============================================================

def get_paths(subject):

    subject_dir = OUTPUT_DIR / subject
    subject_dir.mkdir(parents=True, exist_ok=True)

    prefix = subject_dir / f"{subject}_"

    return {
        "directory": subject_dir,
        "warped": Path(str(prefix) + "Warped.nii.gz"),
        "affine": Path(str(prefix) + "0GenericAffine.mat"),
        "inverse_warped": Path(str(prefix) + "InverseWarped.nii.gz"),
        "registered_mask": subject_dir / f"{subject}_registered_mask.nii.gz",
        "log": LOG_DIR / f"{subject}.log",
    }


# ============================================================
# TECHNICAL QUALITY CONTROL
# ============================================================

def validate_outputs(paths, template):

    required = [
        paths["warped"],
        paths["affine"],
        paths["registered_mask"],
    ]

    if not all(path.is_file() and path.stat().st_size > 0
               for path in required):
        raise RuntimeError("Required registration outputs are missing or empty.")

    mri = nib.load(str(paths["warped"]))
    mask = nib.load(str(paths["registered_mask"]))

    mri_data = mri.get_fdata(dtype=np.float32)
    mask_data = mask.get_fdata(dtype=np.float32)

    mri_match = (
        mri.shape == template.shape
        and np.allclose(mri.affine, template.affine, atol=1e-4)
    )

    mask_match = (
        mask.shape == template.shape
        and np.allclose(mask.affine, template.affine, atol=1e-4)
    )

    mri_finite = bool(np.isfinite(mri_data).all())
    mask_finite = bool(np.isfinite(mask_data).all())

    unique_values = np.unique(mask_data)

    mask_binary = bool(
        np.all(np.isin(unique_values, [0.0, 1.0]))
    )

    brain_voxels = int(np.count_nonzero(mask_data > 0))
    coverage = float(np.mean(mask_data > 0) * 100)

    if not all([
        mri_match,
        mask_match,
        mri_finite,
        mask_finite,
        mask_binary,
        brain_voxels > 0,
        np.any(mri_data != 0),
    ]):
        raise RuntimeError(
            "Technical QC failed: check geometry, finite values and mask."
        )

    return {
        "mask_coverage_percent": round(coverage, 3),
        "mri_template_match": mri_match,
        "mask_template_match": mask_match,
        "mri_finite": mri_finite,
        "mask_finite": mask_finite,
        "mask_binary": mask_binary,
        "qc_pass": True,
    }


# ============================================================
# REPORT MANAGEMENT
# ============================================================

def load_previous_records():

    if not REPORT.exists():
        return {}

    df = pd.read_csv(REPORT)

    records = {}

    for _, row in df.iterrows():
        records[str(row["subject"])] = row.to_dict()

    return records


def save_report(records):

    df = pd.DataFrame(
        list(records.values()),
        columns=REPORT_COLUMNS,
    )

    temporary_report = REPORT.with_suffix(".tmp")

    df.to_csv(temporary_report, index=False)
    temporary_report.replace(REPORT)


# ============================================================
# SINGLE PARTICIPANT REGISTRATION
# ============================================================

def process_subject(scan, template, fixed_mask):

    subject = scan.name.replace("_brain.nii.gz", "")

    mask = MASK_DIR / f"{subject}_mask.nii.gz"

    paths = get_paths(subject)

    started = time.perf_counter()

    record = {
        "subject": subject,
        "method": "Rigid + Affine",
        "status": "FAILED",
        "message": "",
        "duration_seconds": 0,
        "mask_coverage_percent": np.nan,
        "mri_template_match": False,
        "mask_template_match": False,
        "mri_finite": False,
        "mask_finite": False,
        "mask_binary": False,
        "qc_pass": False,
    }

    print(f"\nProcessing: {subject}")

    try:

        if not scan.is_file():
            raise FileNotFoundError(f"MRI missing: {scan}")

        if not mask.is_file():
            raise FileNotFoundError(f"Brain mask missing: {mask}")

        # Check existing outputs before deciding to skip.
        try:
            qc = validate_outputs(paths, template)

            record.update(qc)
            record["status"] = "SUCCESS"
            record["message"] = "Existing outputs passed QC; skipped."

            print("SKIPPED: Existing valid registration.")

            return record

        except Exception:
            pass

        # ----------------------------------------------------
        # RIGID + AFFINE REGISTRATION
        # ----------------------------------------------------

        command = [
            ANTS_QUICK,
            "-d", "3",
            "-f", str(FIXED),
            "-m", str(scan),
            "-x", f"{FIXED_MASK},{mask}",
            "-t", "a",
            "-p", "f",
            "-n", str(THREADS),
            "-y", "1",
            "-o", str(paths["directory"] / f"{subject}_"),
        ]

        with open(paths["log"], "w") as log:

            subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=TIMEOUT,
                env=ENV,
            )

        # ----------------------------------------------------
        # TRANSFORM BINARY BRAIN MASK
        # ----------------------------------------------------

        if not paths["affine"].exists():
            raise RuntimeError("Affine transformation file missing.")

        mask_command = [
            ANTS_APPLY,
            "-d", "3",
            "-i", str(mask),
            "-r", str(FIXED),
            "-o", str(paths["registered_mask"]),
            "-n", "NearestNeighbor",
            "-t", str(paths["affine"]),
        ]

        with open(paths["log"], "a") as log:

            subprocess.run(
                mask_command,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=TIMEOUT,
                env=ENV,
            )

        # ----------------------------------------------------
        # VALIDATE OUTPUTS
        # ----------------------------------------------------

        qc = validate_outputs(paths, template)

        record.update(qc)
        record["status"] = "SUCCESS"
        record["message"] = "Affine registration and technical QC passed."

        print(
            "SUCCESS | Coverage:",
            qc["mask_coverage_percent"],
            "%",
        )

    except Exception as exc:

        record["status"] = "FAILED"
        record["message"] = str(exc)

        print("FAILED:", exc)

        with open(paths["log"], "a") as log:
            log.write("\n\n")
            log.write(traceback.format_exc())

    finally:

        record["duration_seconds"] = round(
            time.perf_counter() - started, 2
        )

    return record


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="NEURAVIA affine MRI registration pipeline"
    )

    parser.add_argument(
        "--subject",
        type=str,
        default=None,
        help="Process only one participant, e.g. sub-patient032030",
    )

    args = parser.parse_args()

    if not Path(ANTS_QUICK).exists():
        raise FileNotFoundError(f"ANTs executable missing: {ANTS_QUICK}")

    if not Path(ANTS_APPLY).exists():
        raise FileNotFoundError(f"ANTs executable missing: {ANTS_APPLY}")

    if not FIXED.exists() or not FIXED_MASK.exists():
        raise FileNotFoundError("MNI template or template mask missing.")

    template = nib.load(str(FIXED))
    fixed_mask = nib.load(str(FIXED_MASK))

    if template.shape != fixed_mask.shape:
        raise RuntimeError("Template and template mask dimensions differ.")

    if not np.allclose(template.affine, fixed_mask.affine):
        raise RuntimeError("Template and template mask affine differ.")

    scans = sorted(MRI_DIR.glob("sub-*_brain.nii.gz"))

    if args.subject:
        scans = [
            scan for scan in scans
            if scan.name == f"{args.subject}_brain.nii.gz"
        ]

    if not scans:
        raise RuntimeError("No matching MRI scans found.")

    records = load_previous_records()

    print("=" * 65)
    print("NEURAVIA | RIGID + AFFINE MRI REGISTRATION")
    print("=" * 65)
    print("Participants:", len(scans))
    print("Threads:", THREADS)
    print("Timeout:", TIMEOUT, "seconds")
    print("Output:", OUTPUT_DIR)
    print("Report:", REPORT)
    print("=" * 65)

    for index, scan in enumerate(scans, start=1):

        print(f"\n[{index}/{len(scans)}]")

        result = process_subject(scan, template, fixed_mask)

        records[result["subject"]] = result

        # Preserve progress after each participant.
        save_report(records)

    print("\n" + "=" * 65)
    print("AFFINE REGISTRATION SUMMARY")
    print("=" * 65)

    df = pd.read_csv(REPORT)

    print(df["status"].value_counts(dropna=False))
    print("Participants in report:", len(df))

    successful = df[df["status"] == "SUCCESS"]

    print("Successful:", len(successful))
    print("Failed:", len(df[df["status"] == "FAILED"]))

    if not successful.empty:
        print(
            "Mean processing time:",
            round(successful["duration_seconds"].mean(), 2),
            "seconds",
        )

    print("\nReport:", REPORT)
    print("Outputs:", OUTPUT_DIR)
    print("Logs:", LOG_DIR)


if __name__ == "__main__":
    main()
