
from __future__ import annotations

import csv
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage


# ============================================================
# NEURAVIA - Neurocon SynthStrip Production Pipeline
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    ROOT / "dataset/processed/imaging/mri/neurocon_n4/corrected"
)

OUTPUT_DIR = (
    ROOT / "dataset/processed/imaging/mri/neurocon_synthstrip"
)

BRAIN_DIR = OUTPUT_DIR / "brain"
MASK_DIR = OUTPUT_DIR / "masks"

SIF_FILE = ROOT / "tools/synthstrip/synthstrip_1.8.sif"

REPORT_DIR = ROOT / "reports"
REPORT_FILE = REPORT_DIR / "neurocon_synthstrip_processing.csv"
LOG_DIR = REPORT_DIR / "neurocon_synthstrip_logs"

THREADS = 4
TIMEOUT_SECONDS = 1800
EXPECTED_SCANS = 43


# ============================================================
# INITIALIZATION
# ============================================================

def initialize():
    for directory in [
        BRAIN_DIR,
        MASK_DIR,
        REPORT_DIR,
        LOG_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    if not SIF_FILE.is_file():
        raise FileNotFoundError(f"SynthStrip container missing: {SIF_FILE}")

    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(f"Input directory missing: {INPUT_DIR}")

    result = subprocess.run(
        ["apptainer", "--version"],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError("Apptainer is not available.")

    print("NEURAVIA SynthStrip pipeline initialized")
    print("Container:", SIF_FILE)
    print("Apptainer:", result.stdout.strip())


# ============================================================
# QUALITY VALIDATION
# ============================================================

def validate_outputs(input_file: Path, brain_file: Path, mask_file: Path):
    original = nib.load(str(input_file))
    brain = nib.load(str(brain_file))
    mask = nib.load(str(mask_file))

    if original.shape != brain.shape or original.shape != mask.shape:
        raise ValueError("MRI dimensions do not match.")

    if not np.allclose(original.affine, brain.affine, atol=1e-5):
        raise ValueError("Extracted MRI affine mismatch.")

    if not np.allclose(original.affine, mask.affine, atol=1e-5):
        raise ValueError("Brain mask affine mismatch.")

    brain_data = np.asarray(brain.dataobj)
    mask_data = np.asarray(mask.dataobj)

    if not np.isfinite(brain_data).all():
        raise ValueError("Extracted MRI contains non-finite values.")

    if not np.isfinite(mask_data).all():
        raise ValueError("Mask contains non-finite values.")

    unique_values = np.unique(mask_data)

    if not np.isin(unique_values, [0, 1]).all():
        raise ValueError(f"Mask is not binary: {unique_values}")

    binary_mask = mask_data > 0

    brain_voxels = int(binary_mask.sum())
    total_voxels = int(binary_mask.size)

    if brain_voxels == 0:
        raise ValueError("Empty brain mask.")

    if np.count_nonzero(brain_data) == 0:
        raise ValueError("Empty extracted MRI.")

    outside_nonzero = int(np.count_nonzero(brain_data[~binary_mask]))

    if outside_nonzero != 0:
        raise ValueError("Nonzero voxels detected outside brain mask.")

    # Count 26-connected components.
    structure = np.ones((3, 3, 3), dtype=np.uint8)

    _, component_count = ndimage.label(
        binary_mask,
        structure=structure,
    )

    return {
        "dimensions": str(original.shape),
        "spacing": str(original.header.get_zooms()[:3]),
        "brain_voxels": brain_voxels,
        "mask_coverage_percent": round(
            100 * brain_voxels / total_voxels, 3
        ),
        "connected_components": int(component_count),
        "outside_mask_nonzero_voxels": outside_nonzero,
        "brain_mean_intensity": round(float(brain_data.mean()), 4),
        "brain_std_intensity": round(float(brain_data.std()), 4),
        "validation": "PASS",
    }


# ============================================================
# PROCESS ONE MRI
# ============================================================

def process_scan(input_file: Path):

    subject = input_file.name.removesuffix("_T1w_n4.nii.gz")

    brain_file = BRAIN_DIR / f"{subject}_brain.nii.gz"
    mask_file = MASK_DIR / f"{subject}_mask.nii.gz"

    temp_brain = BRAIN_DIR / f"{subject}_brain.tmp.nii.gz"
    temp_mask = MASK_DIR / f"{subject}_mask.tmp.nii.gz"

    log_file = LOG_DIR / f"{subject}.log"

    start_time = time.time()

    record = {
        "subject": subject,
        "input_file": str(input_file.relative_to(ROOT)),
        "status": "FAILED",
        "validation": "NOT_RUN",
        "error": "",
        "duration_seconds": 0,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    try:

        # Resume safely if both existing outputs pass QC.
        if brain_file.exists() and mask_file.exists():
            try:
                metrics = validate_outputs(
                    input_file,
                    brain_file,
                    mask_file,
                )

                record.update(metrics)
                record["status"] = "SKIPPED_VALID_EXISTING"
                print(f"[SKIP] {subject}: existing outputs passed QC")

                return record

            except Exception:
                print(f"[REPROCESS] {subject}: existing outputs failed QC")

        # Remove incomplete temporary outputs.
        temp_brain.unlink(missing_ok=True)
        temp_mask.unlink(missing_ok=True)

        command = [
            "apptainer",
            "run",
            str(SIF_FILE),
            "-i",
            str(input_file),
            "-o",
            str(temp_brain),
            "-m",
            str(temp_mask),
            "-t",
            str(THREADS),
        ]

        print(f"\n[PROCESSING] {subject}")

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
        )

        with open(log_file, "w", encoding="utf-8") as log:
            log.write("COMMAND:\n")
            log.write(" ".join(command))
            log.write("\n\nSTDOUT:\n")
            log.write(result.stdout)
            log.write("\n\nSTDERR:\n")
            log.write(result.stderr)

        if result.returncode != 0:
            raise RuntimeError(
                f"SynthStrip returned exit code {result.returncode}. "
                f"See {log_file}"
            )

        if not temp_brain.is_file() or not temp_mask.is_file():
            raise FileNotFoundError("SynthStrip did not generate both outputs.")

        # Validate temporary files before publishing them.
        metrics = validate_outputs(
            input_file,
            temp_brain,
            temp_mask,
        )

        # Atomically move validated outputs into their final locations.
        os.replace(temp_brain, brain_file)
        os.replace(temp_mask, mask_file)

        record.update(metrics)
        record["status"] = "SUCCESS"

        print(
            f"[SUCCESS] {subject} | "
            f"Coverage: {metrics['mask_coverage_percent']}% | "
            f"Components: {metrics['connected_components']}"
        )

    except subprocess.TimeoutExpired:
        record["error"] = "Processing timed out."
        print(f"[TIMEOUT] {subject}")

    except Exception as exc:
        record["error"] = str(exc)
        print(f"[FAILED] {subject}: {exc}")

    finally:
        temp_brain.unlink(missing_ok=True)
        temp_mask.unlink(missing_ok=True)

        record["duration_seconds"] = round(
            time.time() - start_time, 2
        )

    return record


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    initialize()

    input_files = sorted(
        INPUT_DIR.glob("sub-*_T1w_n4.nii.gz")
    )

    print("\n" + "=" * 60)
    print("NEURAVIA NEUROCON SYNTHSTRIP")
    print("=" * 60)

    print("Input scans:", len(input_files))
    print("Expected scans:", EXPECTED_SCANS)
    print("Threads:", THREADS)
    print("Mode: CPU")
    print("Output:", OUTPUT_DIR)

    if len(input_files) != EXPECTED_SCANS:
        print(
            f"WARNING: Expected {EXPECTED_SCANS} scans, "
            f"but found {len(input_files)}."
        )

    if not input_files:
        raise RuntimeError("No N4-corrected MRI scans found.")

    records = []

    for index, input_file in enumerate(input_files, start=1):

        print(f"\nScan {index}/{len(input_files)}")

        record = process_scan(input_file)
        records.append(record)

        # Save report after every scan to preserve progress.
        fieldnames = sorted({
            key
            for item in records
            for key in item.keys()
        })

        with open(
            REPORT_FILE,
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames,
            )

            writer.writeheader()
            writer.writerows(records)

    # Final summary.
    success = sum(
        r["status"] == "SUCCESS" for r in records
    )

    skipped = sum(
        r["status"] == "SKIPPED_VALID_EXISTING" for r in records
    )

    failed = sum(
        r["status"] == "FAILED" for r in records
    )

    print("\n" + "=" * 60)
    print("NEURAVIA SYNTHSTRIP SUMMARY")
    print("=" * 60)

    print("Total scans:", len(records))
    print("New successes:", success)
    print("Existing valid outputs:", skipped)
    print("Failures:", failed)

    print("\nProcessing report:", REPORT_FILE)
    print("Brain images:", BRAIN_DIR)
    print("Brain masks:", MASK_DIR)
    print("Logs:", LOG_DIR)

    if failed:
        print("\nWARNING: Some scans failed. Inspect the CSV and logs.")
    else:
        print("\nAll discovered scans passed processing and validation.")


if __name__ == "__main__":
    main()
