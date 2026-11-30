from pathlib import Path
import nibabel as nib
import shutil
import csv
import struct
import json

ROOT = Path("dataset/raw/imaging/mri/taowu/Taowu_version-1.0/taowu")
OUTPUT = Path("dataset/processed/imaging/mri/taowu_bold_normalized")
REPORT = Path("reports/taowu_bold_normalization.csv")

OUTPUT.mkdir(parents=True, exist_ok=True)
REPORT.parent.mkdir(parents=True, exist_ok=True)

files = sorted(ROOT.glob("sub-*/func/*_bold.nii.gz"))
results = []

for source in files:
    subject = source.parent.parent.name
    destination = OUTPUT / subject / f"{subject}_task-resting_bold.nii"
    metadata_path = source.with_name(source.name.removesuffix(".nii.gz") + ".json")

    destination.parent.mkdir(parents=True, exist_ok=True)

    try:
        with source.open("rb") as f:
            header = f.read(4)

        if struct.unpack("<i", header)[0] != 348:
            raise ValueError("Invalid uncompressed NIfTI-1 header")

        # Copy original bytes without modifying image data.
        if not destination.exists():
            shutil.copyfile(source, destination)

        img = nib.load(str(destination), mmap=True)

        if len(img.shape) != 4 or img.shape[-1] != 239:
            raise ValueError(f"Unexpected dimensions: {img.shape}")

        actual_tr = float(img.header.get_zooms()[3])

        with metadata_path.open() as f:
            metadata = json.load(f)

        json_tr = float(metadata["RepetitionTime"])

        results.append({
            "subject_id": subject,
            "status": "SUCCESS",
            "dimensions": str(img.shape),
            "nifti_tr_seconds": actual_tr,
            "json_tr_seconds": json_tr,
            "tr_difference_seconds": round(actual_tr - json_tr, 6),
            "output": str(destination),
            "error": ""
        })

        print(f"SUCCESS: {subject} | TR={actual_tr:.6f}")

    except Exception as exc:
        results.append({
            "subject_id": subject,
            "status": "FAILED",
            "dimensions": "",
            "nifti_tr_seconds": "",
            "json_tr_seconds": "",
            "tr_difference_seconds": "",
            "output": "",
            "error": str(exc)
        })
        print(f"FAILED: {subject}: {exc}")

if results:
    with REPORT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

print("\n========== TAOWU NORMALIZATION ==========")
print("Successful:", sum(r["status"] == "SUCCESS" for r in results))
print("Failed:", sum(r["status"] == "FAILED" for r in results))
print("Report:", REPORT)
