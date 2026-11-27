
from pathlib import Path
import csv
import gzip
import numpy as np
import nibabel as nib
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "dataset/raw/mri"
OUTPUT_DIR = ROOT / "dataset/processed/imaging"
OUTPUT_FILE = OUTPUT_DIR / "mri_features.csv"

SUPPORTED = (".nii", ".nii.gz", ".mha", ".mhd", ".nrrd")


def load_nifti(path):
    image = nib.load(str(path))
    shape = image.shape
    spacing = nib.affines.voxel_sizes(image.affine)

    # Avoid loading excessively large arrays into RAM.
    if len(shape) not in (3, 4):
        raise ValueError(f"Unsupported image dimensions: {shape}")

    if len(shape) == 4 and shape[3] > 1:
        raise ValueError("4D images require separate review.")

    data = np.asarray(image.dataobj, dtype=np.float32)

    return data, shape, spacing


def load_sitk(path):
    image = sitk.ReadImage(str(path))

    shape = tuple(reversed(image.GetSize()))
    spacing = image.GetSpacing()

    if image.GetDimension() != 3:
        raise ValueError(f"Expected 3D image, got {shape}")

    data = sitk.GetArrayViewFromImage(image)
    data = np.asarray(data, dtype=np.float32)

    return data, shape, spacing


def extract_features(path):
    name = path.name.lower()

    if name.endswith(".nii") or name.endswith(".nii.gz"):
        data, shape, spacing = load_nifti(path)
    else:
        data, shape, spacing = load_sitk(path)

    finite = np.isfinite(data)
    finite_count = int(finite.sum())

    if finite_count == 0:
        raise ValueError("Image contains no finite voxels.")

    values = data[finite]

    if values.size < 100:
        raise ValueError("Image has too few voxels.")

    return {
        "file_name": path.name,
        "relative_path": str(path.relative_to(INPUT_DIR)),
        "format": "NIfTI" if name.endswith((".nii", ".nii.gz")) else "Other",
        "shape": "x".join(map(str, shape)),
        "spacing": "x".join(f"{x:.4f}" for x in spacing),
        "voxel_count": int(data.size),
        "finite_voxel_count": finite_count,
        "nonfinite_voxel_count": int(data.size - finite_count),
        "intensity_min": float(values.min()),
        "intensity_max": float(values.max()),
        "intensity_mean": float(values.mean()),
        "intensity_std": float(values.std()),
        "intensity_median": float(np.median(values)),
        "intensity_p01": float(np.percentile(values, 1)),
        "intensity_p99": float(np.percentile(values, 99)),
        "status": "OK",
        "error": "",
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_DIR.exists():
        print(f"MRI directory not found: {INPUT_DIR}")
        return

    files = [
        p for p in INPUT_DIR.rglob("*")
        if p.is_file() and p.name.lower().endswith(SUPPORTED)
    ]

    results = []

    print(f"Found {len(files)} candidate MRI files.")

    for index, path in enumerate(files, start=1):
        print(f"[{index}/{len(files)}] Processing: {path.name}")

        try:
            result = extract_features(path)
        except Exception as exc:
            result = {
                "file_name": path.name,
                "relative_path": str(path.relative_to(INPUT_DIR)),
                "format": "Unknown",
                "shape": "",
                "spacing": "",
                "voxel_count": 0,
                "finite_voxel_count": 0,
                "nonfinite_voxel_count": 0,
                "intensity_min": "",
                "intensity_max": "",
                "intensity_mean": "",
                "intensity_std": "",
                "intensity_median": "",
                "intensity_p01": "",
                "intensity_p99": "",
                "status": "ERROR",
                "error": str(exc),
            }

        results.append(result)

    columns = [
        "file_name", "relative_path", "format", "shape", "spacing",
        "voxel_count", "finite_voxel_count", "nonfinite_voxel_count",
        "intensity_min", "intensity_max", "intensity_mean",
        "intensity_std", "intensity_median", "intensity_p01",
        "intensity_p99", "status", "error"
    ]

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)

    successful = sum(r["status"] == "OK" for r in results)

    print("\n========== MRI PREPROCESSING ==========")
    print("Files discovered:", len(files))
    print("Successfully processed:", successful)
    print("Failed:", len(files) - successful)
    print("Features saved:", OUTPUT_FILE)
    print("=======================================\n")


if __name__ == "__main__":
    main()
