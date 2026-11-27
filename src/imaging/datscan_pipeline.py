
from pathlib import Path
import csv
import numpy as np
import nibabel as nib
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "dataset/raw/datscan"
OUTPUT_DIR = ROOT / "dataset/processed/imaging"
OUTPUT_FILE = OUTPUT_DIR / "datscan_features.csv"

SUPPORTED = (".nii", ".nii.gz", ".mha", ".mhd", ".nrrd")


def load_image(path):
    name = path.name.lower()

    if name.endswith((".nii", ".nii.gz")):
        image = nib.load(str(path))
        shape = image.shape
        spacing = nib.affines.voxel_sizes(image.affine)

        if len(shape) != 3:
            raise ValueError(f"Expected 3D image, got {shape}")

        data = np.asarray(image.dataobj, dtype=np.float32)

    else:
        image = sitk.ReadImage(str(path))

        if image.GetDimension() != 3:
            raise ValueError("Expected 3D image")

        shape = tuple(reversed(image.GetSize()))
        spacing = image.GetSpacing()
        data = np.asarray(
            sitk.GetArrayViewFromImage(image),
            dtype=np.float32
        )

    return data, shape, spacing


def extract_features(path):
    data, shape, spacing = load_image(path)

    finite = np.isfinite(data)

    if not finite.any():
        raise ValueError("No finite image values")

    values = data[finite]

    if values.size < 100:
        raise ValueError("Insufficient voxel count")

    return {
        "file_name": path.name,
        "relative_path": str(path.relative_to(INPUT_DIR)),
        "shape": "x".join(map(str, shape)),
        "spacing": "x".join(f"{x:.4f}" for x in spacing),
        "voxel_count": int(data.size),
        "nonfinite_voxels": int((~finite).sum()),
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

    files = [
        path for path in INPUT_DIR.rglob("*")
        if path.is_file() and path.name.lower().endswith(SUPPORTED)
    ] if INPUT_DIR.exists() else []

    results = []

    print(f"Found {len(files)} candidate DaTscan files.")

    for index, path in enumerate(files, start=1):
        print(f"[{index}/{len(files)}] {path.name}")

        try:
            result = extract_features(path)
        except Exception as exc:
            result = {
                "file_name": path.name,
                "relative_path": str(path.relative_to(INPUT_DIR)),
                "shape": "",
                "spacing": "",
                "voxel_count": 0,
                "nonfinite_voxels": 0,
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
        "file_name", "relative_path", "shape", "spacing",
        "voxel_count", "nonfinite_voxels", "intensity_min",
        "intensity_max", "intensity_mean", "intensity_std",
        "intensity_median", "intensity_p01", "intensity_p99",
        "status", "error"
    ]

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)

    print("\n========== DATSCAN PREPROCESSING ==========")
    print("Discovered:", len(files))
    print("Processed:", sum(r["status"] == "OK" for r in results))
    print("Failed:", sum(r["status"] == "ERROR" for r in results))
    print("Output:", OUTPUT_FILE)
    print("===========================================\n")


if __name__ == "__main__":
    main()
