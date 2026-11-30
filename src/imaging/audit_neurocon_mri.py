from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path("dataset/raw/imaging/mri/neurocon/neurocon")
OUTPUT = Path("reports/neurocon_mri_quality_audit.csv")

records = []

files = sorted(ROOT.glob("sub-*/anat/*_T1w.nii.gz"))

for path in files:
    record = {
        "filename": path.name,
        "status": "OK",
        "shape": None,
        "spacing": None,
        "voxel_count": None,
        "finite_percent": None,
        "intensity_min": None,
        "intensity_max": None,
        "intensity_mean": None,
        "intensity_std": None,
    }

    try:
        image = nib.load(str(path))
        data = image.get_fdata(dtype=np.float32)

        finite = np.isfinite(data)

        record["shape"] = str(data.shape)
        record["spacing"] = str(image.header.get_zooms()[:3])
        record["voxel_count"] = data.size
        record["finite_percent"] = finite.mean() * 100

        if not finite.any():
            raise ValueError("No finite voxels")

        values = data[finite]

        record["intensity_min"] = float(values.min())
        record["intensity_max"] = float(values.max())
        record["intensity_mean"] = float(values.mean())
        record["intensity_std"] = float(values.std())

        if values.std() == 0:
            record["status"] = "WARNING_CONSTANT_IMAGE"

    except Exception as error:
        record["status"] = f"ERROR: {error}"

    records.append(record)

df = pd.DataFrame(records)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nNEUROCON MRI QUALITY AUDIT")
print("=" * 45)
print("Total scans:", len(df))
print("Successful:", (df["status"] == "OK").sum())
print("Warnings:", df["status"].str.startswith("WARNING").sum())
print("Errors:", df["status"].str.startswith("ERROR").sum())
print("\nImage dimensions:")
print(df["shape"].value_counts())
print("\nVoxel spacing:")
print(df["spacing"].value_counts())
print("\nAudit saved to:", OUTPUT)
