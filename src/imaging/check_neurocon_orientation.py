from pathlib import Path
import nibabel as nib
import pandas as pd

ROOT = Path("dataset/raw/imaging/mri/neurocon/neurocon")

records = []

for path in sorted(ROOT.glob("sub-*/anat/*_T1w.nii.gz")):
    try:
        image = nib.load(str(path))

        records.append({
            "filename": path.name,
            "orientation": "".join(
                nib.aff2axcodes(image.affine)
            ),
            "shape": str(image.shape),
            "affine_determinant": float(
                image.affine[:3, :3].__det__()
                if False else 0
            ),
        })

    except Exception as error:
        print("ERROR:", path.name, error)

df = pd.DataFrame(records)

print("\nMRI ORIENTATION AUDIT")
print("=" * 40)
print("Total scans:", len(df))
print("\nOrientation distribution:")
print(df["orientation"].value_counts())

print("\nIndividual scans:")
print(df[["filename", "orientation"]].to_string(index=False))
