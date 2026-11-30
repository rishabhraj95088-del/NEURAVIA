from pathlib import Path

import nibabel as nib
import numpy as np

BASE = Path("dataset/processed/imaging/mri")

MRI = BASE / "neurocon_mni_affine/sub-patient032030/sub-patient032030_Warped.nii.gz"
MASK = BASE / "neurocon_mni_affine/sub-patient032030/sub-patient032030_registered_mask.nii.gz"

OUT = BASE / "neurocon_atropos_test"

SEG = OUT / "patient032030_segmentation.nii.gz"

POSTERIORS = [
    OUT / f"patient032030_posterior{i:02d}.nii.gz"
    for i in range(1, 4)
]

print("=" * 65)
print("NEURAVIA | ATROPOS SEGMENTATION VALIDATION")
print("=" * 65)

mri_img = nib.load(str(MRI))
mask_img = nib.load(str(MASK))
seg_img = nib.load(str(SEG))

mri = mri_img.get_fdata(dtype=np.float32)
mask = mask_img.get_fdata(dtype=np.float32) > 0
seg = seg_img.get_fdata()

posteriors = [
    nib.load(str(path)).get_fdata(dtype=np.float32)
    for path in POSTERIORS
]

checks = {
    "MRI and segmentation dimensions match":
        mri.shape == seg.shape,

    "MRI and mask dimensions match":
        mri.shape == mask.shape,

    "Segmentation affine matches MRI":
        np.allclose(seg_img.affine, mri_img.affine),

    "Mask affine matches MRI":
        np.allclose(mask_img.affine, mri_img.affine),

    "MRI contains finite values":
        np.isfinite(mri).all(),

    "Segmentation contains finite values":
        np.isfinite(seg).all(),

    "Posterior images contain finite values":
        all(np.isfinite(p).all() for p in posteriors),
}

print("\nTECHNICAL CHECKS")

for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

labels = np.unique(seg)

print("\nSEGMENTATION LABELS:", labels)

print("\nCLASS STATISTICS")

for label in [1, 2, 3]:
    region = mask & (seg == label)
    values = mri[region]

    if len(values) == 0:
        print(f"Class {label}: EMPTY")
        continue

    print(f"\nClass {label}")
    print("Voxel count:", len(values))
    print("Percentage:", round(100 * len(values) / mask.sum(), 2))
    print("Mean MRI intensity:", round(float(values.mean()), 3))
    print("Median MRI intensity:", round(float(np.median(values)), 3))

print("\nPOSTERIOR PROBABILITY CHECK")

posterior_sum = np.sum(posteriors, axis=0)

print("Mean posterior sum inside mask:",
      float(posterior_sum[mask].mean()))

print("Minimum posterior sum inside mask:",
      float(posterior_sum[mask].min()))

print("Maximum posterior sum inside mask:",
      float(posterior_sum[mask].max()))

print("Mean posterior outside mask:",
      float(posterior_sum[~mask].mean()) if (~mask).any() else "N/A")

print("\nLABEL CONSISTENCY")

posterior_stack = np.stack(posteriors, axis=-1)
predicted_labels = np.argmax(posterior_stack, axis=-1) + 1

agreement = np.mean(
    predicted_labels[mask] == seg[mask]
)

print("Argmax agreement with segmentation:",
      round(float(agreement * 100), 2), "%")

print("\nOVERALL TECHNICAL CHECK:",
      "PASS" if all(checks.values()) else "FAIL")

print("=" * 65)
