
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

BASE = Path("dataset/processed/imaging/mri/neurocon_registration_test")

template = nib.load(
    "dataset/external/templates/MNI152NLin2009cAsym/MNI152_T1w_brain.nii.gz"
).get_fdata()

registered = nib.load(
    str(BASE / "control032014_Warped.nii.gz")
).get_fdata()

mask = nib.load(
    str(BASE / "control032014_registered_mask.nii.gz")
).get_fdata() > 0.5

slices = [
    ("Axial", lambda a: a[:, :, a.shape[2] // 2]),
    ("Coronal", lambda a: a[:, a.shape[1] // 2, :]),
    ("Sagittal", lambda a: a[a.shape[0] // 2, :, :]),
]

fig, axes = plt.subplots(3, 3, figsize=(15, 15))

for row, (name, extract) in enumerate(slices):
    fixed = np.rot90(extract(template))
    moving = np.rot90(extract(registered))
    brain_mask = np.rot90(extract(mask))

    axes[row, 0].imshow(fixed, cmap="gray")
    axes[row, 0].set_title(f"{name}: MNI template")

    axes[row, 1].imshow(moving, cmap="gray")
    axes[row, 1].set_title(f"{name}: Registered MRI")

    axes[row, 2].imshow(moving, cmap="gray")
    axes[row, 2].contour(
        brain_mask.astype(float),
        levels=[0.5],
        colors="red",
        linewidths=0.8
    )
    axes[row, 2].set_title(f"{name}: MRI + brain mask")

for ax in axes.flat:
    ax.axis("off")

plt.suptitle("NEURAVIA — Registration and Brain Mask QC")
plt.tight_layout()

output = BASE / "control032014_registration_qc_v2.png"
plt.savefig(output, dpi=180, bbox_inches="tight")

print("Saved:", output)
