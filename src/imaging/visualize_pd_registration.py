
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

BASE = Path("dataset/processed/imaging/mri/neurocon_registration_test")

subjects = ["patient032044", "patient032033"]

for subject in subjects:
    mri = nib.load(
        str(BASE / f"{subject}_Warped.nii.gz")
    ).get_fdata()

    mask = nib.load(
        str(BASE / f"{subject}_registered_mask.nii.gz")
    ).get_fdata() > 0.5

    fig, axes = plt.subplots(3, 2, figsize=(12, 15))

    slices = [
        ("Axial", mri[:, :, mri.shape[2] // 2],
         mask[:, :, mask.shape[2] // 2]),

        ("Coronal", mri[:, mri.shape[1] // 2, :],
         mask[:, mask.shape[1] // 2, :]),

        ("Sagittal", mri[mri.shape[0] // 2, :, :],
         mask[mask.shape[0] // 2, :, :]),
    ]

    for row, (name, image, brain_mask) in enumerate(slices):
        image = np.rot90(image)
        brain_mask = np.rot90(brain_mask)

        axes[row, 0].imshow(image, cmap="gray")
        axes[row, 0].set_title(f"{name}: Registered MRI")

        axes[row, 1].imshow(image, cmap="gray")
        axes[row, 1].contour(
            brain_mask.astype(float),
            levels=[0.5],
            colors="red",
            linewidths=0.8
        )
        axes[row, 1].set_title(f"{name}: MRI + brain mask")

    for ax in axes.flat:
        ax.axis("off")

    plt.suptitle(f"NEURAVIA — {subject} Registration QC")
    plt.tight_layout()

    output = BASE / f"{subject}_registration_qc.png"
    plt.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", output)
