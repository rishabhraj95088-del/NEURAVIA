from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

subject = "sub-patient032030"

base = Path("dataset/processed/imaging/mri")

mri_path = (
    base / "neurocon_n4/corrected"
    / f"{subject}_T1w_n4.nii.gz"
)

mask_path = (
    base / "neurocon_synthstrip/masks"
    / f"{subject}_mask.nii.gz"
)

prior_dir = base / "neurocon_tissue_priors_native" / subject

mri = nib.load(mri_path).get_fdata()
mask = nib.load(mask_path).get_fdata() > 0

priors = {
    "GM": nib.load(
        prior_dir / f"{subject}_GM_prior.nii.gz"
    ).get_fdata(),
    "WM": nib.load(
        prior_dir / f"{subject}_WM_prior.nii.gz"
    ).get_fdata(),
    "CSF": nib.load(
        prior_dir / f"{subject}_CSF_prior.nii.gz"
    ).get_fdata(),
}

assert mri.shape == mask.shape
assert all(p.shape == mri.shape for p in priors.values())

# Use the brain-mask centroid for representative slices.
coords = np.round(np.argwhere(mask).mean(axis=0)).astype(int)
x, y, z = coords

planes = [
    ("Axial", [
        (mri[:, :, z].T, mask[:, :, z].T),
        (mri[:, :, z].T, mask[:, :, z].T),
        (mri[:, :, z].T, mask[:, :, z].T),
    ]),
    ("Coronal", [
        (mri[:, y, :].T, mask[:, y, :].T),
        (mri[:, y, :].T, mask[:, y, :].T),
        (mri[:, y, :].T, mask[:, y, :].T),
    ]),
    ("Sagittal", [
        (mri[x, :, :].T, mask[x, :, :].T),
        (mri[x, :, :].T, mask[x, :, :].T),
        (mri[x, :, :].T, mask[x, :, :].T),
    ]),
]

colors = {
    "GM": "Greens",
    "WM": "Blues",
    "CSF": "Reds",
}

fig, axes = plt.subplots(3, 3, figsize=(16, 14))

for row, (plane_name, views) in enumerate(planes):
    for col, tissue in enumerate(["GM", "WM", "CSF"]):
        ax = axes[row, col]

        background, mask_slice = views[col]

        if row == 0:
            prior_slice = priors[tissue][:, :, z].T
        elif row == 1:
            prior_slice = priors[tissue][:, y, :].T
        else:
            prior_slice = priors[tissue][x, :, :].T

        ax.imshow(
            background,
            cmap="gray",
            origin="lower",
            interpolation="nearest"
        )

        overlay = np.ma.masked_where(
            (~mask_slice) | (prior_slice < 0.20),
            prior_slice
        )

        ax.imshow(
            overlay,
            cmap=colors[tissue],
            alpha=0.65,
            vmin=0.20,
            vmax=1.0,
            origin="lower",
            interpolation="nearest"
        )

        ax.contour(
            mask_slice.astype(float),
            levels=[0.5],
            colors=["yellow"],
            linewidths=0.7,
            origin="lower"
        )

        ax.set_title(f"{plane_name} - {tissue}")
        ax.axis("off")

fig.suptitle(
    f"{subject}: 3-plane tissue-prior anatomical QC",
    fontsize=15
)

plt.tight_layout()

output = Path("reports") / f"{subject}_tissue_priors_3plane.png"
output.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(output, dpi=180, bbox_inches="tight")

print("Saved:", output)
print("MRI dimensions:", mri.shape)
print("Mask centroid:", coords)
print("All prior geometries match MRI.")
