from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

subject = "sub-patient032030"
base = Path("dataset/processed/imaging/mri")

mri = nib.load(
    base / "neurocon_n4/corrected" /
    f"{subject}_T1w_n4.nii.gz"
).get_fdata()

seg = nib.load(
    base / "neurocon_atropos_kmeans_native" /
    subject / "segmentation.nii.gz"
).get_fdata()

mask = nib.load(
    base / "neurocon_synthstrip/masks" /
    f"{subject}_mask.nii.gz"
).get_fdata() > 0

assert mri.shape == seg.shape == mask.shape

coords = np.round(np.argwhere(mask).mean(axis=0)).astype(int)
x, y, z = coords

planes = [
    ("Axial", mri[:, :, z].T, seg[:, :, z].T),
    ("Coronal", mri[:, y, :].T, seg[:, y, :].T),
    ("Sagittal", mri[x, :, :].T, seg[x, :, :].T),
]

cmap = ListedColormap([
    (0, 0, 0, 0),
    (0.1, 0.8, 0.2, 0.65),
    (0.1, 0.4, 1.0, 0.65),
    (1.0, 0.15, 0.15, 0.65),
])

norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4)

fig, axes = plt.subplots(1, 3, figsize=(15, 6))

for ax, (name, background, labels) in zip(axes, planes):
    ax.imshow(background, cmap="gray", origin="lower")
    ax.imshow(
        labels,
        cmap=cmap,
        norm=norm,
        origin="lower",
        interpolation="nearest"
    )
    ax.set_title(name)
    ax.axis("off")

fig.suptitle(
    f"{subject}: Native KMeans segmentation\n"
    "Green = Class 1 | Blue = Class 2 | Red = Class 3"
)

plt.tight_layout()

output = Path("reports") / f"{subject}_native_kmeans_qc.png"
output.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output, dpi=180, bbox_inches="tight")

print("Saved:", output)
