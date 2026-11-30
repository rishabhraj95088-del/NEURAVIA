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
    base / "neurocon_n4/corrected"
    / f"{subject}_T1w_n4.nii.gz"
).get_fdata()

mask = nib.load(
    base / "neurocon_synthstrip/masks"
    / f"{subject}_mask.nii.gz"
).get_fdata() > 0

folders = {
    "0.10": base / "neurocon_atropos_sensitivity"
                 / subject / "weight_0.10",
    "0.25": base / "neurocon_atropos_prior_test" / subject,
    "0.50": base / "neurocon_atropos_sensitivity"
                 / subject / "weight_0.50",
}

segmentations = {}

for weight, folder in folders.items():
    path = folder / "segmentation.nii.gz"

    if not path.exists():
        raise FileNotFoundError(path)

    seg = nib.load(path).get_fdata()

    if seg.shape != mri.shape:
        raise ValueError(f"Geometry mismatch at weight {weight}")

    segmentations[weight] = seg.astype(np.uint8)

coords = np.round(np.argwhere(mask).mean(axis=0)).astype(int)
x, y, z = coords

planes = [
    ("Axial", lambda a: a[:, :, z].T),
    ("Coronal", lambda a: a[:, y, :].T),
    ("Sagittal", lambda a: a[x, :, :].T),
]

cmap = ListedColormap([
    (0, 0, 0, 0),
    (0.1, 0.8, 0.2, 0.65),
    (0.1, 0.4, 1.0, 0.65),
    (1.0, 0.15, 0.15, 0.65),
])

norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

fig, axes = plt.subplots(3, 3, figsize=(15, 14))

for row, (weight, seg) in enumerate(segmentations.items()):
    for col, (plane_name, extract) in enumerate(planes):
        ax = axes[row, col]

        ax.imshow(
            extract(mri),
            cmap="gray",
            origin="lower"
        )

        ax.imshow(
            extract(seg),
            cmap=cmap,
            norm=norm,
            origin="lower",
            interpolation="nearest"
        )

        ax.set_title(f"Prior weight {weight} — {plane_name}")
        ax.axis("off")

fig.suptitle(
    f"{subject}: Atropos prior-weight sensitivity comparison\n"
    "Green = GM | Blue = WM | Red = CSF",
    fontsize=14
)

plt.tight_layout()

output = Path("reports") / f"{subject}_atropos_sensitivity_qc.png"
plt.savefig(output, dpi=180, bbox_inches="tight")

print("Saved:", output)
print("All three segmentation geometries match the native MRI.")
