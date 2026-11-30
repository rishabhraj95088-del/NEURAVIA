from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

subject = "sub-patient032030"

base = Path("dataset/processed/imaging/mri")
prior_dir = base / "neurocon_tissue_priors_native" / subject

mask_path = (
    base / "neurocon_synthstrip" / "masks"
    / f"{subject}_mask.nii.gz"
)

mask = nib.load(mask_path).get_fdata() > 0

gm = nib.load(
    prior_dir / f"{subject}_GM_prior.nii.gz"
).get_fdata()

wm = nib.load(
    prior_dir / f"{subject}_WM_prior.nii.gz"
).get_fdata()

csf = nib.load(
    prior_dir / f"{subject}_CSF_prior.nii.gz"
).get_fdata()

total = gm + wm + csf

# Find central slices in voxel coordinates.
x, y, z = np.array(mask.shape) // 2

fig, axes = plt.subplots(2, 3, figsize=(15, 9))

images = [
    (gm, "Gray matter prior"),
    (wm, "White matter prior"),
    (csf, "CSF prior"),
    (total, "Combined probability"),
]

for ax, (data, title) in zip(axes.flat[:4], images):
    ax.imshow(data[:, :, z].T, origin="lower", cmap="viridis")
    ax.set_title(title)
    ax.axis("off")

# Display locations with low combined probability.
low = np.where(mask, total, np.nan)

axes[1, 1].imshow(low[:, :, z].T, origin="lower",
                  cmap="magma", vmin=0, vmax=1)
axes[1, 1].set_title("Probability sum inside brain mask")
axes[1, 1].axis("off")

# Display brain mask.
axes[1, 2].imshow(mask[:, :, z].T, origin="lower", cmap="gray")
axes[1, 2].set_title("SynthStrip brain mask")
axes[1, 2].axis("off")

fig.suptitle(f"{subject}: Native tissue-prior quality inspection")
plt.tight_layout()

output = Path("reports") / f"{subject}_tissue_priors_qc.png"
output.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(output, dpi=160, bbox_inches="tight")
print(f"Saved: {output}")
