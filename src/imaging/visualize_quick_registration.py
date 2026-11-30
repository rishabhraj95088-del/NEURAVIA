
from pathlib import Path

import nibabel as nib
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# NEURAVIA - PRODUCTION AFFINE REGISTRATION VISUAL QC
# ============================================================

SUBJECT_ID = "sub-patient032030"

BASE = Path(
    "dataset/processed/imaging/mri/neurocon_mni_affine"
)

SUBJECT_DIR = BASE / SUBJECT_ID

MRI_PATH = (
    SUBJECT_DIR /
    f"{SUBJECT_ID}_Warped.nii.gz"
)

MASK_PATH = (
    SUBJECT_DIR /
    f"{SUBJECT_ID}_registered_mask.nii.gz"
)

TEMPLATE_PATH = Path(
    "dataset/external/templates/MNI152NLin2009cAsym/"
    "MNI152_T1w_brain.nii.gz"
)

OUTPUT_PATH = (
    SUBJECT_DIR /
    f"{SUBJECT_ID}_visual_qc.png"
)


# ============================================================
# IMAGE NORMALIZATION
# ============================================================

def normalize(image):

    image = np.asarray(image, dtype=np.float32)

    finite = image[np.isfinite(image)]

    if finite.size == 0:
        raise ValueError("Image contains no finite voxels.")

    low, high = np.percentile(finite, [1, 99])

    if high <= low:
        return np.zeros_like(image)

    return np.clip(
        (image - low) / (high - low),
        0,
        1,
    )


# ============================================================
# MAIN VISUALIZATION
# ============================================================

def main():

    # Check required files.
    for path in [MRI_PATH, MASK_PATH, TEMPLATE_PATH]:

        if not path.is_file():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    # Load images.
    template = nib.load(str(TEMPLATE_PATH))
    registered = nib.load(str(MRI_PATH))
    mask = nib.load(str(MASK_PATH))

    # Load image data.
    template_data = normalize(
        template.get_fdata(dtype=np.float32)
    )

    registered_data = normalize(
        registered.get_fdata(dtype=np.float32)
    )

    mask_raw = mask.get_fdata(dtype=np.float32)

    # Validate dimensions.
    if not (
        template_data.shape
        == registered_data.shape
        == mask_raw.shape
    ):
        raise ValueError(
            "Template, registered MRI and mask dimensions differ."
        )

    # Validate spatial geometry.
    if not np.allclose(
        registered.affine,
        template.affine,
        atol=1e-4,
    ):
        raise ValueError(
            "Registered MRI affine does not match template."
        )

    if not np.allclose(
        mask.affine,
        template.affine,
        atol=1e-4,
    ):
        raise ValueError(
            "Registered mask affine does not match template."
        )

    # Validate mask.
    if not np.isfinite(mask_raw).all():
        raise ValueError("Mask contains non-finite values.")

    unique_values = np.unique(mask_raw)

    if not np.all(np.isin(unique_values, [0.0, 1.0])):
        raise ValueError(
            f"Mask is not binary. Values found: {unique_values}"
        )

    mask_data = mask_raw > 0

    if not np.any(mask_data):
        raise ValueError("Brain mask is empty.")

    # Central slices.
    x, y, z = np.array(template_data.shape) // 2

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(15, 13),
    )

    views = [
        (
            "Axial",
            template_data[:, :, z],
            registered_data[:, :, z],
            mask_data[:, :, z],
        ),
        (
            "Coronal",
            template_data[:, y, :],
            registered_data[:, y, :],
            mask_data[:, y, :],
        ),
        (
            "Sagittal",
            template_data[x, :, :],
            registered_data[x, :, :],
            mask_data[x, :, :],
        ),
    ]

    for row, (
        name,
        reference,
        moving,
        mask_slice,
    ) in enumerate(views):

        # MNI template.
        axes[row, 0].imshow(
            reference.T,
            cmap="gray",
            origin="lower",
        )

        axes[row, 0].set_title(
            f"{name}: MNI Template"
        )

        # Registered MRI.
        axes[row, 1].imshow(
            moving.T,
            cmap="gray",
            origin="lower",
        )

        axes[row, 1].set_title(
            f"{name}: Affine Registered MRI"
        )

        # Registered MRI with brain-mask overlay.
        axes[row, 2].imshow(
            moving.T,
            cmap="gray",
            origin="lower",
        )

        axes[row, 2].contour(
            mask_slice.T.astype(float),
            levels=[0.5],
            colors="red",
            linewidths=0.7,
            origin="lower",
        )

        axes[row, 2].set_title(
            f"{name}: MRI + Brain Mask"
        )

        for col in range(3):
            axes[row, col].axis("off")

    # Figure title.
    fig.suptitle(
        "NEURAVIA | Production Rigid + Affine Registration QC\n"
        f"Participant: {SUBJECT_ID}",
        fontsize=14,
    )

    plt.tight_layout()

    # Save visualization.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.savefig(
        OUTPUT_PATH,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Report.
    brain_voxels = int(np.count_nonzero(mask_data))

    coverage = (
        np.mean(mask_data) * 100
    )

    print("=" * 60)
    print("NEURAVIA AFFINE REGISTRATION VISUAL QC")
    print("=" * 60)

    print("Subject:", SUBJECT_ID)
    print("MRI:", MRI_PATH)
    print("Mask:", MASK_PATH)
    print("Template:", TEMPLATE_PATH)

    print("-" * 60)

    print("MRI dimensions:", registered.shape)
    print("Template dimensions:", template.shape)
    print("Mask dimensions:", mask.shape)

    print("Brain voxels:", brain_voxels)

    print(
        "Mask coverage:",
        round(coverage, 3),
        "%",
    )

    print("MRI/template affine: PASS")
    print("Mask/template affine: PASS")
    print("Binary mask: PASS")
    print("Finite mask values: PASS")

    print("-" * 60)

    print("VISUALIZATION SAVED:")
    print(OUTPUT_PATH)

    print("=" * 60)


if __name__ == "__main__":
    main()
