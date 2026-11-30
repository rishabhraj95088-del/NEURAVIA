from pathlib import Path
import nibabel as nib
import numpy as np
from nilearn.masking import compute_epi_mask

subject = "sub-control032057"

root = Path(
    f"dataset/processed/imaging/mri/taowu_fmri_preprocessed/{subject}"
)

bold_path = root / "bold_moco.nii.gz"
mask_path = root / "brain_mask.nii.gz"

print("Loading motion-corrected BOLD...")

img = nib.load(str(bold_path), mmap=True)

print("Generating provisional EPI mask...")

mask = compute_epi_mask(
    img,
    lower_cutoff=0.2,
    upper_cutoff=0.85,
    connected=True,
    opening=2,
    exclude_zeros=True
)

nib.save(mask, str(mask_path))

mask_data = mask.get_fdata()
voxel_count = int(np.count_nonzero(mask_data))
total_voxels = mask_data.size

print("\n========== MASK QUALITY CHECK ==========")
print("Mask:", mask_path)
print("Dimensions:", mask.shape)
print("Brain voxels:", voxel_count)
print("Total voxels:", total_voxels)
print("Coverage:", round(100 * voxel_count / total_voxels, 2), "%")
print("Binary:", set(np.unique(mask_data)).issubset({0.0, 1.0}))
print("Empty:", voxel_count == 0)
