from pathlib import Path
import os
import subprocess
import nibabel as nib
import numpy as np

subject = "sub-control032057"

input_file = Path(
    f"dataset/processed/imaging/mri/taowu_bold_normalized/"
    f"{subject}/{subject}_task-resting_bold.nii"
)

output_dir = Path(
    f"dataset/processed/imaging/mri/taowu_fmri_preprocessed/{subject}"
)

output_dir.mkdir(parents=True, exist_ok=True)

reference_file = output_dir / "mean_bold_reference.nii.gz"
corrected_file = output_dir / "bold_moco.nii.gz"
prefix = output_dir / "moco_"

print("Loading:", input_file)

img = nib.load(str(input_file), mmap=True)

if len(img.shape) != 4:
    raise ValueError(f"Expected 4D image, got {img.shape}")

if img.shape[3] != 239:
    raise ValueError(f"Expected 239 volumes, got {img.shape[3]}")

# Generate mean reference image.
print("Creating mean reference image...")

data = img.get_fdata(dtype=np.float32)
mean_data = np.mean(data, axis=3, dtype=np.float32)

reference_img = nib.Nifti1Image(
    mean_data,
    img.affine,
    img.header.copy()
)

reference_img.header.set_data_dtype(np.float32)
nib.save(reference_img, str(reference_file))

del data, mean_data

print("Reference saved:", reference_file)

# Rigid-body motion correction.
command = [
    "antsMotionCorr",
    "-d", "3",
    "-u", "1",
    "-m", f"MI[{reference_file},{input_file},1,32,Regular,0.1]",
    "-t", "Rigid[0.01]",
    "-i", "100x50x20",
    "-s", "2x1x0",
    "-f", "4x2x1",
    "-o", f"[{prefix},{corrected_file}]",
    "-p", "Linear",
    "-v", "1"
]

env = os.environ.copy()
env["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "2"

print("\nStarting ANTs motion correction...")
print("This may take some time.")

subprocess.run(command, check=True, env=env)

if not corrected_file.exists():
    raise RuntimeError("Corrected BOLD output was not created.")

if not Path(str(prefix) + "MOCOparams.csv").exists():
    raise RuntimeError("Motion parameter CSV was not created.")

corrected = nib.load(str(corrected_file))

if corrected.shape != img.shape:
    raise RuntimeError(
        f"Output dimensions {corrected.shape} do not match input {img.shape}"
    )

print("\n========== PILOT SUCCESS ==========")
print("Subject:", subject)
print("Input dimensions:", img.shape)
print("Output dimensions:", corrected.shape)
print("Corrected image:", corrected_file)
print("Motion parameters:", str(prefix) + "MOCOparams.csv")
