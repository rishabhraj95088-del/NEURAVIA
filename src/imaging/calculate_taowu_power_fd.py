from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root = Path(
    "dataset/processed/imaging/mri/"
    "taowu_fmri_preprocessed/sub-control032057"
)

motion = pd.read_csv(root / "moco_MOCOparams.csv")

if len(motion) != 239:
    raise ValueError(f"Expected 239 rows, got {len(motion)}")

rotations = motion[
    ["MOCOparam0", "MOCOparam1", "MOCOparam2"]
].to_numpy(dtype=float)

translations = motion[
    ["MOCOparam3", "MOCOparam4", "MOCOparam5"]
].to_numpy(dtype=float)

# Power FD: translation differences + rotational differences.
radius_mm = 50.0

rotation_fd = radius_mm * np.abs(np.diff(rotations, axis=0)).sum(axis=1)
translation_fd = np.abs(np.diff(translations, axis=0)).sum(axis=1)

power_fd = translation_fd + rotation_fd

# First volume has no preceding volume.
fd = np.insert(power_fd, 0, np.nan)

result = pd.DataFrame({
    "volume": np.arange(len(fd)),
    "Power_FD_mm": fd
})

result.to_csv(root / "power_framewise_displacement.csv", index=False)

valid = result["Power_FD_mm"].dropna()

print("\n========== POWER FD RESULTS ==========")
print("Total volumes:", len(result))
print("Valid transitions:", len(valid))
print("Mean FD:", round(valid.mean(), 4), "mm")
print("Median FD:", round(valid.median(), 4), "mm")
print("Maximum FD:", round(valid.max(), 4), "mm")
print("FD > 0.2 mm:", int((valid > 0.2).sum()))
print("FD > 0.5 mm:", int((valid > 0.5).sum()))
print("FD > 1.0 mm:", int((valid > 1.0).sum()))

print("\nTop 15 transitions:")
print(
    result.nlargest(15, "Power_FD_mm")
    .round(4)
    .to_string(index=False)
)

# Plot Power FD.
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(result["volume"], result["Power_FD_mm"])
ax.axhline(0.2, linestyle="--", label="0.2 mm reference")
ax.axhline(0.5, linestyle="--", label="0.5 mm reference")
ax.set_xlabel("Volume")
ax.set_ylabel("Power FD (mm)")
ax.set_title("Power Framewise Displacement — control032057")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(root / "power_fd_qc.png", dpi=160)
plt.close(fig)

print("\nSaved:")
print(root / "power_framewise_displacement.csv")
print(root / "power_fd_qc.png")
