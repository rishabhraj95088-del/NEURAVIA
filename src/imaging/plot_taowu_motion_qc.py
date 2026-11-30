from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

root = Path(
    "dataset/processed/imaging/mri/"
    "taowu_fmri_preprocessed/sub-control032057"
)

df = pd.read_csv(root / "framewise_displacement.csv")

if len(df) != 239:
    raise ValueError(f"Expected 239 records, got {len(df)}")

x = np.arange(len(df))

# Motion displacement over time
fig, ax = plt.subplots(figsize=(14, 5))

ax.plot(x, df["Mean"], label="Mean displacement")
ax.plot(x, df["Max"], label="Maximum displacement")

ax.set_xlabel("Volume number")
ax.set_ylabel("Displacement (mm)")
ax.set_title("ANTs Motion QC — control032057")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(root / "motion_displacement_plot.png", dpi=160)
plt.close()

# Displacement distribution
fig, ax = plt.subplots(figsize=(10, 5))

ax.hist(df["Mean"], bins=30, alpha=0.7, label="Mean")
ax.hist(df["Max"], bins=30, alpha=0.7, label="Maximum")

ax.set_xlabel("Displacement (mm)")
ax.set_ylabel("Frequency")
ax.set_title("Motion Displacement Distribution")
ax.legend()

plt.tight_layout()
plt.savefig(root / "motion_distribution.png", dpi=160)
plt.close()

print("========== MOTION QC ==========")
print("Volumes:", len(df))
print("Mean displacement:", round(df["Mean"].mean(), 4))
print("Maximum displacement:", round(df["Max"].max(), 4))
print("Mean displacement > 0.5 mm:", (df["Mean"] > 0.5).sum())
print("Maximum displacement > 1 mm:", (df["Max"] > 1).sum())

print("\nPlots successfully saved.")
