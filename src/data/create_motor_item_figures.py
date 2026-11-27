import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

EFFECT_FILE = "evaluation/motor_item_effect_sizes.csv"
SUMMARY_FILE = "evaluation/all_motor_item_summary.csv"
OUTPUT_DIR = "evaluation/figures"

os.makedirs(OUTPUT_DIR, exist_ok=True)

effects = pd.read_csv(EFFECT_FILE)
summary = pd.read_csv(SUMMARY_FILE)

df = effects.merge(
    summary[["ITEM", "INCREASED", "DECREASED", "UNCHANGED"]],
    on="ITEM",
    how="left",
    suffixes=("", "_summary")
)

significant_items = set(
    df.loc[
        df["SIGNIFICANT_AFTER_CORRECTION"],
        "ITEM"
    ]
)

# -------------------------------------------------
# FIGURE 1: Mean change with 95% bootstrap CI
# -------------------------------------------------

plot_df = df.sort_values("MEAN_CHANGE").reset_index(drop=True)

fig, ax = plt.subplots(figsize=(12, 13))

for i, row in plot_df.iterrows():
    is_significant = row["ITEM"] in significant_items

    color = "darkred" if is_significant else "steelblue"

    lower_error = (
        row["MEAN_CHANGE"] - row["MEAN_CHANGE_CI_LOW"]
    )
    upper_error = (
        row["MEAN_CHANGE_CI_HIGH"] - row["MEAN_CHANGE"]
    )

    ax.errorbar(
        row["MEAN_CHANGE"],
        i,
        xerr=[[lower_error], [upper_error]],
        fmt="o",
        color=color,
        capsize=3,
        markersize=6
    )

    if is_significant:
        ax.text(
            row["MEAN_CHANGE_CI_HIGH"] + 0.015,
            i,
            "FDR significant",
            va="center",
            fontsize=8
        )

ax.axvline(0, linestyle="--", linewidth=1, color="black")
ax.set_yticks(range(len(plot_df)))
ax.set_yticklabels(plot_df["ITEM"])
ax.set_xlabel("Mean paired score change (follow-up minus baseline)")
ax.set_ylabel("MDS-UPDRS Part III item")
ax.set_title(
    "Motor Item Changes Across Approximately 12 Months\n"
    "Mean Change with 95% Bootstrap Confidence Intervals"
)
ax.grid(axis="x", alpha=0.25)

fig.tight_layout()

path1 = os.path.join(
    OUTPUT_DIR,
    "motor_item_mean_change_forest.png"
)

fig.savefig(path1, dpi=300, bbox_inches="tight")
plt.close(fig)

# -------------------------------------------------
# FIGURE 2: Distribution of participant changes
# -------------------------------------------------

plot_df = df.sort_values(
    "MEAN_CHANGE",
    ascending=False
).reset_index(drop=True)

n = plot_df["N"].to_numpy()

increased = plot_df["INCREASED"].to_numpy() / n * 100
decreased = plot_df["DECREASED"].to_numpy() / n * 100
unchanged = plot_df["UNCHANGED"].to_numpy() / n * 100

fig, ax = plt.subplots(figsize=(12, 13))

y = np.arange(len(plot_df))

ax.barh(
    y,
    decreased,
    label="Decreased",
    color="steelblue"
)

ax.barh(
    y,
    unchanged,
    left=decreased,
    label="Unchanged",
    color="lightgray"
)

ax.barh(
    y,
    increased,
    left=decreased + unchanged,
    label="Increased",
    color="indianred"
)

ax.set_yticks(y)
ax.set_yticklabels(plot_df["ITEM"])
ax.invert_yaxis()

ax.set_xlabel("Participants (%)")
ax.set_ylabel("MDS-UPDRS Part III item")
ax.set_title(
    "Distribution of Individual Motor Item Changes\n"
    "154 Participants"
)

ax.set_xlim(0, 100)
ax.legend(loc="lower right")
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

path2 = os.path.join(
    OUTPUT_DIR,
    "motor_item_change_distribution.png"
)

fig.savefig(path2, dpi=300, bbox_inches="tight")
plt.close(fig)

print("\nVISUALIZATION GENERATION COMPLETE")
print("=" * 65)
print("Figure 1:", path1)
print("Figure 2:", path2)
print("Resolution: 300 DPI")
print("Participants:", int(df["N"].iloc[0]))
print("Items:", len(df))
print("FDR-significant items:", ", ".join(sorted(significant_items)))
