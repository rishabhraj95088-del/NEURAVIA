
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon

INPUT = "evaluation/all_motor_item_analysis.csv"
OUTPUT = "evaluation/motor_item_significance.csv"

df = pd.read_csv(INPUT)

items = [
    "NP3SPCH", "NP3FACXP",
    "NP3RIGN", "NP3RIGRU", "NP3RIGLU",
    "NP3RIGRL", "NP3RIGLL",
    "NP3FTAPR", "NP3FTAPL",
    "NP3HMOVR", "NP3HMOVL",
    "NP3PRSPR", "NP3PRSPL",
    "NP3TTAPR", "NP3TTAPL",
    "NP3LGAGR", "NP3LGAGL",
    "NP3RISNG", "NP3GAIT",
    "NP3FRZGT", "NP3PSTBL",
    "NP3POSTR", "NP3BRADY",
    "NP3PTRMR", "NP3PTRML",
    "NP3KTRMR", "NP3KTRML",
    "NP3RTARU", "NP3RTALU",
    "NP3RTARL", "NP3RTALL",
    "NP3RTALJ", "NP3RTCON"
]

results = []

for item in items:

    changes = df[f"CHANGE_{item}"].dropna()

    increased = int((changes > 0).sum())
    decreased = int((changes < 0).sum())
    unchanged = int((changes == 0).sum())

    if (changes != 0).any():

        test = wilcoxon(
            changes,
            alternative="two-sided",
            zero_method="wilcox"
        )

        p_value = float(test.pvalue)

    else:
        p_value = 1.0

    results.append({
        "ITEM": item,
        "N": len(changes),
        "MEAN_CHANGE": changes.mean(),
        "MEDIAN_CHANGE": changes.median(),
        "INCREASED": increased,
        "DECREASED": decreased,
        "UNCHANGED": unchanged,
        "P_VALUE": p_value
    })

summary = pd.DataFrame(results)

# Benjamini-Hochberg multiple-testing correction
p_values = summary["P_VALUE"].to_numpy()

order = np.argsort(p_values)
sorted_p = p_values[order]

m = len(sorted_p)

adjusted = sorted_p * m / np.arange(1, m + 1)

adjusted = np.minimum.accumulate(
    adjusted[::-1]
)[::-1]

adjusted = np.clip(adjusted, 0, 1)

corrected = np.empty(m)
corrected[order] = adjusted

summary["ADJUSTED_P_VALUE"] = corrected

summary["SIGNIFICANT_AFTER_CORRECTION"] = (
    summary["ADJUSTED_P_VALUE"] < 0.05
)

summary = summary.sort_values(
    "ADJUSTED_P_VALUE"
)

summary.to_csv(OUTPUT, index=False)

print("=" * 70)
print("NEURAVIA - MOTOR ITEM STATISTICAL ANALYSIS")
print("=" * 70)

print("Participants:", len(df))
print("Items tested:", len(items))

print("\nRESULTS")

print(
    summary.round(4).to_string(index=False)
)

print("\nSignificant items after correction:",
      int(summary["SIGNIFICANT_AFTER_CORRECTION"].sum()))

print("\nSaved:", OUTPUT)
print("STATISTICAL ANALYSIS COMPLETE")
