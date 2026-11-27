
import pandas as pd

INPUT = "evaluation/all_motor_item_analysis.csv"
OUTPUT = "evaluation/all_motor_item_summary.csv"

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

    results.append({
        "ITEM": item,
        "N": len(changes),
        "MEAN_CHANGE": changes.mean(),
        "MEDIAN_CHANGE": changes.median(),
        "STD_CHANGE": changes.std(),
        "INCREASED": int((changes > 0).sum()),
        "DECREASED": int((changes < 0).sum()),
        "UNCHANGED": int((changes == 0).sum())
    })

summary = pd.DataFrame(results)

summary["ABS_MEAN_CHANGE"] = (
    summary["MEAN_CHANGE"].abs()
)

summary = summary.sort_values(
    "ABS_MEAN_CHANGE",
    ascending=False
)

summary.to_csv(OUTPUT, index=False)

print("=" * 65)
print("NEURAVIA - FULL COHORT MOTOR ITEM SUMMARY")
print("=" * 65)

print("Participants:", len(df))
print("Motor items:", len(items))

print("\nTOP 15 ITEMS BY ABSOLUTE MEAN CHANGE")

print(
    summary.head(15).round(3).to_string(index=False)
)

print("\nMOST FREQUENTLY INCREASED ITEMS")

print(
    summary.sort_values(
        "INCREASED",
        ascending=False
    ).head(10).round(3).to_string(index=False)
)

print("\nMOST FREQUENTLY DECREASED ITEMS")

print(
    summary.sort_values(
        "DECREASED",
        ascending=False
    ).head(10).round(3).to_string(index=False)
)

print("\nSaved:", OUTPUT)
print("FULL COHORT MOTOR ITEM SUMMARY COMPLETE")
