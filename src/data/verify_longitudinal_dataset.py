import pandas as pd
from pathlib import Path

FILE = Path(
    "dataset/processed/neuravia_longitudinal_dataset_v1.csv"
)

df = pd.read_csv(FILE)

print("\n========== 1. DATASET SHAPE ==========")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n========== 2. ALL COLUMNS ==========")
for i, col in enumerate(df.columns, 1):
    print(f"{i:02d}. {col}")

print("\n========== 3. MISSING VALUES ==========")
missing = df.isna().sum()
print(missing[missing > 0].to_string() if missing.any() else "No missing values.")

print("\n========== 4. PARTICIPANT CHECK ==========")
print("Unique participants:", df["PATNO"].nunique())
print("Duplicate pair IDs:", df.duplicated(
    ["PATNO", "BASELINE_MONTH", "FOLLOWUP_MONTH"]
).sum())

print("\nIntervals per participant:")
print(df.groupby("PATNO").size().value_counts().sort_index().to_string())

print("\n========== 5. TARGET VALIDATION ==========")
print(df["TARGET_NP3TOT"].describe().to_string())

print("\nBaseline score:")
print(df["BASELINE_NP3TOT"].describe().to_string())

print("\nTarget change:")
print((df["TARGET_NP3TOT"] - df["BASELINE_NP3TOT"]).describe().to_string())

print("\n========== 6. INTERVAL VALIDATION ==========")
print(df["INTERVAL_MONTHS"].value_counts().sort_index().to_string())

print("\n========== 7. DUPLICATE CHECK ==========")
print("Exact duplicate rows:", df.duplicated().sum())

print("\n========== COMPLETE ==========")
