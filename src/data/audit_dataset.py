
from pathlib import Path
import pandas as pd

path = Path("dataset/processed/neuravia_clinical_dataset.csv")

df = pd.read_csv(path)

features = [
    "BASELINE_NP3TOT",
    "AGE_YEARS",
    "SEX",
    "NP1RTOT"
]

target = "TARGET_NP3TOT"

print("=" * 60)
print("NEURAVIA DATASET QUALITY AUDIT")
print("=" * 60)

# 1. Dataset integrity
print("\n1. DATASET INTEGRITY")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Unique participants:", df["PATNO"].nunique())
print("Duplicate participant IDs:", df["PATNO"].duplicated().sum())

# 2. Missing values
print("\n2. MISSING VALUES")
print(df[features + [target]].isnull().sum().to_string())

# 3. Numeric ranges
print("\n3. FEATURE RANGES")
print(df[features + [target]].describe().round(2).to_string())

# 4. Categorical values
print("\n4. SEX VALUES")
print(df["SEX"].value_counts(dropna=False).to_string())

# 5. Follow-up validation
print("\n5. FOLLOW-UP VALIDATION")
print("Follow-up months:")
print(df["FOLLOWUP_MONTH"].value_counts().sort_index().to_string())

print("Minimum follow-up month:", df["FOLLOWUP_MONTH"].min())
print("Maximum follow-up month:", df["FOLLOWUP_MONTH"].max())

# 6. Check impossible or suspicious values
print("\n6. VALIDATION CHECKS")

checks = {
    "Unique participants": df["PATNO"].is_unique,
    "No missing targets": df[target].notna().all(),
    "All follow-ups between 10 and 14 months":
        df["FOLLOWUP_MONTH"].between(10, 14).all(),
    "No missing baseline motor scores":
        df["BASELINE_NP3TOT"].notna().all(),
    "Age between 18 and 100":
        df["AGE_YEARS"].between(18, 100).all(),
    "Baseline motor scores between 0 and 132":
        df["BASELINE_NP3TOT"].between(0, 132).all(),
    "Future motor scores between 0 and 132":
        df[target].between(0, 132).all(),
}

for name, passed in checks.items():
    print(f"{'PASS' if passed else 'CHECK'}: {name}")

# 7. Baseline versus future score
print("\n7. BASELINE VS FUTURE")
print(
    df[["BASELINE_NP3TOT", target]]
    .corr()
    .round(3)
    .to_string()
)

print("\nAUDIT COMPLETE")
