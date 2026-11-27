import pandas as pd
from pathlib import Path

FILE = Path(
    "dataset/processed/neuravia_longitudinal_dataset_v1.csv"
)

df = pd.read_csv(FILE)

motor_cols = [
    c for c in df.columns
    if c.startswith("BASELINE_NP3")
    and c != "BASELINE_NP3TOT"
]

print("========== FEATURE INTEGRITY AUDIT ==========")
print("Records:", len(df))
print("Motor item columns:", len(motor_cols))

# 1. Verify baseline total against its 33 component items.
calculated_total = df[motor_cols].sum(axis=1)
total_difference = (
    calculated_total - df["BASELINE_NP3TOT"]
).abs()

print("\n1. BASELINE MOTOR SCORE")
print("Maximum difference:", total_difference.max())
print("Mismatched records:", (total_difference != 0).sum())

# 2. Verify score change.
calculated_change = (
    df["TARGET_NP3TOT"] - df["BASELINE_NP3TOT"]
)

change_difference = (
    calculated_change - df["SCORE_CHANGE"]
).abs()

print("\n2. SCORE CHANGE")
print("Maximum difference:", change_difference.max())
print("Mismatched records:", (change_difference != 0).sum())

# 3. Check individual item ranges.
print("\n3. MOTOR ITEM RANGES")
print("Minimum item value:", df[motor_cols].min().min())
print("Maximum item value:", df[motor_cols].max().max())

invalid = (
    (df[motor_cols] < 0) |
    (df[motor_cols] > 4)
).sum().sum()

print("Invalid item values:", invalid)

# 4. Validate target and baseline score ranges.
print("\n4. TOTAL SCORE RANGES")
print("Baseline:", df["BASELINE_NP3TOT"].min(),
      "to", df["BASELINE_NP3TOT"].max())
print("Target:", df["TARGET_NP3TOT"].min(),
      "to", df["TARGET_NP3TOT"].max())

# 5. Final result.
passed = (
    len(motor_cols) == 33
    and total_difference.max() == 0
    and change_difference.max() == 0
    and invalid == 0
)

print("\n========== FINAL RESULT ==========")
print("PASS" if passed else "REVIEW REQUIRED")
