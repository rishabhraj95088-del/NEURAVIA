from pathlib import Path
import pandas as pd

from project_config import get_raw_data_file

FILE = get_raw_data_file("MDS-UPDRS_Part_III_24Nov2026.csv")

df = pd.read_csv(FILE, low_memory=False)

df["INFODT"] = pd.to_datetime(
    df["INFODT"], format="mixed", errors="coerce"
)

df["NP3TOT"] = pd.to_numeric(df["NP3TOT"], errors="coerce")

motor_items = [
    c for c in df.columns
    if c.startswith("NP3") and c != "NP3TOT"
]

for col in motor_items:
    df[col] = pd.to_numeric(df[col], errors="coerce")

off = df[
    (df["PDSTATE"].astype(str).str.strip().str.upper() == "OFF")
    & df["INFODT"].notna()
    & df["NP3TOT"].notna()
].copy()

print("\n========== 1. DUPLICATE ITEM CONSISTENCY ==========")

duplicates = off[
    off.duplicated(["PATNO", "INFODT"], keep=False)
]

if duplicates.empty:
    print("No duplicate participant-date records.")
else:
    for (patno, date), group in duplicates.groupby(["PATNO", "INFODT"]):
        differences = group[motor_items].nunique(dropna=False)
        differing = differences[differences > 1].index.tolist()

        print(
            f"PATNO={patno} DATE={date.date()} "
            f"RECORDS={len(group)} "
            f"DIFFERING_ITEMS={differing}"
        )

print("\n========== 2. CALENDAR MONTH INTERVALS ==========")

# Collapse repeated records on the same participant/date.
# The median is used for numeric scores.
agg = {c: "median" for c in motor_items + ["NP3TOT"]}
agg["EVENT_ID"] = "first"

off = (
    off.groupby(["PATNO", "INFODT"], as_index=False)
       .agg(agg)
       .sort_values(["PATNO", "INFODT"])
)

off["NEXT_DATE"] = off.groupby("PATNO")["INFODT"].shift(-1)
off["NEXT_SCORE"] = off.groupby("PATNO")["NP3TOT"].shift(-1)

# Calculate calendar-month difference, not elapsed days.
off["INTERVAL_MONTHS"] = (
    (off["NEXT_DATE"].dt.year - off["INFODT"].dt.year) * 12
    + off["NEXT_DATE"].dt.month
    - off["INFODT"].dt.month
)

intervals = off.dropna(
    subset=["NEXT_DATE", "NEXT_SCORE"]
).copy()

print("All consecutive intervals:", len(intervals))

for low, high in [(9, 15), (10, 14), (18, 30), (30, 42), (42, 54)]:
    subset = intervals[
        intervals["INTERVAL_MONTHS"].between(low, high)
    ]

    print(
        f"{low}-{high} calendar months:",
        len(subset),
        "intervals |",
        subset["PATNO"].nunique(),
        "participants"
    )

cohort = intervals[
    intervals["INTERVAL_MONTHS"].between(10, 14)
]

print("\n========== 3. FINAL CANDIDATE COHORT ==========")
print("Intervals:", len(cohort))
print("Unique participants:", cohort["PATNO"].nunique())
print("Interval distribution:")
print(cohort["INTERVAL_MONTHS"].value_counts().sort_index().to_string())

print("\n========== COMPLETE ==========")
print("Original source data unchanged.")
