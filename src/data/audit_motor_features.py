from pathlib import Path
import pandas as pd

from project_config import get_raw_data_file

FILE = get_raw_data_file("MDS-UPDRS_Part_III_24Nov2026.csv")

df = pd.read_csv(FILE, low_memory=False)

df["INFODT"] = pd.to_datetime(
    df["INFODT"], format="mixed", errors="coerce"
)

motor_items = [
    c for c in df.columns
    if c.startswith("NP3") and c != "NP3TOT"
]

for col in motor_items + ["NP3TOT"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

off = df[
    (df["PDSTATE"].astype(str).str.strip().str.upper() == "OFF")
    & df["INFODT"].notna()
    & df["NP3TOT"].notna()
].copy()

print("\n========== 1. DUPLICATE RECORD INSPECTION ==========")

duplicates = off[
    off.duplicated(["PATNO", "INFODT"], keep=False)
].sort_values(["PATNO", "INFODT"])

print("Duplicate records:", len(duplicates))

if len(duplicates):
    cols = ["REC_ID", "PATNO", "EVENT_ID", "INFODT", "NP3TOT"]
    print(duplicates[cols].to_string(index=False))

print("\n========== 2. MOTOR ITEM COMPLETENESS ==========")

print("Number of motor items:", len(motor_items))

missing = off[motor_items].isna().sum().sort_values(
    ascending=False
)

print("\nMost frequently missing items:")
print(missing.head(15).to_string())

complete_count = off[motor_items].notna().sum(axis=1)

print("\nComplete motor item records:", (complete_count == len(motor_items)).sum())
print("Records missing 1-3 items:",
      complete_count.between(len(motor_items)-3, len(motor_items)-1).sum())
print("Records missing more than 3 items:",
      (complete_count < len(motor_items)-3).sum())

print("\n========== 3. TOTAL SCORE VS ITEM SUM ==========")

complete = off[off[motor_items].notna().all(axis=1)].copy()

complete["ITEM_SUM"] = complete[motor_items].sum(axis=1)
complete["SCORE_DIFFERENCE"] = (
    complete["NP3TOT"] - complete["ITEM_SUM"]
)

print("Records with all items:", len(complete))
print("Exact total/item-sum matches:",
      (complete["SCORE_DIFFERENCE"] == 0).sum())
print("Mean absolute difference:",
      complete["SCORE_DIFFERENCE"].abs().mean())

print("\n========== 4. CANDIDATE INTERVAL FEATURE QUALITY ==========")

# Collapse same-participant/same-date records for this preliminary audit.
# Median is used for numeric fields; event ID is retained for inspection.
agg = {c: "median" for c in motor_items + ["NP3TOT"]}
agg["EVENT_ID"] = "first"

off = (
    off.groupby(["PATNO", "INFODT"], as_index=False)
       .agg(agg)
       .sort_values(["PATNO", "INFODT"])
)

off["NEXT_DATE"] = off.groupby("PATNO")["INFODT"].shift(-1)
off["NEXT_SCORE"] = off.groupby("PATNO")["NP3TOT"].shift(-1)

for col in motor_items:
    off["NEXT_" + col] = off.groupby("PATNO")[col].shift(-1)

off["INTERVAL_MONTHS"] = (
    (off["NEXT_DATE"] - off["INFODT"]).dt.days / 30.4375
)

pairs = off[
    off["NEXT_DATE"].notna()
    & off["NEXT_SCORE"].notna()
    & off["INTERVAL_MONTHS"].between(10, 14)
].copy()

baseline_missing = pairs[motor_items].isna().sum(axis=1)

target_cols = ["NEXT_" + c for c in motor_items]
target_missing = pairs[target_cols].isna().sum(axis=1)

print("Candidate intervals:", len(pairs))
print("Participants:", pairs["PATNO"].nunique())

print("\nBaseline item completeness:")
print("All items complete:", (baseline_missing == 0).sum())
print("At most 3 missing:", (baseline_missing <= 3).sum())
print("More than 3 missing:", (baseline_missing > 3).sum())

print("\nFollow-up item completeness:")
print("All items complete:", (target_missing == 0).sum())
print("At most 3 missing:", (target_missing <= 3).sum())
print("More than 3 missing:", (target_missing > 3).sum())

print("\n========== AUDIT COMPLETE ==========")
print("No source files modified.")
