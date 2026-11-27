from pathlib import Path
import pandas as pd

from project_config import get_raw_data_file

FILE = get_raw_data_file("MDS-UPDRS_Part_III_24Nov2026.csv")


print("\n========== LOADING MDS-UPDRS PART III ==========")

df = pd.read_csv(FILE, low_memory=False)

print("Total records:", len(df))
print("Unique participants:", df["PATNO"].nunique())

# Clean assessment dates
df["INFODT"] = pd.to_datetime(
    df["INFODT"],
    errors="coerce"
)

# Inspect motor score columns
score_columns = [
    c for c in df.columns
    if c.startswith("NP3")
]

print("\nMotor score columns:")
print(score_columns)

# Convert motor scores to numeric
for col in score_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if "NP3TOT" not in df.columns:
    raise ValueError("NP3TOT column not found. Check the CSV schema.")

# Basic assessment statistics
print("\n========== ASSESSMENT STATISTICS ==========")

print("Valid dates:", df["INFODT"].notna().sum())
print("Valid NP3TOT scores:", df["NP3TOT"].notna().sum())

print("\nPDSTATE distribution:")
print(df["PDSTATE"].value_counts(dropna=False).to_string())

print("\nVisit/event distribution:")
print(df["EVENT_ID"].value_counts(dropna=False).head(30).to_string())

# Keep explicit OFF-state assessments only
off = df[
    (df["PDSTATE"].astype(str).str.upper().str.strip() == "OFF")
    & df["INFODT"].notna()
    & df["NP3TOT"].notna()
].copy()

# Remove duplicate records for the same participant and date.
# Keep the median score if multiple valid records exist.
off = (
    off.groupby(["PATNO", "INFODT"], as_index=False)
       .agg(
           NP3TOT=("NP3TOT", "median"),
           EVENT_ID=("EVENT_ID", "first")
       )
)

print("\n========== OFF-STATE DATA ==========")

print("OFF-state assessments:", len(off))
print("Participants with OFF assessments:", off["PATNO"].nunique())

visits = (
    off.groupby("PATNO")
       .size()
)

print("\nAssessments per participant:")
print(visits.value_counts().sort_index().to_string())

# Generate longitudinal intervals
off = off.sort_values(["PATNO", "INFODT"])

off["NEXT_DATE"] = off.groupby("PATNO")["INFODT"].shift(-1)
off["NEXT_SCORE"] = off.groupby("PATNO")["NP3TOT"].shift(-1)

off["INTERVAL_MONTHS"] = (
    (off["NEXT_DATE"] - off["INFODT"]).dt.days / 30.4375
)

intervals = off.dropna(
    subset=["NEXT_DATE", "NEXT_SCORE"]
).copy()

print("\n========== LONGITUDINAL INTERVALS ==========")

print("Total consecutive OFF-state intervals:", len(intervals))

for low, high in [
    (9, 15),
    (18, 30),
    (30, 42),
    (42, 54),
    (9, 18),
]:
    subset = intervals[
        intervals["INTERVAL_MONTHS"].between(low, high)
    ]

    print(
        f"{low}-{high} months:",
        len(subset),
        "intervals |",
        subset["PATNO"].nunique(),
        "unique participants"
    )

# Check approximate 12-month intervals
twelve = intervals[
    intervals["INTERVAL_MONTHS"].between(10, 14)
]

print("\n========== 12-MONTH COHORT ==========")
print("Intervals:", len(twelve))
print("Unique participants:", twelve["PATNO"].nunique())

print("\n========== DATE RANGE ==========")
print("First assessment:", off["INFODT"].min())
print("Last assessment:", off["INFODT"].max())

# Save audit outputs without modifying source data
output = Path("evaluation")
output.mkdir(exist_ok=True)

off.to_csv(
    output / "off_state_longitudinal_assessments_audit.csv",
    index=False
)

intervals.to_csv(
    output / "off_state_longitudinal_intervals_audit.csv",
    index=False
)

print("\nAudit files saved in:", output.resolve())
print("SOURCE DATA WAS NOT MODIFIED.")
