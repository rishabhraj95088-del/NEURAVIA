from pathlib import Path
import pandas as pd

from project_config import get_raw_data_file

file = get_raw_data_file("MDS-UPDRS_Part_III_24Nov2026.csv")

df = pd.read_csv(file, low_memory=False)

print("\n========== 1. RAW DATE VALUES ==========")
print(df["INFODT"].astype(str).value_counts().head(15))

df["INFODT"] = pd.to_datetime(
    df["INFODT"], format="mixed", errors="coerce"
)

df["NP3TOT"] = pd.to_numeric(df["NP3TOT"], errors="coerce")

print("\n========== 2. DATE QUALITY ==========")
print("Unparseable dates:", df["INFODT"].isna().sum())
print("Earliest date:", df["INFODT"].min())
print("Latest date:", df["INFODT"].max())

print("\n========== 3. MOTOR SCORE QUALITY ==========")
print("Missing NP3TOT:", df["NP3TOT"].isna().sum())
print("Minimum score:", df["NP3TOT"].min())
print("Maximum score:", df["NP3TOT"].max())
print("Scores below 0:", (df["NP3TOT"] < 0).sum())
print("Scores above 132:", (df["NP3TOT"] > 132).sum())

print("\n========== 4. OFF-STATE DUPLICATES ==========")

off = df[
    (df["PDSTATE"].astype(str).str.strip().str.upper() == "OFF")
    & df["INFODT"].notna()
    & df["NP3TOT"].notna()
].copy()

duplicate_mask = off.duplicated(
    subset=["PATNO", "INFODT"], keep=False
)

print("Raw OFF-state records:", len(off))
print("Records belonging to duplicate participant-date groups:",
      duplicate_mask.sum())
print("Duplicate participant-date groups:",
      off.loc[duplicate_mask].groupby(["PATNO", "INFODT"]).ngroups)

off = (
    off.groupby(["PATNO", "INFODT"], as_index=False)
       .agg(
           NP3TOT=("NP3TOT", "median"),
           EVENT_ID=("EVENT_ID", "first")
       )
       .sort_values(["PATNO", "INFODT"])
)

off["NEXT_DATE"] = off.groupby("PATNO")["INFODT"].shift(-1)
off["NEXT_SCORE"] = off.groupby("PATNO")["NP3TOT"].shift(-1)
off["NEXT_EVENT"] = off.groupby("PATNO")["EVENT_ID"].shift(-1)

off["INTERVAL_MONTHS"] = (
    (off["NEXT_DATE"] - off["INFODT"]).dt.days / 30.4375
)

intervals = off.dropna(subset=["NEXT_DATE", "NEXT_SCORE"]).copy()
cohort = intervals[intervals["INTERVAL_MONTHS"].between(10, 14)]

print("\n========== 5. INTERVAL QUALITY ==========")
print("All consecutive OFF intervals:", len(intervals))
print("10-14 month intervals:", len(cohort))
print("Unique participants:", cohort["PATNO"].nunique())

print("\nInterval months summary:")
print(cohort["INTERVAL_MONTHS"].describe().round(2))

print("\nVisit transition combinations:")
print(
    cohort.groupby(["EVENT_ID", "NEXT_EVENT"])
          .size()
          .sort_values(ascending=False)
          .head(20)
          .to_string()
)

print("\n========== 6. PARTICIPANT CONTRIBUTIONS ==========")
counts = cohort.groupby("PATNO").size()

print("Participants with 1 interval:", (counts == 1).sum())
print("Participants with 2 intervals:", (counts == 2).sum())
print("Participants with 3+ intervals:", (counts >= 3).sum())
print("Maximum intervals from one participant:", counts.max())

print("\n========== AUDIT COMPLETE ==========")
print("No source files were modified.")
