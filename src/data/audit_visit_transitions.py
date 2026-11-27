from pathlib import Path
import pandas as pd

from project_config import get_raw_data_file

FILE = get_raw_data_file("MDS-UPDRS_Part_III_24Nov2026.csv")

df = pd.read_csv(FILE, low_memory=False)

df["INFODT"] = pd.to_datetime(
    df["INFODT"], format="mixed", errors="coerce"
)
df["NP3TOT"] = pd.to_numeric(df["NP3TOT"], errors="coerce")

off = df[
    (df["PDSTATE"].astype(str).str.strip().str.upper() == "OFF")
    & df["INFODT"].notna()
    & df["NP3TOT"].notna()
].copy()

# Collapse identical participant-date records.
off = (
    off.groupby(["PATNO", "INFODT"], as_index=False)
       .agg({
           "NP3TOT": "median",
           "EVENT_ID": "first"
       })
       .sort_values(["PATNO", "INFODT"])
)

off["NEXT_DATE"] = off.groupby("PATNO")["INFODT"].shift(-1)
off["NEXT_SCORE"] = off.groupby("PATNO")["NP3TOT"].shift(-1)
off["NEXT_EVENT"] = off.groupby("PATNO")["EVENT_ID"].shift(-1)

off["INTERVAL_MONTHS"] = (
    (off["NEXT_DATE"].dt.year - off["INFODT"].dt.year) * 12
    + off["NEXT_DATE"].dt.month - off["INFODT"].dt.month
)

cohort = off[
    off["INTERVAL_MONTHS"].between(10, 14)
].copy()

print("\n========== 1. EVENT TRANSITIONS ==========")

transitions = (
    cohort.groupby(["EVENT_ID", "NEXT_EVENT"], dropna=False)
          .size()
          .reset_index(name="COUNT")
          .sort_values("COUNT", ascending=False)
)

print(transitions.to_string(index=False))

print("\n========== 2. INTERVALS BY TRANSITION ==========")

transition_intervals = (
    cohort.groupby(["EVENT_ID", "NEXT_EVENT"])["INTERVAL_MONTHS"]
          .agg(["count", "min", "median", "max"])
          .sort_values("count", ascending=False)
)

print(transition_intervals.to_string())

print("\n========== 3. PARTICIPANT CONTRIBUTIONS ==========")

per_patient = cohort.groupby("PATNO").size()

print("Unique participants:", len(per_patient))
print("Participants with 1 interval:", (per_patient == 1).sum())
print("Participants with 2 intervals:", (per_patient == 2).sum())
print("Participants with 3+ intervals:", (per_patient >= 3).sum())
print("Maximum intervals from one participant:", per_patient.max())

print("\n========== 4. EVENT ID INVENTORY ==========")

print(
    off["EVENT_ID"]
       .value_counts(dropna=False)
       .to_string()
)

print("\n========== COMPLETE ==========")
