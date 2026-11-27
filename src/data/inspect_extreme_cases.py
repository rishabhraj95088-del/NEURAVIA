
from pathlib import Path
import pandas as pd

from project_config import get_raw_data_file

SOURCE = get_raw_data_file("MDS-UPDRS_Part_III_24Nov2026.csv")

if not SOURCE.exists():
    raise FileNotFoundError(
        f"Original PPMI file not found: {SOURCE}"
    )

df = pd.read_csv(SOURCE, low_memory=False)

participants = [
    40731,
    476236,
    59649,
    41486,
    56558
]

columns = [
    "PATNO",
    "EVENT_ID",
    "PAG_NAME",
    "INFODT",
    "PDSTATE",
    "NP3TOT",
    "OFFEXAM",
    "OFFNORSN",
    "ONEXAM",
    "ONNORSN",
    "PDTRTMNT",
    "HRPOSTMED",
    "HRDBSON",
    "HRDBSOFF"
]

available = [c for c in columns if c in df.columns]

print("=" * 75)
print("NEURAVIA - ORIGINAL PPMI RECORD INSPECTION")
print("=" * 75)

for patno in participants:

    records = df[df["PATNO"] == patno].copy()

    records["INFODT"] = pd.to_datetime(
        records["INFODT"],
        format="%m/%Y",
        errors="coerce"
    )

    records = records.sort_values("INFODT")

    print("\n" + "=" * 75)
    print("PARTICIPANT:", patno)
    print("Total original records:", len(records))

    print(
        records[available].to_string(index=False)
    )

print("\nINSPECTION COMPLETE")
