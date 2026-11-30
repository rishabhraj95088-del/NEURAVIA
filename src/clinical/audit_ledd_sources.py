from pathlib import Path
import pandas as pd
import os

DATA = Path(os.environ["NEURAVIA_DATA_DIR"])
MED = pd.read_csv(
    next(DATA.glob("LEDD_Concomitant_Medication_Log_*.csv")),
    dtype={"PATNO": "string"},
    low_memory=False
)

MED["PATNO"] = MED["PATNO"].str.strip()
MED["START"] = pd.to_datetime(MED["STARTDT"], format="%m/%Y", errors="coerce")
MED["STOP"] = pd.to_datetime(MED["STOPDT"], format="%m/%Y", errors="coerce")
MED["LEDD_NUM"] = pd.to_numeric(MED["LEDD"], errors="coerce")

for horizon in [24, 36]:
    base = pd.read_csv(
        f"dataset/processed/neuravia_longitudinal_dataset_{horizon}m_v1.csv",
        dtype={"PATNO": "string"}
    )
    base["PATNO"] = base["PATNO"].str.strip()
    base["BASE_DATE"] = pd.to_datetime(
        base["BASELINE_MONTH"], format="%Y-%m"
    )

    joined = base[["PATNO", "BASE_DATE"]].merge(
        MED, on="PATNO", how="left"
    )

    active = joined[
        joined["START"].notna()
        & (joined["START"] <= joined["BASE_DATE"])
        & (
            joined["STOP"].isna()
            | (joined["STOP"] >= joined["BASE_DATE"])
        )
    ].copy()

    print(f"\n{'='*55}")
    print(f"{horizon}-MONTH COHORT")

    for source in ["CMED", "LEDDLOG"]:
        rows = active[active["PAG_NAME"] == source]
        totals = rows.groupby("PATNO")["LEDD_NUM"].sum(min_count=1)

        print(f"\n{source}")
        print("Active rows:", len(rows))
        print("Participants with active records:", rows["PATNO"].nunique())
        print("Participants with numeric LEDD:", totals.notna().sum())
        print("Median summed LEDD:", totals.median())
        print("Maximum summed LEDD:", totals.max())

        print("Examples:")
        print(rows[[
            "PATNO", "LEDTRT", "STARTDT", "STOPDT", "LEDD"
        ]].head(5).to_string(index=False))

print("\nSOURCE COMPARISON COMPLETE")
