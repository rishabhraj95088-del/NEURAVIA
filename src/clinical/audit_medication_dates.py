from pathlib import Path
import pandas as pd
import os

DATA = Path(os.environ["NEURAVIA_DATA_DIR"])
OUT = Path("dataset/processed")

def parse_dates(series):
    return pd.to_datetime(series, errors="coerce", format="mixed")

for horizon in [24, 36]:
    base = pd.read_csv(
        OUT / f"neuravia_longitudinal_dataset_{horizon}m_v1.csv",
        dtype={"PATNO": "string"}
    )
    base["PATNO"] = base["PATNO"].str.strip()
    base["BASE_DATE"] = parse_dates(base["BASELINE_MONTH"])

    print(f"\n{'='*60}")
    print(f"{horizon}-MONTH COHORT")
    print("Baseline date examples:",
          base["BASELINE_MONTH"].dropna().head(5).tolist())

    # PD diagnosis history
    pd_file = next(DATA.glob("PD_Diagnosis_History_*.csv"))
    pdh = pd.read_csv(pd_file, dtype={"PATNO": "string"})
    pdh["PATNO"] = pdh["PATNO"].str.strip()

    matched = base[["PATNO", "BASE_DATE"]].merge(
        pdh[["PATNO", "SXDT", "PDDXDT", "EVENT_ID", "PAG_NAME"]],
        on="PATNO", how="left"
    )

    for col in ["SXDT", "PDDXDT"]:
        matched[col + "_DATE"] = parse_dates(matched[col])
        valid = matched[col + "_DATE"].notna()
        before = (
            matched[col + "_DATE"] <= matched["BASE_DATE"]
        ) & valid

        print(f"\n{col}:")
        print("  Non-missing:", valid.sum())
        print("  Valid dates on/before baseline:", before.sum())
        print("  Examples:", matched[col].dropna().astype(str).head(5).tolist())

    # LEDD medication records
    led_file = next(DATA.glob("LEDD_Concomitant_Medication_Log_*.csv"))
    led = pd.read_csv(led_file, dtype={"PATNO": "string"},
                      low_memory=False)
    led["PATNO"] = led["PATNO"].str.strip()

    led = led[led["PATNO"].isin(base["PATNO"])].copy()
    led["START_DATE"] = parse_dates(led["STARTDT"])
    led["STOP_DATE"] = parse_dates(led["STOPDT"])
    led["LEDD_NUM"] = pd.to_numeric(led["LEDD"], errors="coerce")

    med = led.merge(
        base[["PATNO", "BASE_DATE"]],
        on="PATNO", how="inner"
    )

    active = med[
        med["START_DATE"].notna()
        & (med["START_DATE"] <= med["BASE_DATE"])
        & (
            med["STOP_DATE"].isna()
            | (med["STOP_DATE"] >= med["BASE_DATE"])
        )
    ].copy()

    totals = active.groupby("PATNO")["LEDD_NUM"].sum(min_count=1)

    print("\nLEDD:")
    print("  Participant medication rows:", len(led))
    print("  Numeric LEDD rows:", led["LEDD_NUM"].notna().sum())
    print("  Parseable start dates:", led["START_DATE"].notna().sum())
    print("  Parseable stop dates:", led["STOP_DATE"].notna().sum())
    print("  Active medication rows at baseline:", len(active))
    print("  Participants with active records:", active["PATNO"].nunique())
    print("  Participants with numeric active LEDD:", totals.notna().sum())
    print("  LEDD examples:", led["LEDD"].dropna().astype(str).unique()[:10].tolist())
    print("  Active LEDD total summary:")
    print(totals.describe().round(2))

print("\nDATE AUDIT COMPLETE — NO FILES MODIFIED")
