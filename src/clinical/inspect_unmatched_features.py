from pathlib import Path
import pandas as pd
import os

data = Path(os.environ["NEURAVIA_DATA_DIR"])
processed = Path("dataset/processed")

for horizon in [24, 36]:
    baseline = pd.read_csv(
        processed / f"neuravia_longitudinal_dataset_{horizon}m_v1.csv",
        dtype={"PATNO": "string"}
    )

    patients = set(baseline["PATNO"].str.strip())

    print(f"\n{'='*60}")
    print(f"{horizon}-MONTH DATASET")
    print(f"{'='*60}")

    for label, pattern in [
        ("PD HISTORY", "PD_Diagnosis_History_*.csv"),
        ("LEDD", "LEDD_Concomitant_Medication_Log_*.csv")
    ]:
        path = next(data.glob(pattern))
        df = pd.read_csv(path, low_memory=False, dtype={"PATNO": "string"})

        matched = df[df["PATNO"].str.strip().isin(patients)]

        print(f"\n--- {label} ---")
        print("Matching participants by PATNO:",
              matched["PATNO"].nunique())
        print("Matching rows:", len(matched))
        print("Columns:", list(df.columns))

        for col in ["EVENT_ID", "PAG_NAME", "INFODT",
                    "STARTDT", "STOPDT", "LEDD"]:
            if col in matched.columns:
                print(f"\n{col} examples:")
                print(matched[col].dropna().astype(str).value_counts().head(8))

        if label == "LEDD" and "LEDD" in matched.columns:
            print("\nLEDD numeric summary:")
            print(pd.to_numeric(matched["LEDD"], errors="coerce").describe())

print("\nINSPECTION COMPLETE")
