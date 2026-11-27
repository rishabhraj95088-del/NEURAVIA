from pathlib import Path
import pandas as pd

from project_config import RAW_DATA_DIR

SOURCE = RAW_DATA_DIR

DATASET = Path(
    "dataset/processed/neuravia_longitudinal_dataset_v1.csv"
)

FILES = {
    "PART_I": "MDS-UPDRS_Part_I_24Nov2026.csv",
    "PART_I_PATIENT": "MDS-UPDRS_Part_I_Patient_Questionnaire_24Nov2026.csv",
    "PART_II": "MDS_UPDRS_Part_II__Patient_Questionnaire_24Nov2026.csv",
    "PART_IV": "MDS-UPDRS_Part_IV__Motor_Complications_24Nov2026.csv",
    "EPWORTH": "Epworth_Sleepiness_Scale_24Nov2026.csv",
    "LEDD": "LEDD_Concomitant_Medication_Log_24Nov2026.csv",
    "PARTICIPANT_STATUS": "Participant_Status_24Nov2026.csv",
}

large = pd.read_csv(DATASET)
participant_ids = set(large["PATNO"].dropna().astype(str).unique())

print("=" * 75)
print("NEURAVIA V2 - SOURCE DATA COVERAGE AUDIT")
print("=" * 75)
print("Longitudinal participants:", len(participant_ids))

for name, filename in FILES.items():

    path = SOURCE / filename

    print("\n" + "=" * 75)
    print(name)
    print("FILE:", filename)

    if not path.exists():
        print("STATUS: FILE NOT FOUND")
        continue

    try:
        df = pd.read_csv(
            path,
            low_memory=False,
            encoding_errors="replace"
        )

        if "PATNO" not in df.columns:
            print("STATUS: PATNO COLUMN MISSING")
            continue

        ids = set(df["PATNO"].dropna().astype(str).unique())
        common = ids.intersection(participant_ids)

        print("Total rows:", len(df))
        print("Unique participants:", len(ids))
        print("Participants overlapping:", len(common))
        print(
            "Cohort coverage:",
            round(len(common) / len(participant_ids) * 100, 2),
            "%"
        )

        print("\nRelevant columns:")

        for col in df.columns:
            if any(term in col.upper() for term in [
                "PATNO", "EVENT_ID", "INFODT",
                "NP1", "NP2", "NP4",
                "ESS", "LEDD", "AGE", "SEX",
                "DOSE", "FREQ"
            ]):
                nonmissing = df[col].notna().sum()
                print(
                    f"{col:35s} "
                    f"{nonmissing}/{len(df)} non-missing"
                )

        if "EVENT_ID" in df.columns:
            print("\nMost common events:")
            print(df["EVENT_ID"].value_counts().head(12).to_string())

        if "INFODT" in df.columns:
            print("\nExample assessment dates:")
            print(
                df["INFODT"].dropna().astype(str).head(8).to_list()
            )

    except Exception as e:
        print("AUDIT ERROR:", str(e))

print("\n" + "=" * 75)
print("SOURCE COVERAGE AUDIT COMPLETE")
print("=" * 75)
