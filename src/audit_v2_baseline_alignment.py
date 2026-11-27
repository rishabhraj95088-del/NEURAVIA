from pathlib import Path
import pandas as pd
from project_config import RAW_DATA_DIR

SOURCE = RAW_DATA_DIR

BASE = pd.read_csv(
    "dataset/processed/neuravia_longitudinal_dataset_v1.csv"
)

BASE["PATNO"] = BASE["PATNO"].astype(str)

BASE["BASELINE_MONTH"] = pd.to_datetime(
    BASE["BASELINE_MONTH"]
).dt.to_period("M")

# One baseline observation per participant and month.
keys = BASE[["PATNO", "BASELINE_MONTH"]].drop_duplicates()

FILES = {
    "PART_I": (
        "MDS-UPDRS_Part_I_24Nov2026.csv",
        ["NP1RTOT"]
    ),
    "PART_I_PATIENT": (
        "MDS-UPDRS_Part_I_Patient_Questionnaire_24Nov2026.csv",
        ["NP1PTOT"]
    ),
    "PART_II": (
        "MDS_UPDRS_Part_II__Patient_Questionnaire_24Nov2026.csv",
        ["NP2PTOT"]
    ),
    "PART_IV": (
        "MDS-UPDRS_Part_IV__Motor_Complications_24Nov2026.csv",
        ["NP4TOT"]
    ),
    "EPWORTH": (
        "Epworth_Sleepiness_Scale_24Nov2026.csv",
        [f"ESS{i}" for i in range(1, 9)]
    ),
}

print("=" * 70)
print("NEURAVIA V2 BASELINE ALIGNMENT AUDIT")
print("=" * 70)

for name, (filename, columns) in FILES.items():

    path = SOURCE / filename

    print(f"\n{'=' * 70}")
    print(name)

    df = pd.read_csv(path, low_memory=False)

    df["PATNO"] = df["PATNO"].astype(str)

    df["ASSESSMENT_MONTH"] = pd.to_datetime(
        df["INFODT"],
        format="%m/%Y",
        errors="coerce"
    ).dt.to_period("M")

    df = df[
        ["PATNO", "ASSESSMENT_MONTH", "EVENT_ID"] + columns
    ].copy()

    # Identify exact participant-month matches.
    merged = keys.merge(
        df,
        left_on=["PATNO", "BASELINE_MONTH"],
        right_on=["PATNO", "ASSESSMENT_MONTH"],
        how="left"
    )

    matched = merged[
        merged["ASSESSMENT_MONTH"].notna()
    ]

    print("Baseline participant-months:", len(keys))
    print("Matched records:", len(matched))
    print(
        "Matching coverage:",
        round(len(matched) / len(keys) * 100, 2),
        "%"
    )

    print("Unique matched participants:",
          matched["PATNO"].nunique())

    print("Duplicate participant-month matches:",
          int(matched.duplicated(
              ["PATNO", "BASELINE_MONTH"]
          ).sum()))

    for col in columns:
        count = matched[col].notna().sum()

        print(
            f"{col}: {count}/{len(keys)} "
            f"({count / len(keys) * 100:.2f}%)"
        )

    print("\nMatched event identifiers:")
    print(matched["EVENT_ID"].value_counts().head(10).to_string())

print("\n" + "=" * 70)
print("BASELINE ALIGNMENT AUDIT COMPLETE")
print("=" * 70)
