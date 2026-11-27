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
BASE["BASELINE_EVENT_ID"] = BASE["BASELINE_EVENT_ID"].astype(str)

keys = BASE[
    ["PATNO", "BASELINE_MONTH", "BASELINE_EVENT_ID"]
].drop_duplicates()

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

print("=" * 75)
print("NEURAVIA V2 - EXACT EVENT ALIGNMENT AUDIT")
print("=" * 75)

print("Unique baseline keys:", len(keys))

for name, (filename, columns) in FILES.items():

    print("\n" + "=" * 75)
    print(name)

    df = pd.read_csv(
        SOURCE / filename,
        low_memory=False
    )

    df["PATNO"] = df["PATNO"].astype(str)
    df["EVENT_ID"] = df["EVENT_ID"].astype(str)

    df["ASSESSMENT_MONTH"] = pd.to_datetime(
        df["INFODT"],
        format="%m/%Y",
        errors="coerce"
    ).dt.to_period("M")

    df = df[
        [
            "PATNO",
            "ASSESSMENT_MONTH",
            "EVENT_ID"
        ] + columns
    ].copy()

    # First inspect month-level matching.
    month_match = keys.merge(
        df,
        left_on=["PATNO", "BASELINE_MONTH"],
        right_on=["PATNO", "ASSESSMENT_MONTH"],
        how="left"
    )

    month_matched_keys = month_match.loc[
        month_match["ASSESSMENT_MONTH"].notna(),
        ["PATNO", "BASELINE_MONTH", "BASELINE_EVENT_ID"]
    ].drop_duplicates()

    month_duplicates = month_match[
        month_match["ASSESSMENT_MONTH"].notna()
    ].duplicated(
        ["PATNO", "BASELINE_MONTH", "BASELINE_EVENT_ID"]
    ).sum()

    # Now match using participant, month AND event.
    exact_match = keys.merge(
        df,
        left_on=[
            "PATNO",
            "BASELINE_MONTH",
            "BASELINE_EVENT_ID"
        ],
        right_on=[
            "PATNO",
            "ASSESSMENT_MONTH",
            "EVENT_ID"
        ],
        how="left"
    )

    exact_rows = exact_match[
        exact_match["ASSESSMENT_MONTH"].notna()
    ]

    exact_unique_keys = exact_rows[
        ["PATNO", "BASELINE_MONTH", "BASELINE_EVENT_ID"]
    ].drop_duplicates()

    duplicate_exact = exact_rows.duplicated(
        ["PATNO", "BASELINE_MONTH", "BASELINE_EVENT_ID"]
    ).sum()

    print("\nMONTH-ONLY MATCH")
    print("Matched baseline keys:", len(month_matched_keys))
    print(
        "Coverage:",
        round(len(month_matched_keys) / len(keys) * 100, 2),
        "%"
    )
    print("Duplicate matched rows:", month_duplicates)

    print("\nEXACT EVENT MATCH")
    print("Matched rows:", len(exact_rows))
    print("Unique matched baseline keys:", len(exact_unique_keys))
    print(
        "Exact event coverage:",
        round(len(exact_unique_keys) / len(keys) * 100, 2),
        "%"
    )
    print("Duplicate exact matches:", duplicate_exact)

    print("\nFEATURE COMPLETENESS")

    for col in columns:
        valid = exact_rows[col].notna().sum()

        print(
            f"{col}: {valid}/{len(keys)} "
            f"({valid / len(keys) * 100:.2f}%)"
        )

    # Find cases where month matched but event did not.
    exact_key_set = set(
        zip(
            exact_unique_keys["PATNO"],
            exact_unique_keys["BASELINE_MONTH"],
            exact_unique_keys["BASELINE_EVENT_ID"]
        )
    )

    month_key_set = set(
        zip(
            month_matched_keys["PATNO"],
            month_matched_keys["BASELINE_MONTH"],
            month_matched_keys["BASELINE_EVENT_ID"]
        )
    )

    event_mismatches = month_key_set - exact_key_set

    print("\nMonth matched, but exact event did not:")
    print(len(event_mismatches))

    if event_mismatches:
        print("Example mismatches:")

        examples = list(event_mismatches)[:5]

        for patno, month, event in examples:
            print(
                "PATNO:", patno,
                "| MONTH:", month,
                "| BASELINE EVENT:", event
            )

print("\n" + "=" * 75)
print("EXACT EVENT ALIGNMENT AUDIT COMPLETE")
print("=" * 75)
