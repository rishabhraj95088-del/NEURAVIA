
from pathlib import Path
import pandas as pd

from project_config import get_raw_data_file

SOURCE = get_raw_data_file("MDS-UPDRS_Part_III_24Nov2026.csv")

DATASET = Path(
    "dataset/processed/neuravia_clinical_dataset.csv"
)

OUTPUT = Path(
    "evaluation/all_motor_item_analysis.csv"
)

items = [
    "NP3SPCH", "NP3FACXP",
    "NP3RIGN", "NP3RIGRU", "NP3RIGLU",
    "NP3RIGRL", "NP3RIGLL",
    "NP3FTAPR", "NP3FTAPL",
    "NP3HMOVR", "NP3HMOVL",
    "NP3PRSPR", "NP3PRSPL",
    "NP3TTAPR", "NP3TTAPL",
    "NP3LGAGR", "NP3LGAGL",
    "NP3RISNG", "NP3GAIT",
    "NP3FRZGT", "NP3PSTBL",
    "NP3POSTR", "NP3BRADY",
    "NP3PTRMR", "NP3PTRML",
    "NP3KTRMR", "NP3KTRML",
    "NP3RTARU", "NP3RTALU",
    "NP3RTARL", "NP3RTALL",
    "NP3RTALJ", "NP3RTCON"
]

print("Loading cohort and source data...")

cohort = pd.read_csv(DATASET)
source = pd.read_csv(SOURCE, low_memory=False)

source["PATNO"] = pd.to_numeric(
    source["PATNO"], errors="coerce"
)

source["INFODT"] = pd.to_datetime(
    source["INFODT"],
    format="%m/%Y",
    errors="coerce"
)

for col in ["NP3TOT"] + items:
    source[col] = pd.to_numeric(
        source[col], errors="coerce"
    )

source = source[
    (source["PDSTATE"] == "OFF")
    & source["NP3TOT"].notna()
].copy()

# Match each cohort assessment using participant,
# month-level date, medication state and total score.
records = []

for _, person in cohort.iterrows():

    for label, date_col, score_col, event_col in [
        (
            "BASELINE",
            "BASELINE_DATE",
            "BASELINE_NP3TOT",
            None
        ),
        (
            "FOLLOWUP",
            "FOLLOWUP_DATE",
            "TARGET_NP3TOT",
            "FOLLOWUP_EVENT"
        )
    ]:

        date = pd.to_datetime(person[date_col])

        matches = source[
            (source["PATNO"] == person["PATNO"])
            & (source["INFODT"] == date)
            & (source["NP3TOT"] == person[score_col])
        ].copy()

        if event_col is not None:
            matches = matches[
                matches["EVENT_ID"] == person[event_col]
            ]

        if len(matches) != 1:
            raise ValueError(
                f"{label} match problem for PATNO "
                f"{person['PATNO']}: found {len(matches)} records"
            )

        record = {
            "PATNO": person["PATNO"],
            "ASSESSMENT": label
        }

        for item in items:
            record[item] = matches.iloc[0][item]

        records.append(record)

matched = pd.DataFrame(records)

baseline = (
    matched[matched["ASSESSMENT"] == "BASELINE"]
    .set_index("PATNO")
)

followup = (
    matched[matched["ASSESSMENT"] == "FOLLOWUP"]
    .set_index("PATNO")
)

result = cohort[
    [
        "PATNO",
        "BASELINE_NP3TOT",
        "TARGET_NP3TOT",
        "SCORE_CHANGE"
    ]
].copy() if "SCORE_CHANGE" in cohort.columns else cohort[
    [
        "PATNO",
        "BASELINE_NP3TOT",
        "TARGET_NP3TOT"
    ]
].copy()

for item in items:
    result[f"BASE_{item}"] = baseline[item].reindex(
        result["PATNO"]
    ).to_numpy()

    result[f"FUTURE_{item}"] = followup[item].reindex(
        result["PATNO"]
    ).to_numpy()

    result[f"CHANGE_{item}"] = (
        result[f"FUTURE_{item}"]
        - result[f"BASE_{item}"]
    )

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

result.to_csv(OUTPUT, index=False)

print("=" * 65)
print("NEURAVIA - FULL COHORT MOTOR ITEM EXTRACTION")
print("=" * 65)

print("Cohort participants:", len(cohort))
print("Matched assessments:", len(matched))
print("Baseline assessments:", len(baseline))
print("Follow-up assessments:", len(followup))
print("Motor items:", len(items))
print("Output rows:", len(result))

print("\nMissing item changes:")
print(
    result[
        [f"CHANGE_{item}" for item in items]
    ].isna().sum().sum()
)

print("\nSaved:", OUTPUT)
print("FULL COHORT EXTRACTION COMPLETE")
