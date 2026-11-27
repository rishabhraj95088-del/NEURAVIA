from pathlib import Path
import pandas as pd

from project_config import get_raw_data_file

SOURCE = get_raw_data_file(
    "MDS-UPDRS_Part_III_24Nov2026.csv"
)

PROGRESSION = Path(
    "evaluation/progression_analysis.csv"
)

OUTPUT = Path(
    "evaluation/motor_item_analysis.csv"
)

print("Loading source data...")

progression = pd.read_csv(PROGRESSION)

large = progression[
    progression["SCORE_CHANGE"].abs() >= 15
].copy()

large["BASELINE_DATE"] = pd.to_datetime(
    large["BASELINE_DATE"]
)

large["FOLLOWUP_DATE"] = pd.to_datetime(
    large["FOLLOWUP_DATE"]
)

source = pd.read_csv(
    SOURCE,
    low_memory=False
)

source["INFODT"] = pd.to_datetime(
    source["INFODT"],
    format="%m/%Y",
    errors="coerce"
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

columns = [
    "PATNO", "EVENT_ID", "PAG_NAME",
    "INFODT", "PDSTATE", "NP3TOT",
    "HRPOSTMED"
] + items

source = source[columns].copy()

source["PATNO"] = pd.to_numeric(
    source["PATNO"],
    errors="coerce"
)

for col in ["NP3TOT"] + items:
    source[col] = pd.to_numeric(
        source[col],
        errors="coerce"
    )

source = source[
    (source["PDSTATE"] == "OFF")
    & source["NP3TOT"].notna()
].copy()

# Restrict to participants and dates under investigation
relevant = []

for _, person in large.iterrows():

    for label, date_col, score_col in [
        ("BASELINE", "BASELINE_DATE", "BASELINE_NP3TOT"),
        ("FOLLOWUP", "FOLLOWUP_DATE", "TARGET_NP3TOT")
    ]:

        date = person[date_col]

        matches = source[
            (source["PATNO"] == person["PATNO"])
            & (source["INFODT"] == date)
            & (source["NP3TOT"] == person[score_col])
        ].copy()

        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one {label} match for "
                f"PATNO {person['PATNO']}, found {len(matches)}"
            )

        record = matches.iloc[0].to_dict()

        record["MATCH_TYPE"] = label

        relevant.append(record)

matched = pd.DataFrame(relevant)

baseline = matched[
    matched["MATCH_TYPE"] == "BASELINE"
].reset_index(drop=True)

followup = matched[
    matched["MATCH_TYPE"] == "FOLLOWUP"
].reset_index(drop=True)

# Construct item-level comparison
comparison = large[
    [
        "PATNO",
        "BASELINE_NP3TOT",
        "TARGET_NP3TOT",
        "SCORE_CHANGE",
        "FOLLOWUP_MONTH"
    ]
].copy()

for item in items:

    comparison[f"BASE_{item}"] = baseline[item].values

    comparison[f"FUTURE_{item}"] = followup[item].values

    comparison[f"CHANGE_{item}"] = (
        followup[item].values - baseline[item].values
    )

# Confirm total scores match the source records
assert (
    baseline["NP3TOT"].values
    == comparison["BASELINE_NP3TOT"].values
).all()

assert (
    followup["NP3TOT"].values
    == comparison["TARGET_NP3TOT"].values
).all()

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

comparison.to_csv(
    OUTPUT,
    index=False
)

print("=" * 65)
print("NEURAVIA - MOTOR ITEM ANALYSIS")
print("=" * 65)

print("Participants:", len(comparison))
print("Baseline records matched:", len(baseline))
print("Follow-up records matched:", len(followup))

print("\nLARGEST SCORE INCREASES")

print(
    comparison.nlargest(5, "SCORE_CHANGE")[
        ["PATNO", "SCORE_CHANGE"]
        + [f"CHANGE_{item}" for item in items]
    ].to_string(index=False)
)

print("\nLARGEST SCORE DECREASES")

print(
    comparison.nsmallest(5, "SCORE_CHANGE")[
        ["PATNO", "SCORE_CHANGE"]
        + [f"CHANGE_{item}" for item in items]
    ].to_string(index=False)
)

print("\nSaved:", OUTPUT)
print("MOTOR ITEM ANALYSIS COMPLETE")
