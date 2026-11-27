from pathlib import Path

import pandas as pd

from project_config import RAW_DATA_DIR, get_raw_data_file


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

RAW_DIR = RAW_DATA_DIR

OUTPUT_DIR = Path("dataset/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PART3_FILE = get_raw_data_file("MDS-UPDRS_Part_III_24Nov2026.csv")
PART1_FILE = get_raw_data_file("MDS-UPDRS_Part_I_24Nov2026.csv")
DEMO_FILE = get_raw_data_file("Demographics_24Nov2026.csv")


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def parse_date(series):
    return pd.to_datetime(
        series.astype("string").str.strip(),
        format="%m/%Y",
        errors="coerce"
    )


def month_difference(later, earlier):
    return (
        (later.dt.year - earlier.dt.year) * 12
        + later.dt.month - earlier.dt.month
    )


# --------------------------------------------------
# 1. LOAD PART III
# --------------------------------------------------

print("Loading Part III...")

part3 = pd.read_csv(PART3_FILE, low_memory=False)

part3["DATE"] = parse_date(part3["INFODT"])
part3["NP3TOT"] = pd.to_numeric(
    part3["NP3TOT"], errors="coerce"
)

# Baseline OFF assessment
baseline = part3[
    (part3["EVENT_ID"] == "BL") &
    (part3["PDSTATE"] == "OFF") &
    part3["NP3TOT"].notna() &
    part3["DATE"].notna()
][["PATNO", "DATE", "NP3TOT"]].copy()

baseline = baseline.rename(columns={
    "DATE": "BASELINE_DATE",
    "NP3TOT": "BASELINE_NP3TOT"
})

assert not baseline["PATNO"].duplicated().any()

# --------------------------------------------------
# 2. SELECT FUTURE OUTCOMES
# --------------------------------------------------

print("Selecting future outcomes...")

future = part3[
    (part3["PDSTATE"] == "OFF") &
    part3["NP3TOT"].notna() &
    part3["DATE"].notna()
][["PATNO", "EVENT_ID", "DATE", "NP3TOT"]].copy()

future = future.rename(columns={
    "EVENT_ID": "FOLLOWUP_EVENT",
    "DATE": "FOLLOWUP_DATE",
    "NP3TOT": "TARGET_NP3TOT"
})

future = future.merge(
    baseline[["PATNO", "BASELINE_DATE"]],
    on="PATNO",
    how="inner",
    validate="many_to_one"
)

future["FOLLOWUP_MONTH"] = month_difference(
    future["FOLLOWUP_DATE"],
    future["BASELINE_DATE"]
)

future = future[
    future["FOLLOWUP_MONTH"].between(10, 14)
].copy()

# Exclude baseline and any invalid temporal observations
future = future[
    future["FOLLOWUP_MONTH"] > 0
].copy()

future["DISTANCE_FROM_12"] = (
    future["FOLLOWUP_MONTH"] - 12
).abs()

# Closest to month 12; earlier visit wins ties
future = future.sort_values(
    ["PATNO", "DISTANCE_FROM_12", "FOLLOWUP_MONTH"]
)

future = future.drop_duplicates("PATNO", keep="first")

dataset = baseline.merge(
    future[
        [
            "PATNO",
            "FOLLOWUP_EVENT",
            "FOLLOWUP_DATE",
            "FOLLOWUP_MONTH",
            "TARGET_NP3TOT"
        ]
    ],
    on="PATNO",
    how="inner",
    validate="one_to_one"
)

# --------------------------------------------------
# 3. ADD DEMOGRAPHICS
# --------------------------------------------------

print("Adding demographics...")

demo = pd.read_csv(DEMO_FILE, low_memory=False)

demo["DEMO_DATE"] = parse_date(demo["INFODT"])
demo["BIRTH_DATE"] = parse_date(demo["BIRTHDT"])

demo = demo[
    ["PATNO", "DEMO_DATE", "BIRTH_DATE", "SEX"]
].copy()

# Select latest demographic record on/before baseline
demo = dataset[
    ["PATNO", "BASELINE_DATE"]
].merge(
    demo,
    on="PATNO",
    how="left"
)

demo = demo[
    demo["DEMO_DATE"].notna() &
    (demo["DEMO_DATE"] <= demo["BASELINE_DATE"])
].copy()

demo = demo.sort_values("DEMO_DATE")
demo = demo.drop_duplicates("PATNO", keep="last")

demo["AGE_YEARS"] = (
    month_difference(
        demo["BASELINE_DATE"],
        demo["BIRTH_DATE"]
    ) / 12
)

dataset = dataset.merge(
    demo[["PATNO", "AGE_YEARS", "SEX"]],
    on="PATNO",
    how="left",
    validate="one_to_one"
)

# --------------------------------------------------
# 4. ADD PART I
# --------------------------------------------------

print("Adding Part I...")

part1 = pd.read_csv(PART1_FILE, low_memory=False)

part1["MEASURE_DATE"] = parse_date(part1["INFODT"])
part1["NP1RTOT"] = pd.to_numeric(
    part1["NP1RTOT"], errors="coerce"
)

part1 = part1[
    part1["EVENT_ID"] == "BL"
][["PATNO", "MEASURE_DATE", "NP1RTOT"]].copy()

part1 = part1.merge(
    dataset[["PATNO", "BASELINE_DATE"]],
    on="PATNO",
    how="inner"
)

part1 = part1[
    part1["MEASURE_DATE"].notna() &
    (part1["MEASURE_DATE"] <= part1["BASELINE_DATE"])
].copy()

part1 = part1.sort_values("MEASURE_DATE")
part1 = part1.drop_duplicates("PATNO", keep="last")

dataset = dataset.merge(
    part1[["PATNO", "NP1RTOT"]],
    on="PATNO",
    how="left",
    validate="one_to_one"
)

# --------------------------------------------------
# 5. FINAL VALIDATION
# --------------------------------------------------

features = [
    "BASELINE_NP3TOT",
    "AGE_YEARS",
    "SEX",
    "NP1RTOT"
]

target = "TARGET_NP3TOT"

# Do not expose participant IDs or raw dates as model features
assert dataset["PATNO"].is_unique
assert dataset[target].notna().all()
assert dataset["FOLLOWUP_MONTH"].between(10, 14).all()

print("\nFINAL DATASET")
print("Participants:", len(dataset))
print("Unique participants:", dataset["PATNO"].nunique())

print("\nFeature availability:")

for column in features:
    print(
        column,
        "Available:", dataset[column].notna().sum(),
        "Missing:", dataset[column].isna().sum()
    )

print("\nTarget summary:")
print(dataset[target].describe())

# Save audit dataset, retaining identifiers and dates for traceability
output_file = OUTPUT_DIR / "neuravia_clinical_dataset.csv"

dataset.to_csv(output_file, index=False)

print("\nSaved:", output_file)
print("DATASET BUILD COMPLETE")
